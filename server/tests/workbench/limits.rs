//! The limits on a real workbench listener, including the bytes that
//! framing adds between the browser and gRPC.

use super::*;
use turbo_kserve::proto::sink::{DocumentSinkItem, DocumentSinkSummary};
use turbo_kserve::sink::SinkReceiver;

const LIVE: &str = "/inference.GRPCInferenceService/ServerLive";
const SINK: &str = "/turbo.sink.v1.TurboSinkService/StreamDocuments";
const OCTET: &str = "application/octet-stream";

async fn limited(message: usize, stream: u64) -> (Server, SocketAddr) {
    let workbench = Workbench { allow: allow(&[SINK]), ..Workbench::new(loopback()) };
    let serve = Serve {
        admin: true,
        workbench: Some(workbench),
        max_stream_bytes: Some(stream),
        sink_receiver: Some(SinkReceiver::new(|_| {})),
        ..Serve::default()
    };
    let s = Server::start(loopback(), Vec::new(), message, serve).await.unwrap();
    let at = s.workbench_addr().unwrap();
    (s, at)
}

// An unknown length-delimited field, skipped by ServerLive.
fn padded(n: usize) -> Vec<u8> {
    let mut body = vec![(15 << 3) | 2];
    prost::encoding::encode_varint(n as u64, &mut body);
    body.resize(body.len() + n, b'p');
    body
}

#[tokio::test]
async fn a_request_above_64_mib_reaches_the_server() {
    let (s, at) = limited(65 << 20, 128 << 20).await;
    let body = padded(64 << 20);
    assert!(body.len() > MAX && body.len() < 65 << 20);
    let headers = [("Content-Type", UNARY), ("Transfer-Encoding", "chunked")];
    let r = call(at, "POST", LIVE, &headers, &body).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert!(ServerLiveResponse::decode(&*r.body).unwrap().live);
    s.stop().await;
}

#[tokio::test]
async fn a_smaller_limit_refuses_the_request_before_grpc() {
    let (s, at) = limited(32, 128).await;
    for headers in [&[("Content-Type", UNARY)][..], &[("Content-Type", UNARY), ("Transfer-Encoding", "chunked")]] {
        let r = call(at, "POST", LIVE, headers, &padded(31)).await;
        assert_eq!(r.status, 429);
        assert!(seen(&r).2.contains("the request is over 32 bytes"), "{r:?}");
    }
    // Only the prefix arrives. The envelope alone is enough to refuse it.
    let r = call(at, "POST", WATCH, &[("Content-Type", STREAM)], &[0, 0, 0, 0, 33]).await;
    assert_eq!((r.status, r.body[0]), (200, 2));
    assert!(seen(&r).2.contains("the request message is over 32 bytes"), "{r:?}");
    assert!(!s.metrics().contains("/ServerLive\"") && !s.metrics().contains("/WatchCollection\""));

    // Exactly 32 bytes passes, and a reply larger than 32 bytes still fits.
    let r = call(at, "POST", LIVE, &[("Content-Type", UNARY)], &padded(30)).await;
    assert_eq!(r.status, 200);
    assert!(s.metrics().contains("/ServerLive\""));
    let r = call(at, "POST", "/turbo.result.v1.AnalysisService/Capabilities", &[("Content-Type", UNARY)], b"").await;
    assert_eq!(r.status, 200);
    assert!(r.body.len() > 32);
    s.stop().await;
}

fn item(sequence: u64, n: usize) -> Vec<u8> {
    let item =
        DocumentSinkItem { sequence, doc_id: "d".repeat(n), analyzed: Some(Default::default()), ..Default::default() };
    envelope(&item.encode_to_vec())
}

#[tokio::test]
async fn uploads_obey_the_frame_and_stream_limits() {
    let (s, at) = limited(48, 80).await;
    let upload = format!("/upload{SINK}");
    let headers = [("Content-Type", OCTET)];
    let r = call(at, "PUT", &upload, &headers, &[0; 81]).await;
    assert_eq!((r.status, r.header("grpc-status")), (413, Some("8")));
    assert_eq!(r.header("grpc-message"), Some("the upload is over 80 bytes"));
    assert!(!s.metrics().contains("/StreamDocuments\""));

    let r = call(at, "PUT", &upload, &headers, &[0, 0, 0, 0, 33]).await;
    assert_eq!((r.status, r.header("grpc-status")), (429, Some("8")));
    assert_eq!(r.header("grpc-message"), Some("frame 0 of 33 bytes is over 32"));

    let chunked = [("Content-Type", OCTET), ("Transfer-Encoding", "chunked")];
    for extra in [0, 1] {
        let body = [item(1, 26), item(2, 16), item(3, 5 + extra)].concat();
        assert_eq!(body.len(), 80 + extra);
        let r = call(at, "PUT", &upload, &chunked, &body).await;
        if extra == 0 {
            assert_eq!(r.status, 200, "{r:?}");
            assert_eq!(DocumentSinkSummary::decode(&*r.body).unwrap().accepted_count, 3);
        } else {
            assert_eq!((r.status, r.header("grpc-status")), (413, Some("8")));
            assert_eq!(r.header("grpc-message"), Some("the upload is over 80 bytes"));
        }
    }
    s.stop().await;
}

// A low reply cap on a second bridge exercises the gRPC decoder without
// manufacturing a reply over the server's 256 MiB floor.
#[tokio::test]
async fn a_reply_limit_applies_to_both_connect_protocols_and_uploads() {
    let (s, _) = limited(48, 80).await;
    let options = turbo_web::Options {
        allow: allow(&[SINK]),
        limits: turbo_web::Limits { max_reply_bytes: 1, ..Default::default() },
        ..Default::default()
    };
    let d = turbo_web::Demo::start_with(loopback(), &format!("http://{}", s.local_addr()), options).await.unwrap();
    let at = d.local_addr();
    let r = call(at, "POST", LIVE, &[("Content-Type", UNARY)], b"").await;
    assert_eq!(r.status, 400);
    assert!(seen(&r).2.contains("out_of_range") && seen(&r).2.contains("limit is: 1 bytes"));
    let r = call(at, "POST", LIVE, &[("Content-Type", STREAM)], &envelope(b"")).await;
    assert_eq!((r.status, r.body[0]), (200, 2));
    assert!(seen(&r).2.contains("out_of_range") && seen(&r).2.contains("limit is: 1 bytes"));
    let r = call(at, "PUT", &format!("/upload{SINK}"), &[("Content-Type", OCTET)], &item(1, 5)).await;
    assert_eq!((r.status, r.header("grpc-status")), (400, Some("11")));
    assert!(r.header("grpc-message").unwrap().contains("limit is: 1 bytes"));
    d.stop().await;
    s.stop().await;
}
