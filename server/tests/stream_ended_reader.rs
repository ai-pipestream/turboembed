//! A stream that has ended while the client keeps its request open
//! (#2830). The reader of an ended stream does not wait for the client's
//! next message: it lets go of the request, and the server tells the
//! client to stop sending. The client here is a bare HTTP/2 one, so it
//! sends exactly the frames the test writes and nothing after them.
//!
//! The deadline that ends the stream also ends its reader, and the
//! scheduler can see the reader gone before it sees the deadline. The
//! stream ends by its deadline either way, so the test runs many
//! streams at once on a runtime of several threads, where both orders
//! happen.

#![cfg(feature = "full")]

use crate::common;

use std::future::poll_fn;
use std::time::Duration;

use prost::Message as _;
use tonic::codegen::http;
use turbo_kserve::proto::result::AnalyzeStreamRequest;

const WAIT: Duration = Duration::from_secs(10);

/// Concurrent requests that send a gRPC header message.
const STREAMS_WITH_HEADER: usize = 48;

/// One message as gRPC frames it: a zero flag, the length, the message.
fn framed(message: &AnalyzeStreamRequest) -> bytes::Bytes {
    let message = message.encode_to_vec();
    let mut frame = vec![0u8];
    frame.extend_from_slice(&(message.len() as u32).to_be_bytes());
    frame.extend_from_slice(&message);
    frame.into()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_ended_by_its_deadline_lets_go_of_a_request_the_client_keeps_open() {
    let (s, _) = common::serve().await;
    let socket = tokio::net::TcpStream::connect(s.local_addr()).await.unwrap();
    let (mut sender, connection) = h2::client::handshake(socket).await.unwrap();
    let connection = tokio::spawn(connection);
    let mut streams = Vec::new();
    for n in 0..=STREAMS_WITH_HEADER {
        sender = sender.ready().await.unwrap();
        let request = http::Request::builder()
            .method("POST")
            .uri(format!("http://{}/turbo.result.v1.AnalysisService/AnalyzeStream", s.local_addr()))
            .header("content-type", "application/grpc")
            .header("te", "trailers")
            .header("grpc-timeout", "200m")
            .body(())
            .unwrap();
        // Keep every request open. On the first stream, withhold the gRPC
        // message so its deadline expires before the reader starts.
        let (response, mut request) = sender.send_request(request, false).unwrap();
        if n != 0 {
            request.send_data(framed(&common::stream_header(0, 0, 0)), false).unwrap();
        }
        streams.push((response, request));
    }
    let mut established_streams = 0;
    for (n, (response, mut request)) in streams.into_iter().enumerate() {
        let response = common::within("the response", WAIT, response).await.unwrap();
        assert_eq!(response.status(), 200, "stream {n}");
        let (parts, mut answers) = response.into_parts();
        let initial_status = parts.headers.get("grpc-status");
        let body_already_ended = answers.is_end_stream();
        let trailers = common::within("the stream's end", WAIT, answers.trailers()).await.unwrap();
        let trailing_status = trailers.as_ref().and_then(|headers| headers.get("grpc-status"));
        let trailers_only =
            initial_status.is_some_and(|status| status == "4") && body_already_ended && trailers.is_none();
        let separate_trailers = initial_status.is_none() && trailing_status.is_some_and(|status| status == "4");
        assert!(
            trailers_only || (n != 0 && separate_trailers),
            "stream {n}: expected terminal grpc-status 4; initial grpc-status={initial_status:?}, \
             body already ended before reading trailers={body_already_ended}, trailers present={}, \
             trailing grpc-status={trailing_status:?}",
            trailers.is_some(),
        );

        established_streams += usize::from(separate_trailers);

        // The stream is over and the client has not moved. The server asks
        // it to stop sending: a reset that is no error.
        let reset = common::within("the reset of the request", WAIT, poll_fn(|cx| request.poll_reset(cx))).await;
        assert_eq!(reset.unwrap(), h2::Reason::NO_ERROR, "stream {n}");
    }

    assert!(established_streams > 0, "no stream reached the reader before its deadline");
    drop(sender);
    connection.abort();
    s.stop().await;
}
