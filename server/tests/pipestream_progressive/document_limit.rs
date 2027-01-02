//! What bounds a `pipestream_document`: the request limit bounds its bytes,
//! `max_graph_bytes` the text laid out from it. A Document over
//! `max_graph_bytes` in page images is seeded like the same Document without
//! them once `--max-message-bytes` lets the request in.

use tonic::Code;
use turbo_kserve::api::TURBO_E_CAPACITY;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, Device, ModelConfig};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedResultOptions};
use turbo_kserve::results::MAX_GRAPH_BYTES;
use turbo_kserve::{Serve, Server};

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{Wire, ref_msg, run_progressive, sample_pipestream_document, text_item};

/// A megabyte over the graph limit, so no rounding decides a case.
const OVER: usize = MAX_GRAPH_BYTES as usize + (1 << 20);

/// A server that reads requests up to `limit` bytes, and its client.
async fn serve_reading(limit: usize) -> (Server, common::Analysis) {
    let model = ModelConfig {
        bundle: common::tiny().to_str().unwrap().to_string(),
        name: None,
        device: Device::Index(common::cpu()),
        precision: 0,
        max_batch: 0,
        max_seq: 0,
        sessions: 1,
    };
    let s = Server::start("127.0.0.1:0".parse().unwrap(), vec![model], limit, Serve::default()).await.unwrap();
    s.load().await.unwrap();
    let c = AnalysisServiceClient::connect(format!("http://{}", s.local_addr()))
        .await
        .unwrap()
        .max_decoding_message_size(limit);
    (s, c)
}

/// The sample Document with a second page whose image holds `image`.
fn document_with_page_image(image: &[u8]) -> Vec<u8> {
    let mut doc = Wire { b: sample_pipestream_document(true) };
    doc.msg(12, |entry| {
        entry.int32(1, 2).msg(2, |page| {
            page.msg(1, |size| {
                size.f64_val(1, 612.0).f64_val(2, 800.0);
            })
            .msg(2, |picture| {
                picture.str_val(1, "image/png").int32(2, 144).bytes_val(6, image);
            })
            .int32(3, 2);
        });
    });
    doc.b
}

fn chunk_request(document: Vec<u8>) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "document-limit".into(),
        profile: "default-v1".into(),
        model: common::NAME.into(),
        pipestream_document: document,
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_document_over_the_graph_limit_in_images_is_seeded_like_one_without_them() {
    let (server, mut client) = serve_reading(OVER + (8 << 20)).await;
    let (plain, _) = run_progressive(&mut client, chunk_request(document_with_page_image(b"png"))).await;
    let heavy = document_with_page_image(&vec![0x5A; OVER]);
    assert!(heavy.len() as u64 > MAX_GRAPH_BYTES);
    let (answer, _) = run_progressive(&mut client, chunk_request(heavy)).await;

    let (plain, answer) = (plain.typed.expect("typed result"), answer.typed.expect("typed result"));
    assert!(!answer.raw_text.is_empty() && !answer.layers.is_empty());
    assert_eq!(answer.raw_text, plain.raw_text);
    assert_eq!(answer.layers, plain.layers);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_document_over_the_request_limit_is_not_read() {
    let (server, mut client) = serve_reading(DEFAULT_MAX_MESSAGE_BYTES).await;
    let heavy = document_with_page_image(&vec![0x5A; DEFAULT_MAX_MESSAGE_BYTES]);
    let refused = client
        .analyze_document_progressive(chunk_request(heavy))
        .await
        .expect_err("a request over --max-message-bytes was read");
    assert_eq!(refused.code(), Code::ResourceExhausted, "{refused:?}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_document_with_text_over_the_graph_limit_fails_on_that_limit() {
    // A text item states its text twice, as written and as read.
    let (server, mut client) = serve_reading(2 * OVER + (8 << 20)).await;
    let mut doc = Wire::default();
    doc.str_val(1, "DoclingDocument").str_val(2, "1.9.0").str_val(3, "long.txt");
    doc.msg(5, |body| {
        body.str_val(1, "#/body").int32(4, 1).bytes_val(3, &ref_msg("#/texts/0"));
    });
    doc.bytes_val(7, &text_item(6, "#/texts/0", 17, 1, &"a".repeat(MAX_GRAPH_BYTES as usize + 1), None, None));
    let refused = client
        .analyze_document_progressive(chunk_request(doc.b))
        .await
        .expect_err("a Document with more text than max_graph_bytes was seeded");
    assert_eq!(common::refusal(&refused), (Code::OutOfRange, TURBO_E_CAPACITY), "{refused:?}");
    assert!(refused.message().contains("pipestream_document text"), "{refused:?}");
    assert!(refused.message().contains("max_graph_bytes"), "{refused:?}");
    server.stop().await;
}
