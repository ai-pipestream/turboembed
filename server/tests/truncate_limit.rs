//! `Capabilities` lists the tokens a `TRUNCATE_MODEL` text keeps beside
//! the tokens a row may hold (#2905). `context_limit` is the session's
//! `max_seq`; a text under the default truncation is cut at the bundle's
//! own length, which for a static model is `static_embedding.max_length`
//! and for a server started with a smaller `max_seq` is longer than the
//! session takes. Real bundles, a real server, a real client.

#![cfg(feature = "full")]

use crate::common;

use std::path::{Path, PathBuf};

use common::*;
use serde_json::Value;
use turbo_kserve::config::{Device, ModelConfig};
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::proto::result::analyze_stream_response::Outcome;
use turbo_kserve::proto::result::{AnalyzeOptions, BundleCapabilities, CapabilitiesRequest, InputTokens};
use turbo_kserve::{Serve, Server};

fn testdata(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(name)
}

fn manifest_of(bundle: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).unwrap()).unwrap()
}

/// One bundle on the CPU under `name`, at the session `max_seq` given
/// (0 for the model's).
async fn serve_one(bundle: &Path, name: &str, max_seq: u32) -> (Server, Analysis, BundleCapabilities) {
    let model = ModelConfig {
        bundle: bundle.to_str().unwrap().to_string(),
        name: Some(name.into()),
        device: Device::Index(cpu()),
        precision: 0,
        max_batch: 0,
        max_seq,
        sessions: 1,
    };
    let s = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model],
        turbo_kserve::config::DEFAULT_MAX_MESSAGE_BYTES,
        Serve::default(),
    )
    .await
    .unwrap();
    s.load().await.unwrap();
    let mut a = turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient::connect(format!(
        "http://{}",
        s.local_addr()
    ))
    .await
    .unwrap();
    let list = a.capabilities(CapabilitiesRequest {}).await.unwrap().into_inner();
    let b = list.bundles.into_iter().find(|b| b.name == name).expect("the served bundle is listed");
    (s, a, b)
}

fn tokens(o: &Outcome) -> InputTokens {
    match o {
        Outcome::Vectors(v) => v.tokens.expect("a vector row says what was tokenized"),
        other => panic!("not a vector: {other:?}"),
    }
}

/// `n` words, each one token in the tiny bundles' vocabulary.
fn words(n: usize) -> String {
    vec!["fox"; n].join(" ")
}

#[tokio::test]
async fn a_static_model_lists_the_length_its_texts_are_cut_to() {
    let bundle = testdata("tiny-static-bundle");
    let m = manifest_of(&bundle);
    let max_seq = m["embed"]["max_seq"].as_u64().unwrap() as u32;
    let max_length = m["static_embedding"]["max_length"].as_u64().unwrap() as u32;
    assert!(max_length < max_seq, "the fixture's two lengths differ: {max_length} {max_seq}");
    let (s, mut a, b) = serve_one(&bundle, "static", 0).await;
    assert_eq!((b.context_limit, b.truncate_limit), (max_seq, max_length), "{b:?}");
    let metadata = kserve(&s)
        .await
        .model_metadata(ModelMetadataRequest { name: "static".into(), version: String::new() })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(metadata.properties.get("tokenizer_info.max_seq"), Some(&max_length.to_string()));

    // A text one token over truncate_limit is cut to it, though it is far
    // under context_limit.
    let mut stream = open_stream(&mut a, 0, 0, 0).await;
    stream.send("at", "static", &words(max_length as usize), None).await;
    stream.send("over", "static", &words(max_length as usize + 1), None).await;
    let got = by_id(stream.half_close()).await;
    let at = tokens(&got["at"]);
    assert_eq!((at.kept, at.seen, at.truncated), (max_length, Some(max_length), false), "{at:?}");
    let over = tokens(&got["over"]);
    assert_eq!((over.kept, over.truncated), (max_length, true), "{over:?}");
    assert!(over.seen.is_some_and(|n| n > max_length), "{over:?}");
    s.stop().await;
}

/// TRUNCATE_NONE refuses a text over truncate_limit when the request
/// names no max_tokens; a request's own max_tokens replaces that budget
/// up to context_limit, and one over context_limit is refused.
#[tokio::test]
async fn a_requests_own_max_tokens_replaces_the_default_budget_up_to_the_session() {
    let bundle = testdata("tiny-static-bundle");
    let (s, mut a, b) = serve_one(&bundle, "static", 0).await;
    let over = words(b.truncate_limit as usize + 1);
    let none = |max_tokens| AnalyzeOptions { truncate: turbo::TURBO_TRUNCATE_NONE, max_tokens, ..Default::default() };
    let mut stream = open_stream(&mut a, 0, 0, 0).await;
    stream.send("default", "static", &over, Some(none(0))).await;
    stream.send("own", "static", &over, Some(none(b.context_limit))).await;
    stream.send("past", "static", &over, Some(none(b.context_limit + 1))).await;
    let got = by_id(stream.half_close()).await;
    let Outcome::Failure(f) = &got["default"] else { panic!("TRUNCATE_NONE over the budget: {:?}", got["default"]) };
    assert_eq!(f.turbo_code, 771, "TURBO_E_CAPACITY: {f:?}");
    assert!(f.message.contains(&format!("max_tokens {}", b.truncate_limit)), "{f:?}");
    let own = tokens(&got["own"]);
    assert_eq!((own.kept, own.seen, own.truncated), (b.truncate_limit + 1, Some(b.truncate_limit + 1), false));
    let Outcome::Failure(f) = &got["past"] else { panic!("max_tokens over context_limit: {:?}", got["past"]) };
    assert_eq!(f.turbo_code, 771, "TURBO_E_CAPACITY: {f:?}");
    s.stop().await;
}

#[tokio::test]
async fn an_encoder_at_full_length_lists_one_limit_twice() {
    let bundle = testdata("tiny-bert-bundle");
    let max_seq = manifest_of(&bundle)["embed"]["max_seq"].as_u64().unwrap() as u32;
    let (s, _a, b) = serve_one(&bundle, "full", 0).await;
    assert_eq!((b.context_limit, b.truncate_limit), (max_seq, max_seq), "{b:?}");
    s.stop().await;
}

#[tokio::test]
async fn a_smaller_session_refuses_a_text_between_the_two_limits() {
    let bundle = testdata("tiny-bert-bundle");
    let max_seq = manifest_of(&bundle)["embed"]["max_seq"].as_u64().unwrap() as u32;
    let session = 16;
    assert!(session < max_seq);
    let (s, mut a, b) = serve_one(&bundle, "short", session).await;
    assert_eq!((b.context_limit, b.truncate_limit), (session, max_seq), "{b:?}");

    // Two special tokens beside the words: a text of `session - 2` words
    // fits the session; one of `session` words is under truncate_limit,
    // so it is not cut, and is over the session.
    let mut stream = open_stream(&mut a, 0, 0, 0).await;
    stream.send("fits", "short", &words(session as usize - 2), None).await;
    stream.send("between", "short", &words(session as usize), None).await;
    let got = by_id(stream.half_close()).await;
    let fits = tokens(&got["fits"]);
    assert_eq!((fits.kept, fits.truncated), (session, false), "{fits:?}");
    let Outcome::Failure(f) = &got["between"] else {
        panic!("a row over context_limit answered: {:?}", got["between"])
    };
    assert_eq!(f.turbo_code, 771, "TURBO_E_CAPACITY: {f:?}");
    assert!(f.message.contains("max_seq"), "{f:?}");
    s.stop().await;
}
