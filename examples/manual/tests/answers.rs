//! Scored passages and extractive answers are different decisions.
use turbo_client::proto::result::{
    OffsetMode, RerankAndHighlightRequest, RerankAndHighlightResponse, RerankCandidateInputProto,
    RerankedCandidateProto, SemanticHighlightSpanProto,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/answers.rs"]
mod answers;

#[test]
fn the_surface_must_match_the_code_points_and_abstentions_are_explicit() {
    let p = RerankCandidateInputProto { doc_id: "p1".into(), text: "🚲 a".into(), ..Default::default() };
    let req = RerankAndHighlightRequest { candidates: vec![p], ..Default::default() };
    let r = RerankedCandidateProto { doc_id: "p1".into(), calibrated_probability: 0.98, ..Default::default() };
    let mut reply =
        RerankAndHighlightResponse { offsets: OffsetMode::CodePoint as i32, results: vec![r], ..Default::default() };
    assert!(answers::report(&req, &reply).is_err());
    reply.results[0].qa_abstained = true;
    assert!(answers::report(&req, &reply).unwrap().contains("abstained"));
    reply.results[0].highlights.push(SemanticHighlightSpanProto {
        span_start: 2,
        span_end: 3,
        surface: "a".into(),
        ..Default::default()
    });
    assert!(answers::report(&req, &reply).is_err());
    reply.results[0].qa_abstained = false;
    assert!(answers::report(&req, &reply).unwrap().contains("2..3  a"));
    reply.results[0].highlights[0].span_start = 1;
    assert!(answers::report(&req, &reply).is_err());
    for (a, b) in [(1, 1), (2, 1), (1, 4)] {
        assert!(answers::extract("🚲 a", a, b).is_err());
    }
}

#[tokio::test]
async fn different_questions_put_different_passages_first() {
    let Some(path) = std::env::var_os("TURBO_MANUAL_ANSWERS") else {
        eprintln!("skipped: point TURBO_MANUAL_ANSWERS at the two local bundles");
        return;
    };
    let models = [("passages", "rerank"), ("answers", "roberta-base-squad2")]
        .into_iter()
        .map(|(name, bundle)| {
            let at = turbo_pins::require(std::path::Path::new(&path).join(bundle));
            ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", at.display())).unwrap()
        })
        .collect();
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
        .await
        .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    for (q, first, span) in [
        ("Where was the red kite found?", "p2", "26..46  under the footbridge"),
        ("When was the red kite lost?", "p1", "25..32  Tuesday"),
    ] {
        let got = answers::run(&Settings::of(&[
            ("server", &at),
            ("model", "passages"),
            ("qa-model", "answers"),
            ("query", q),
            ("text", "The red kite was lost on Tuesday."),
            ("text", "🚲 Mina found the red kite under the footbridge."),
            ("text", "The red train left at noon."),
        ]))
        .await
        .unwrap();
        let best = got.lines().nth(1).unwrap();
        assert!(best.starts_with(first) && best.contains(span), "{got}");
        assert!(got.contains("abstained"));
    }
    server.stop().await;
}
