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
mod page;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/retrieval/rerank-and-answers.md"));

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
            ("query", q),
            ("text", "The red kite was lost on Tuesday."),
            ("text", "🚲 Mina found the red kite under the footbridge."),
            ("text", "The red train left at noon."),
        ]))
        .await
        .unwrap();
        // The answers are listed best first, and nothing stands above them.
        let best = got.lines().next().unwrap();
        assert!(best.starts_with(first) && best.contains(span), "{got}");
        assert!(got.contains("abstained"));
    }

    // The first passage of an answer: its name, its score and what was found in it.
    let best = |got: &str| got.lines().next().unwrap().split("  ").map(str::to_owned).collect::<Vec<_>>();
    let found = answers::run(&changed(&at, &LESSON.block("answers", 0), &[])).await.unwrap();
    assert_eq!((best(&found)[0].as_str(), best(&found)[3].as_str()), ("p2", "under the footbridge"), "{found}");
    // Asked where it was lost, two passages score high and neither has a place in it.
    let lost = answers::run(&changed(&at, &LESSON.block("answers", 1), &[])).await.unwrap();
    let said = LESSON.says("Two passages score above 0.99, and neither of them has the answer.");
    assert_eq!(lost.matches("  0.99").count(), 2, "{said} {lost}");
    assert_eq!(lost.matches("  abstained").count(), 3, "{said} {lost}");
    let said = LESSON.says("Ask *Who made the red kite?* The best passage scores 0.87101.");
    let made = changed(&at, &LESSON.block("answers", 0), &[("query", "Who made the red kite?")]);
    let made = answers::run(&made).await.unwrap();
    assert_eq!(best(&made)[1..], ["0.87101", "abstained"], "{said} {made}");
    assert_eq!(made.matches("  abstained").count(), 3, "{said} {made}");
    server.stop().await;
}
