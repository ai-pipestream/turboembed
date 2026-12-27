//! Cold server refusal and the two locally supplied teaching packages.
use std::path::Path;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/relations.rs"]
mod relations;

fn example(server: &str, text: &str, labels: &str) -> Settings {
    Settings::of(&[
        ("model", "gliner-small"),
        ("relation-model", "relations"),
        ("server", server),
        ("text", text),
        ("labels", labels),
    ])
}

#[test]
fn only_within_sentence_pairs_and_no_empty_labels() {
    let request = relations::request(&example("", "Maya founded Birch Labs.", "founded, based in")).unwrap();
    assert_eq!(request.steps.last().unwrap(), "turbo:zero-shot-relations");
    let schema = request.relations.unwrap();
    assert!(schema.within_sentence);
    assert_eq!(schema.threshold, Some(0.5));
    assert_eq!(schema.labels[1].name, "based in");
    for labels in ["", "founded,", "a,b,c,d,e"] {
        assert!(relations::schema(labels).is_err());
    }
}

#[tokio::test]
async fn missing_models_are_not_a_successful_empty_prediction() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={},device=cpu,sessions=1", dir.display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let result = relations::run(&example(&at, "Maya founded Birch Labs.", "founded")).await;
    assert!(result.is_err(), "{result:?}");
    server.stop().await;
}

#[tokio::test]
async fn mention_indexes_and_negation_in_the_real_lesson() {
    let Ok(server) = std::env::var("TURBO_MANUAL_RELATIONS_SERVER") else {
        eprintln!("skipped: set TURBO_MANUAL_RELATIONS_SERVER for the two teaching packages");
        return;
    };
    let body = include_str!("../../../manual/entities/relations.md")
        .split_once("```turbo run relations\n")
        .unwrap()
        .1
        .split_once("```")
        .unwrap()
        .0;
    let field = |prefix: &str| body.lines().find_map(|l| l.strip_prefix(prefix)).unwrap();
    let text = field("text: ");
    let labels = field("labels: ");
    let run = |text: &str, labels: &str| {
        let request = example(&server, text, labels);
        async move { relations::run(&request).await.unwrap() }
    };
    let both = run(text, labels).await;
    assert!(
        both.contains("[0] Maya Chen -> founded -> [1] Birch Labs")
            && both.contains("[3] Birch Labs -> based in -> [4] Paris"),
        "{both}"
    );
    // The last three mentions are outside the declared index bound.
    let first = run(text, "founded").await;
    assert!(first.contains("5 mentions, 1 relation") && first.contains("-> founded ->"), "{first}");
    let short = text.split_once(". ").unwrap().0.to_owned() + ".";
    let moved = run(&short, labels).await;
    assert!(moved.contains("based in -> [2] London  score 1.000"), "{moved}");
    let denied = run(&short.replace("founded", "did not found"), labels).await;
    assert!(denied.contains("founded -> [1] Birch Labs  score 0.935"), "{denied}");
    assert_eq!(run("It was sunny.", labels).await, "0 mentions, 0 relations\n");
}
