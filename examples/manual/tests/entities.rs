//! The lesson's two sentences through the same steps as the page.
use std::path::Path;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/entities.rs"]
mod entities;

const TEXT: &str = "Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.";

#[tokio::test]
async fn rules_print_byte_offsets_and_omit_unknown_names() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={},device=cpu,sessions=1", dir.display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let run = async |method: &str, text: &str| {
        entities::run(&Settings::of(&[("server", &at), ("method", method), ("text", text)])).await.unwrap()
    };
    let rules = run("rules", TEXT).await;
    assert_eq!(
        rules,
        "turbo-namefind:rule-entities (UTF-8 bytes)\n28..43  date  October 2, 1872\n66..73  money  £2,000\n"
    );
    let page = include_str!("../../../manual/entities/three-ways.md");
    assert!(page.contains(&rules));
    assert_eq!(page.matches(TEXT).count(), 3);
    assert!(run("rules", "Phileas Fogg.").await.contains("No mentions found."));
    assert!(run("rules", "He walked.").await.contains("No mentions found."));
    let no_model = Settings::of(&[("server", &at), ("method", "open"), ("text", TEXT), ("labels", "city")]);
    assert!(entities::run(&no_model).await.unwrap_err().to_string().contains("turbo:gliner"));
    // All three: the rules answer, and a line for each step that has no model.
    let all = Settings::of(&[("server", &at), ("method", "all"), ("text", TEXT), ("labels", "city")]);
    let all = entities::run(&all).await.unwrap();
    assert!(all.starts_with(&rules));
    for step in ["turbo-tagger:entities", "turbo:gliner"] {
        assert!(all.contains(&format!("{step}\nNo loaded model serves it.\n")), "{all}");
    }
    server.stop().await;
}

#[tokio::test]
async fn unknown_methods_and_empty_labels_are_refused_before_calling() {
    for (method, labels, reason) in [
        ("head", "city", "--method open"),
        ("open", "city,,person", "--labels"),
        ("all", "", "--labels"),
        ("bad", "city", "choose --method"),
    ] {
        let settings = Settings::of(&[("method", method), ("labels", labels), ("text", TEXT)]);
        assert!(entities::run(&settings).await.unwrap_err().to_string().contains(reason));
    }
}

/// Needs the local WNUT-17 bundle and GLiNER small v2.1 in docs/manual.md.
#[tokio::test]
async fn the_real_heads_mark_the_mentions_the_lesson_shows() {
    let Ok(server) = std::env::var("TURBO_MANUAL_ENTITIES_SERVER") else {
        eprintln!("skipped: set TURBO_MANUAL_ENTITIES_SERVER for the two models");
        return;
    };
    let head = Settings::of(&[("server", &server), ("method", "head"), ("model", "wnut17-minilm"), ("text", TEXT)]);
    let tagged = "wnut17-minilm (UTF-8 bytes)\n0..12  person  Phileas Fogg\n";
    assert_eq!(entities::run(&head).await.unwrap(), tagged);
    let open = Settings::of(&[
        ("server", &server),
        ("method", "open"),
        ("model", "gliner-small"),
        ("text", TEXT),
        ("labels", "person, city, date, price"),
    ]);
    let labelled = "gliner-small (UTF-8 bytes)\n0..12  person  Phileas Fogg\n18..24  city  London\n28..43  date  October 2, 1872\n48..54  city  Bombay\n68..73  price  2,000\n";
    assert_eq!(entities::run(&open).await.unwrap(), labelled);
    // The first block of the lesson: the three one after another.
    let all = Settings::of(&[
        ("server", &server),
        ("method", "all"),
        ("text", TEXT),
        ("labels", "person, city, date, price"),
    ]);
    let all = entities::run(&all).await.unwrap();
    assert!(all.ends_with(&format!("\n{tagged}\n{labelled}")), "{all}");
    // The second block: a label nobody trained it for.
    let own =
        Settings::of(&[("server", &server), ("method", "open"), ("text", TEXT), ("labels", "person, vehicle, price")]);
    assert!(entities::run(&own).await.unwrap().contains("81..89  vehicle  elephant\n"));
}
