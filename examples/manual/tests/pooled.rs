//! The same cuts and pair order in both readings.
use std::path::{Path, PathBuf};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/pooled.rs"]
mod pooled;

async fn serve(bundle: &Path) -> (Server, String) {
    let model =
        ModelConfig::parse(&format!("name={},bundle={},device=cpu,sessions=1", "all-minilm-l6-v2", bundle.display()))
            .unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

#[test]
fn upper_triangle_has_each_pair_once() {
    assert_eq!(pooled::pairs(4).collect::<Vec<_>>(), [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
}

async fn compare(at: &str, text: &str, max: &str) -> turbo_manual_examples::Answer {
    pooled::run(&Settings::of(&[("server", at), ("model", "all-minilm-l6-v2"), ("max-tokens", max), ("text", text)]))
        .await
}

#[tokio::test]
async fn one_chunk_has_no_pairs() {
    let (server, at) = serve(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")).await;
    let why = compare(&at, "Hello.", "11").await.unwrap_err().to_string();
    assert!(why.contains("two to eight"), "{why}");
    server.stop().await;
}

#[tokio::test]
async fn the_repeated_sentence_has_different_vectors_in_context() {
    let Some(dir) = std::env::var_os("TURBO_E2E_LESSON_BUNDLES") else {
        eprintln!("skipped: set TURBO_E2E_LESSON_BUNDLES to run the MiniLM lesson");
        return;
    };
    let (server, at) = serve(&turbo_pins::require(PathBuf::from(dir).join("all-minilm-l6-v2"))).await;
    let lesson = include_str!("../../../manual/chunking/single-pass-vectors.md");
    let settings = lesson.split_once("```turbo run pooled\n").unwrap().1.split_once("```").unwrap().0;
    let mut args = vec![("server", at.as_str())];
    args.extend(
        settings
            .lines()
            .filter_map(|l| l.split_once(": "))
            .filter(|(k, _)| pooled::SETTINGS.contains(k) || *k == "text"),
    );
    let got = pooled::run(&Settings::of(&args)).await.unwrap();
    assert!(got.starts_with("23 pieces in one window"), "{got}");
    assert_eq!(got.matches("We left the bank.").count(), 2);
    assert_eq!(got.matches(" and ").count(), 6);
    let line = got.lines().find(|l| l.contains("2 and 4")).unwrap();
    // Allow one unit in the last displayed place for Together only.
    let cells: Vec<_> = line.split_whitespace().collect();
    assert!(matches!(cells.as_slice(), ["2", "and", "4", "0.9775" | "0.9776" | "0.9777", "1.0000"]), "{got}");
    let why = compare(&at, "The bank approved a loan.", "3").await.unwrap_err().to_string();
    assert!(why.contains("shorten the sentences"), "{why}");
    let long = ("The ".to_owned() + &"red ".repeat(40) + "cat. ").repeat(7);
    let why = compare(&at, &long, "50").await.unwrap_err().to_string();
    assert!(why.contains("one window"), "{why}");
    server.stop().await;
}
