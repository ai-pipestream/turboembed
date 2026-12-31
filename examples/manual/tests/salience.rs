//! The rules run without a sparse model. The local bundle is opt-in.
use std::path::Path;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

mod page;
#[allow(dead_code)]
#[path = "../../../manual/examples/salience.rs"]
mod salience;
use page::Page;

const LESSON: Page = Page(include_str!("../../../manual/retrieval/keywords-and-sparse.md"));

const TEXT: &str = "The express train left the station at noon. A second train waited at the station. The express train crossed the river.";

async fn serve(path: &Path) -> Server {
    let model = ModelConfig::parse(&format!("bundle={},device=cpu,sessions=1", path.display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    server
}

async fn run(server: &Server, mode: &str) -> turbo_manual_examples::Answer {
    let at = format!("http://{}", server.local_addr());
    salience::run(&Settings::of(&[("mode", mode), ("server", &at), ("text", TEXT)])).await
}

#[test]
fn pieces_use_bytes_on_character_boundaries() {
    assert_eq!(salience::source("🚆 express", 5, 12).unwrap(), "express");
    for (a, b) in [(0, 1), (1, 4), (3, 2), (0, 50), (4, 4)] {
        assert!(salience::source("🚆 express", a, b).is_err());
    }
}

#[tokio::test]
async fn station_has_two_rows_and_a_zero_still_has_a_row() {
    let s = serve(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")).await;
    let got = run(&s, "keywords").await.unwrap();
    assert!(got.contains("1.0000  express train left"));
    assert_eq!(got.matches("0.6822  station").count(), 2);
    assert!(got.contains("0.0000  river"));
    assert!(run(&s, "sparse").await.is_err());
    s.stop().await;
}

#[tokio::test]
async fn keywords_take_no_guess_and_no_search() {
    for key in ["guess", "query", "model"] {
        let why = salience::run(&Settings::of(&[("mode", "keywords"), (key, "ferry"), ("text", TEXT)])).await;
        assert!(why.unwrap_err().to_string().contains("no model, guesses or search"), "{key}");
    }
}

#[test]
fn a_guess_has_a_number_only_as_one_known_piece() {
    // "ferry" is one piece, "tidewater" two, and piece 100 stands for what the vocabulary lacks.
    let words = ["ferry", "tidewater", "駅"];
    let pieces = [(7, 0, 5), (8, 6, 10), (9, 10, 15), (100, 16, 19)];
    assert_eq!(salience::numbers(&words, &pieces), [Some(7), None, None]);
}

#[tokio::test]
async fn sparse_weights_guesses_and_a_search_for_a_word_that_is_not_there() {
    let Some(path) = std::env::var_os("TURBO_MANUAL_SPARSE_BUNDLE") else {
        eprintln!("skipped: set TURBO_MANUAL_SPARSE_BUNDLE to the local OpenSearch bundle");
        return;
    };
    let s = serve(&turbo_pins::require(&path)).await;
    let got = run(&s, "sparse").await.unwrap();
    for expected in [
        "173 terms, 162 added",
        "4671  2.3626  express  2",
        "2314  1.6786  river  1",
        "3345  1.6304  train  3",
        "5485  1.3319  [added]  0",
    ] {
        assert!(got.contains(expected), "{got}");
    }
    let at = format!("http://{}", s.local_addr());
    // The lesson's own block: seven of its nine guesses are terms that the model added.
    let block = LESSON.block("salience", 1);
    let mut pairs = vec![("server", at.as_str())];
    pairs.extend(&block);
    let played = salience::run(&Settings::of(&pairs)).await.unwrap();
    assert!(played.starts_with(&got), "{played}");
    let guesses = played.split_once("Guesses\n").unwrap().1;
    assert_eq!(guesses.lines().filter(|l| l.ends_with("  added")).count(), 7, "{played}");
    assert_eq!(guesses.lines().filter(|l| l.ends_with("  no weight")).count(), 2, "{played}");
    assert!(guesses.contains("Search for ferry: 2.7484 from "), "{played}");
    // The bus that never came, and the boat before and after it is in the passage.
    let text = block.iter().find(|(key, _)| *key == "text").unwrap().1;
    let score = async |query: &str, text: &str| {
        let ask = [("server", at.as_str()), ("mode", "sparse"), ("query", query), ("text", text)];
        salience::run(&Settings::of(&ask)).await.unwrap().lines().last().unwrap().to_owned()
    };
    let said = LESSON.says("It scores 2.6401, nearly as much as the ferry.");
    assert_eq!(score("bus", text).await, "Search for bus: 2.6401 from 1 shared term", "{said}");
    LESSON.says("Now put *boat* in place of the last *train* and search for *boat*, which scored 0 before.");
    assert_eq!(score("boat", text).await, "Search for boat: 0.0000 from 0 shared terms");
    let (before, after) = text.rsplit_once("train").unwrap();
    let said = LESSON.says("It goes to 7.6908.");
    assert_eq!(
        score("boat", &format!("{before}boat{after}")).await,
        "Search for boat: 7.6908 from 2 shared terms",
        "{said}"
    );
    let mixed =
        salience::run(&Settings::of(&[("server", &at), ("mode", "sparse"), ("text", "東京駅と汽車 時間 駅。")]))
            .await
            .unwrap();
    assert!(mixed.contains("100  0.8348  [UNK]  4"), "{mixed}");
    s.stop().await;
}
