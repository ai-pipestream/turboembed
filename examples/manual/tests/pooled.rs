//! The same cuts and pair order in both readings.
use std::path::{Path, PathBuf};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

mod page;
#[allow(dead_code)]
#[path = "../../../manual/examples/pooled.rs"]
mod pooled;
use page::Page;

const LESSON: Page = Page(include_str!("../../../manual/chunking/single-pass-vectors.md"));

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
    // The lesson has two blocks: a question first, then the pairs.
    let settings = |nth: usize| {
        let mut args = vec![("server", at.as_str())];
        args.extend(LESSON.block("pooled", nth));
        Settings::of(&args)
    };
    let asked = pooled::run(&settings(0)).await.unwrap();
    let place = |chunk: &str| {
        let row = asked
            .lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>())
            .find(|c| c.len() == 5 && c[0] == chunk && c[2].starts_with("(#"));
        row.map(|c| (c[2], c[4])).unwrap()
    };
    assert_eq!((place("1").0, place("2").1), ("(#1)", "(#1)"), "{asked}");
    assert_eq!(asked.matches("(#1)").count(), 2, "{asked}");
    let got = pooled::run(&settings(1)).await.unwrap();
    assert!(got.starts_with("23 pieces in one window"), "{got}");
    assert_eq!(got.matches("We left the bank.").count(), 2);
    assert_eq!(got.matches(" and ").count(), 6);
    let line = got.lines().find(|l| l.contains("2 and 4")).unwrap();
    // Allow one unit in the last displayed place for Together only.
    let cells: Vec<_> = line.split_whitespace().collect();
    assert!(matches!(cells.as_slice(), ["2", "and", "4", "0.9775" | "0.9776" | "0.9777", "1.0000"]), "{got}");
    // The copy nearer to the ducks is chunk 2, against the story one would like to tell.
    let together = |pair: &str| got.lines().find(|l| l.starts_with(pair)).unwrap().split_whitespace().nth(3).unwrap();
    let said = LESSON.says(
        "The copy nearer to the ducks is chunk 2, with 0.7791. Chunk 4, which comes right after them, has 0.7690.",
    );
    assert_eq!((together("2 and 3"), together("3 and 4")), ("0.7791", "0.7690"), "{said} {got}");
    let why = compare(&at, "The bank approved a loan.", "3").await.unwrap_err().to_string();
    assert!(why.contains("shorten the sentences"), "{why}");
    let long = ("The ".to_owned() + &"red ".repeat(40) + "cat. ").repeat(7);
    let why = compare(&at, &long, "50").await.unwrap_err().to_string();
    assert!(why.contains("one window"), "{why}");
    server.stop().await;
}
