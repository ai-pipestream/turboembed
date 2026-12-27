//! The rules run without a sparse model. The local bundle is opt-in.
use std::path::Path;
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/salience.rs"]
mod salience;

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
async fn sparse_weights_belong_to_the_passage_and_counts_to_chunks() {
    let Some(path) = std::env::var_os("TURBO_MANUAL_SPARSE_BUNDLE") else {
        eprintln!("skipped: set TURBO_MANUAL_SPARSE_BUNDLE to the local OpenSearch bundle");
        return;
    };
    let s = serve(&turbo_pins::require(&path)).await;
    let got = run(&s, "sparse").await.unwrap();
    assert!(got.starts_with(&run(&s, "keywords").await.unwrap()));
    for expected in [
        "173 terms, 162 added",
        "4671  2.3626  express  2",
        "2314  1.6786  river  1",
        "3345  1.6304  train  3",
        "5485  1.3319  [added]  0",
    ] {
        assert!(got.contains(expected), "{got}");
    }
    let chunks: Vec<_> = got.lines().filter(|l| l.starts_with("Chunk ")).collect();
    assert_eq!(chunks.len(), 3);
    assert!(chunks.iter().all(|s| s.contains("train 1")));
    assert_eq!(chunks.iter().map(|s| s.contains("express 1")).collect::<Vec<_>>(), [true, false, true]);
    let at = format!("http://{}", s.local_addr());
    let mixed =
        salience::run(&Settings::of(&[("server", &at), ("mode", "sparse"), ("text", "東京駅と汽車 時間 駅。")]))
            .await
            .unwrap();
    assert!(mixed.contains("100  0.8348  [UNK]  4"), "{mixed}");
    s.stop().await;
}
