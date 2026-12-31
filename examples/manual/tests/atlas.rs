//! Check the projection at both scales.
use std::path::{Path, PathBuf};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

#[allow(dead_code)]
#[path = "../../../manual/examples/atlas.rs"]
mod atlas;
mod page;
use page::Page;

const LESSON: Page = Page(include_str!("../../../manual/chunking/levels-and-map.md"));

async fn serve(bundle: &Path) -> (Server, String) {
    let model =
        ModelConfig::parse(&format!("name=potion-base-8M,bundle={},device=cpu,sessions=1", bundle.display())).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

#[test]
fn lookup_reflects_across_the_diagonal() {
    let upper = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let rows = [[1., 0.1, 0.2, 0.3], [0.1, 1., 0.4, 0.5], [0.2, 0.4, 1., 0.6], [0.3, 0.5, 0.6, 1.]];
    for (i, row) in rows.iter().enumerate() {
        for (j, expected) in row.iter().enumerate() {
            assert_eq!(atlas::score(&upper, 4, i, j), *expected);
        }
    }
}

#[tokio::test]
async fn no_map_with_a_single_chunk() {
    let (server, at) = serve(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")).await;
    let result = atlas::run(&Settings::of(&[("server", &at), ("model", "potion-base-8M"), ("text", "Boat.")]))
        .await
        .unwrap_err()
        .to_string();
    assert!(result.contains("two to 64"), "{result}");
    server.stop().await;
}

#[tokio::test]
async fn reading_the_same_story_with_and_without_headings() {
    let Some(dir) = std::env::var_os("TURBO_E2E_LESSON_BUNDLES") else {
        eprintln!("skipped: set TURBO_E2E_LESSON_BUNDLES for the document map");
        return;
    };
    let (server, at) = serve(&turbo_pins::require(PathBuf::from(dir).join("potion-base-8M"))).await;
    let why = atlas::run(&Settings::of(&[
        ("server", &at),
        ("model", "potion-base-8M"),
        ("text", "# !"),
        ("text", "?"),
        ("text", "# --"),
        ("text", "?!"),
    ]))
    .await
    .unwrap_err()
    .to_string();
    assert!(why.contains("words the term river can count"), "{why}");
    let body = include_str!("../../../manual/chunking/levels-and-map.md")
        .split_once("```turbo run atlas\n")
        .unwrap()
        .1
        .split_once("```")
        .unwrap()
        .0;
    let mut pairs = vec![("server", at.as_str())];
    pairs.extend(
        body.lines().filter_map(|l| l.split_once(": ")).filter(|(k, _)| matches!(*k, "model" | "max-tokens" | "text")),
    );
    let got = atlas::run(&Settings::of(&pairs)).await.unwrap();
    assert!(got.contains("Level 0, 12 chunks") && got.contains("Level 1, 4 chunks"), "{got}");
    assert_eq!(got.matches("train 4").count(), 2);
    let row = got.lines().rev().nth(3).unwrap().split_whitespace().collect::<Vec<_>>();
    assert_eq!(row[2..], ["0.213", "0.876"]);
    // What the lesson says of the dots, by the server's cosines of the twelve chunks.
    let square: Vec<Vec<f64>> = got
        .lines()
        .skip_while(|l| !l.starts_with("Cosines"))
        .skip(1)
        .take(12)
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    let of = |a: usize, b: usize| square[a - 1][b - 1];
    let said = LESSON.says("Its closest chunk is 4, at the harbour, with 0.676. With chunk 1 it has 0.522.");
    let closest = (1..12).max_by(|&a, &b| of(12, a).total_cmp(&of(12, b))).unwrap();
    assert_eq!((closest, of(12, 4), of(12, 1)), (4, 0.676, 0.522), "{said} {got}");
    let said = LESSON.says(
        "They nearly touch, and their cosine is 0.578. Chunks 1 and 10 are further apart on the map and score 0.779.",
    );
    assert_eq!((of(2, 11), of(1, 10)), (0.578, 0.779), "{said} {got}");
    // Each dot's place is in brackets after its number.
    let dots: Vec<[f64; 2]> = got
        .lines()
        .skip(1)
        .take(12)
        .map(|l| {
            let (x, y) = l.split_once('(').unwrap().1.split_once(')').unwrap().0.split_once(", ").unwrap();
            [x.parse().unwrap(), y.parse().unwrap()]
        })
        .collect();
    let apart = |a: usize, b: usize| {
        let ([x, y], [u, v]) = (dots[a - 1], dots[b - 1]);
        (x - u).hypot(y - v)
    };
    assert!(apart(2, 11) < 0.02 && apart(1, 10) > 4.0 * apart(2, 11), "{said} {got}");
    pairs.retain(|(_, value)| !value.starts_with('#'));
    let plain = atlas::run(&Settings::of(&pairs)).await.unwrap();
    assert!(plain.contains("Level 0, 12 chunks") && !plain.contains("Level 1"), "{plain}");
    server.stop().await;
}
