//! Verify both joins and the lifetime of the index on a real listener.
use turbo_client::proto::search::{
    CreateIndexRequest, IndexSpec, ListCollectionsRequest, ListIndexesRequest, ModelIdentity, SpaceSpec,
    turbo_search_service_client::TurboSearchServiceClient,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

mod page;
#[allow(dead_code)]
#[path = "../../../manual/examples/search.rs"]
mod search;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/retrieval/index-and-search.md"));

#[test]
fn only_two_to_five_words_and_the_two_taught_joins() {
    for query in ["", "red", "red kite!", "a b c d e f"] {
        assert!(search::request("idx".into(), query, "score").is_err());
    }
    assert!(search::request("idx".into(), "Red Kite", "unknown").is_err());
}

#[tokio::test]
async fn each_join_leaves_the_readers_index_alone() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={path},device=cpu,sessions=1")).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let mut client = TurboSearchServiceClient::connect(at.clone()).await.unwrap();
    let model = ModelIdentity { id: "reader".into(), revision: "v1".into(), sha256: "ab".repeat(32) };
    let space = SpaceSpec { model: Some(model), dim: 16, ..Default::default() };
    let spec = IndexSpec { index_name: "lesson-reader".into(), space: Some(space), ..Default::default() };
    client.create_index(CreateIndexRequest { spec: Some(spec), ..Default::default() }).await.unwrap();
    for (fusion, query, expected) in [
        ("score", "red kite", "0.24562 + 0.24562 = 0.49125  doc-1"),
        ("rank", "red kite", "0.01613 + 0.01639 = 0.03252  doc-1"),
        ("rank", "blue whale", "No matching chunks."),
    ] {
        let got = search::run(&Settings::of(&[
            ("server", &at),
            ("query", query),
            ("fusion", fusion),
            ("text", "A red kite circled the hill."),
            ("text", "The kite was red."),
            ("text", "A red fox slept."),
        ]))
        .await
        .unwrap();
        assert!(got.contains(expected) && got.contains("Deleted lesson-"), "{got}");
        let left = client.list_indexes(ListIndexesRequest {}).await.unwrap().into_inner().indexes;
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].index_name, "lesson-reader");
        assert!(client.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections.is_empty());
    }
    server.stop().await;
}

/// Each row of the answer: words, phrase, together, and the document.
fn rows(got: &str) -> Vec<[String; 4]> {
    let row = |line: &str| {
        let (words, rest) = line.split_once(" + ")?;
        let (phrase, rest) = rest.split_once(" = ")?;
        let mut cells = rest.splitn(3, "  ");
        let (score, text) = (cells.next()?, cells.nth(1)?);
        Some([words, phrase, score, text].map(str::to_owned))
    };
    got.lines().filter(|line| line.starts_with('0')).map(|line| row(line).expect(line)).collect()
}

/// The words, the phrase, what the two make together, and the document.
fn row<'a>(rows: &'a [[String; 4]], text: &str) -> [&'a str; 3] {
    let found = rows.iter().find(|r| r[3] == text).unwrap_or_else(|| panic!("{text} is not in {rows:?}"));
    [&found[0], &found[1], &found[2]]
}

/// The exercises of the lesson. No score here comes from the model, so the small test model gives them all.
#[tokio::test]
async fn the_exercises_give_what_the_lesson_says() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={path},device=cpu,sessions=1")).unwrap();
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, Serve::default())
            .await
            .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let block = LESSON.block("search", 0);
    let ask = |changes: &'static [(&'static str, &'static str)]| {
        let settings = changed(&at, &block, changes);
        async move { rows(&search::run(&settings).await.unwrap()) }
    };
    let [hill, was, fox] = ["A red kite circled the hill.", "The kite was red.", "A red fox slept."];

    let first = ask(&[]).await;
    let said = LESSON.says("Why does *The kite was red* get 0.29136 and *A red kite circled the hill* only 0.24562");
    assert_eq!((row(&first, was)[0], row(&first, hill)[0]), ("0.29136", "0.24562"), "{said}");
    let said = LESSON.says("The fox gets 0.06446 for it.");
    assert_eq!(row(&first, fox), ["0.06446", "0.00000", "0.06446"], "{said}");
    let said = LESSON.says("It gets another 0.24562 and moves up to 0.49125.");
    assert_eq!((first[0][3].as_str(), row(&first, hill)), (hill, ["0.24562", "0.24562", "0.49125"]), "{said}");

    let said = LESSON.says("The word scores don't move, to the last digit.");
    let turned = ask(&[("query", "kite red")]).await;
    for text in [hill, was, fox] {
        let [words, phrase, score] = row(&turned, text);
        assert_eq!((words, phrase, score), (row(&first, text)[0], "0.00000", words), "{said} {text}");
    }
    let said = LESSON.says("*The kite was red* stays on top.");
    assert_eq!(turned[0][3], was, "{said}");

    LESSON.says("Add the line *Red, kites are there.* and go back to *red kite*.");
    let said = LESSON.says("The new line wins, with 0.44003.");
    let more = ask(&[("text", "Red, kites are there.")]).await;
    assert_eq!((more[0][3].as_str(), more[0][2].as_str()), ("Red, kites are there.", "0.44003"), "{said}");

    let ranks = ask(&[("fusion", "rank")]).await;
    for (place, (text, line, words, phrase)) in [
        (hill, "| A red kite circled the hill. | second, 1/62 | first, 1/61 | 0.03252 |", 1.0 / 62.0, 1.0 / 61.0),
        (was, "| The kite was red. | first, 1/61 | not on it | 0.01639 |", 1.0 / 61.0, 0.0),
        (fox, "| A red fox slept. | third, 1/63 | not on it | 0.01587 |", 1.0 / 63.0, 0.0),
    ]
    .into_iter()
    .enumerate()
    {
        let said = LESSON.says(line);
        let want = [words, phrase, words + phrase].map(|x: f64| format!("{x:.5}"));
        assert_eq!(
            (ranks[place][3].as_str(), row(&ranks, text)),
            (text, want.each_ref().map(String::as_str)),
            "{said}"
        );
        assert!(line.contains(&want[2]), "{said}");
    }
    server.stop().await;
}
