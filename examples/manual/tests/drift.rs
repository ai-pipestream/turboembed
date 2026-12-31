//! Check reports on a listener with its own vocabulary store.
use turbo_client::proto::search::{
    ListCollectionsRequest, ListIndexesRequest, turbo_search_service_client::TurboSearchServiceClient,
};
use turbo_client::proto::vocabulary::{
    LearnVocabularyDocument, LearnVocabularyHeader, LearnVocabularyRequest, ListVocabulariesRequest,
    learn_vocabulary_request::Frame, turbo_vocabulary_service_client::TurboVocabularyServiceClient,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

#[allow(dead_code)]
#[path = "../../../manual/examples/drift.rs"]
mod drift;
mod page;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/retrieval/vocabulary-and-drift.md"));

#[test]
fn an_incomplete_vocabulary_cannot_supply_the_baseline() {
    let text = "# turbo-vocabulary 1\n# language=en\nterm\tkind\ttf\nkite\tterm\t2\n";
    assert_eq!(drift::terms(text, 1).unwrap(), ["kite"]);
    assert!(drift::terms(text, 2).is_err());
    assert!(drift::terms("", 0).is_err());
}

#[tokio::test]
async fn reports_compare_each_upload_to_the_same_baseline_and_leave_the_readers_file_alone() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={path},device=cpu,sessions=1")).unwrap();
    let store = Scratch::at(std::env::temp_dir().join(drift::names().0));
    std::fs::create_dir(&store).unwrap();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![model],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, vocabulary: Some(store.to_path_buf()), ..Serve::default() },
    )
    .await
    .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let mut v = TurboVocabularyServiceClient::connect(at.clone()).await.unwrap();
    let mut search = TurboSearchServiceClient::connect(at.clone()).await.unwrap();
    let frames = [
        Frame::Header(LearnVocabularyHeader { language: "en".into(), lowercase: true, ..Default::default() }),
        Frame::Document(LearnVocabularyDocument { text: "red kite".into() }),
        Frame::Document(LearnVocabularyDocument { text: "blue kite".into() }),
    ]
    .map(|frame| LearnVocabularyRequest { frame: Some(frame) });
    let reader = v.learn_vocabulary(turbo_client::request_stream(frames)).await.unwrap().into_inner();
    let input = Settings::of(&[
        ("server", &at),
        ("seed", "red kite"),
        ("seed", "blue kite"),
        ("text", "red kite"),
        ("text", "red train"),
        ("text", "train train kite"),
        ("text", "none"),
    ]);
    let (one, two) = tokio::join!(drift::run(&input), drift::run(&input));
    let (a, b) = (one.unwrap(), two.unwrap());
    for report in [&a, &b] {
        assert!(report.contains("1  0.0%  (none)"));
        assert!(report.contains("2  50.0%  train"));
        assert!(report.contains("3  66.7%  train"));
        assert!(report.contains("4  100.0%  none  none"));
    }
    assert_ne!(a.split("vocabulary ").last(), b.split("vocabulary ").last());
    let left = v.list_vocabularies(ListVocabulariesRequest {}).await.unwrap().into_inner().vocabularies;
    assert_eq!(left, [reader]);
    assert!(search.list_indexes(ListIndexesRequest {}).await.unwrap().into_inner().indexes.is_empty());
    assert!(search.list_collections(ListCollectionsRequest {}).await.unwrap().into_inner().collections.is_empty());
    server.stop().await;
}

/// The exercises of the lesson. A report counts words and asks no model, so the small test model gives them all.
#[tokio::test]
async fn the_exercises_give_what_the_lesson_says() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("bundle={path},device=cpu,sessions=1")).unwrap();
    let store = Scratch::at(std::env::temp_dir().join(drift::names().0));
    std::fs::create_dir(&store).unwrap();
    let serve = Serve { admin: true, vocabulary: Some(store.to_path_buf()), ..Serve::default() };
    let server =
        Server::start("127.0.0.1:0".parse().unwrap(), vec![model], DEFAULT_MAX_MESSAGE_BYTES, serve).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let block = LESSON.block("drift", 0);
    // The reading, the terms and the text of each report.
    let ask = |block: &[(&str, &str)], changes: &[(&str, &str)]| {
        let settings = changed(&at, block, changes);
        async move {
            let got = drift::run(&settings).await.unwrap();
            let reports = got.lines().filter(|l| l.starts_with(|c: char| c.is_ascii_digit()));
            let rows: Vec<Vec<String>> =
                reports.map(|l| l.split("  ").skip(1).map(str::to_owned).collect::<Vec<_>>()).collect();
            (got.lines().next().unwrap().split(", ").count(), rows)
        }
    };
    let reads = |rows: &[Vec<String>], text: &str| rows.iter().find(|r| r[2] == text).expect(text).clone();

    let (words, first) = ask(&block, &[]).await;
    assert_eq!(words, 11, "{}", LESSON.says("That makes 11."));
    for (line, text, reading) in [
        ("*The red kite had a long tail.* All seven are on the list: 0.0%.", "the red kite had a long tail", "0.0%"),
        (
            "*The train left the station at noon.* Five of seven aren't: 71.4%.",
            "the train left the station at noon",
            "71.4%",
        ),
        (
            "*The red kite flew over the train.* Down to one in seven, 14.3%.",
            "the red kite flew over the train",
            "14.3%",
        ),
        ("*a kite fell on the train* gets 50.0% partly for *fell* and *on*.", "a kite fell on the train", "50.0%"),
    ] {
        assert_eq!(reads(&first, text)[0], reading, "{}", LESSON.says(line));
    }
    assert_eq!(reads(&first, "a kite fell on the train")[1], "fell, on, train");

    // The club takes up trains: one line more in the first box.
    LESSON.says("```text the train left the station ```");
    let (_, then) = ask(&block, &[("seed", "the train left the station")]).await;
    let said = LESSON.says("It's 33.3% now. *Train* is on the list, *fell* and *on* still aren't.");
    assert_eq!(reads(&then, "a kite fell on the train")[..2], ["33.3%", "fell, on"], "{said}");
    let said = LESSON.says("The last document goes from 14.3% to 0.0%. The river stays outside.");
    assert_eq!(reads(&then, "the red kite flew over the train")[0], "0.0%", "{said}");
    assert!(reads(&then, "the train crossed the river")[1].contains("river"), "{said}");

    LESSON.says("Put *train train kite* in the second box, alone, with the two lines you began with in the first.");
    let seeds: Vec<_> = block.iter().copied().filter(|(key, _)| *key == "seed").collect();
    let (_, twice) = ask(&seeds, &[("text", "train train kite")]).await;
    let said = LESSON.says("so the reading is 66.7%. The pile gets *train* only once.");
    assert_eq!(twice, [["66.7%", "train", "train train kite"]], "{said}");
    server.stop().await;
}
