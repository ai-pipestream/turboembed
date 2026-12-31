//! A complete training and two inference calls on an isolated server.
use turbo_client::proto::training::{
    ListStaticModelsRequest, turbo_training_service_client::TurboTrainingServiceClient,
};
use turbo_kserve::{
    Serve, Server,
    config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig},
};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

#[allow(dead_code)]
#[path = "../../../manual/examples/distill.rs"]
mod distill;
mod page;
use page::{Page, changed};

const LESSON: Page = Page(include_str!("../../../manual/models/train-static.md"));

#[tokio::test]
async fn the_page_and_the_program_offer_the_same_widths_and_lines() {
    let lines = [("text", "hello world"), ("text", "world hello")];
    let ask = |more: &[(&'static str, &'static str)], texts: usize| {
        let mut pairs = more.to_vec();
        pairs.extend(&lines[..texts]);
        Settings::of(&pairs)
    };
    let why = |answer: turbo_manual_examples::Answer| answer.unwrap_err().to_string();
    assert!(why(distill::run(&ask(&[("dims", "17")], 2)).await).contains("16, 64 or 256"));
    assert!(why(distill::run(&ask(&[], 1)).await).contains("two to five lines"));
    assert_eq!(distill::training("small", "table-1", 64).pca_dims, 64);
}

#[tokio::test]
async fn the_model_is_verified_used_and_removed() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/tiny-bert-bundle");
    let teacher = ModelConfig::parse(&format!("name=small,bundle={path},device=cpu,sessions=1")).unwrap();
    let dir = Scratch::at(std::env::temp_dir().join(format!("distill-lesson-{}", std::process::id())));
    std::fs::create_dir(&dir).unwrap();
    let server = Server::start(
        "127.0.0.1:0".parse().unwrap(),
        vec![teacher],
        DEFAULT_MAX_MESSAGE_BYTES,
        Serve { admin: true, training: Some(dir.to_path_buf()), ..Default::default() },
    )
    .await
    .unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let input = Settings::of(&[
        ("server", &at),
        ("teacher", "small"),
        ("text", "hello world"),
        ("text", "world hello"),
        ("text", "hello"),
    ]);
    let mut said = Vec::new();
    let got = distill::told(&input, |line| said.push(line.to_owned())).await.unwrap();
    for word in ["Right group: teacher ", "small: 3 vectors", "3 vectors of 16 numbers", "Removed table-"] {
        assert_eq!(got.matches(word).count(), 1, "{word}: {got}");
    }
    // Each stage is told once, while it happens, and the answer does not tell it again.
    let stages: Vec<_> = said[1..].iter().filter(|line| !line.starts_with("EMBEDDING")).cloned().collect();
    let names: Vec<_> = stages.iter().map(|line| line.split(' ').next().unwrap()).collect();
    assert_eq!(names, ["ADMITTED", "KEPT", "REDUCED", "MEASURED", "SEALED", "LOADED"], "{said:?}");
    assert!(said.iter().any(|line| line.starts_with("EMBEDDING ")), "{said:?}");
    assert!(said.iter().all(|line| !got.contains(line.as_str())), "{said:?} and {got}");
    let mut client = TurboTrainingServiceClient::connect(at).await.unwrap();
    assert!(client.list_static_models(ListStaticModelsRequest {}).await.unwrap().into_inner().models.is_empty());
    server.stop().await;
}

/// The lesson's table: three widths, each trained for real on the CPU.
#[tokio::test]
async fn more_numbers_bring_the_quality_back_and_never_the_order() {
    let Some(bundles) = std::env::var_os("TURBO_E2E_LESSON_BUNDLES") else {
        eprintln!("skipped: set TURBO_E2E_LESSON_BUNDLES to train the lesson's tables");
        return;
    };
    let bundle = turbo_pins::require(std::path::Path::new(&bundles).join("all-minilm-l6-v2"));
    let teacher = ModelConfig::parse(&format!("name=minilm,bundle={},device=cpu,sessions=1", bundle.display()));
    let dir = Scratch::at(std::env::temp_dir().join(format!("distill-widths-{}", std::process::id())));
    std::fs::create_dir(&dir).unwrap();
    let serve = Serve { admin: true, training: Some(dir.to_path_buf()), ..Default::default() };
    let models = vec![teacher.unwrap()];
    let server = Server::start("127.0.0.1:0".parse().unwrap(), models, DEFAULT_MAX_MESSAGE_BYTES, serve).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    let block = LESSON.block("distill", 0);
    for (dims, line) in [
        ("16", "| 16 | 72.5% | 1.000 | 1,953,496 |"),
        ("64", "| 64 | 95.0% | 1.000 | 7,813,720 |"),
        ("256", "| 256 | 99.2% | 1.000 | 31,254,616 |"),
    ] {
        let said = LESSON.says(line);
        let cells: Vec<_> = said.trim_matches('|').split('|').map(str::trim).collect();
        let mut stages = Vec::new();
        let settings = changed(&at, &block, &[("dims", dims)]);
        let got = distill::told(&settings, |line| stages.push(line.to_owned())).await.unwrap();
        assert!(got.starts_with(&format!("Right group: teacher 100.0%, table {}\n", cells[1])), "{said} {got}");
        // The first row of each square: the dogs with the cats, and with the trains.
        let first = |title: &str| {
            let row = got.lines().skip_while(|l| !l.contains(title)).nth(1).unwrap();
            row.split_whitespace().map(str::to_owned).collect::<Vec<_>>()
        };
        assert_eq!(first(&format!("vectors of {dims} numbers"))[1], cells[2], "{said} {got}");
        let teacher = LESSON.says("| the teacher, 384 | 100.0% | 0.987 |");
        assert_eq!(first("minilm: 4 vectors of 384 numbers")[1], "0.987", "{teacher} {got}");
        if dims == "16" {
            let said = LESSON.says("*Dogs chase trains* went up too, from 0.664 to 0.855.");
            let both = [first("minilm: 4 vectors")[2].clone(), first("vectors of 16 numbers")[2].clone()];
            assert_eq!(both, ["0.664", "0.855"], "{said} {got}");
            let said = LESSON.says("The teacher's vocabulary has 30,522 entries. 29,525 are worth asking about.");
            assert!(stages.iter().any(|l| l == "KEPT 29525/30522"), "{said} {stages:?}");
        }
    }
    server.stop().await;
}
