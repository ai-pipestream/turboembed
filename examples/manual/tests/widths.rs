//! Requests, refusal on a single-width model and the lesson's real comparison.
use std::path::Path;
use turbo_client::proto::infer_parameter::ParameterChoice::{Int64Param, StringParam};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

mod page;
#[allow(dead_code)]
#[path = "../../../manual/examples/widths.rs"]
mod widths;
use page::Page;

const LESSON: Page = Page(include_str!("../../../manual/vectors/prompts-pooling-widths.md"));

async fn serve(bundle: &Path) -> (Server, String) {
    let model =
        ModelConfig::parse(&format!("name={},bundle={},device=cpu,sessions=1", widths::MODEL, bundle.display()))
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
fn a_short_query_and_a_full_passage_use_different_parameters() {
    for (prompt, width, mean, role, pooling) in
        [(true, 256, false, "PROMPT_QUERY", "POOLING_CLS"), (false, 768, true, "PROMPT_NONE", "POOLING_MEAN")]
    {
        let request = widths::request("model", &["Ship"], prompt, width, mean);
        let option = |k: &str| request.parameters[k].parameter_choice.clone().unwrap();
        assert_eq!(option("prompt_role"), StringParam(role.into()));
        assert_eq!(option("pooling"), StringParam(pooling.into()));
        assert_eq!(option("truncate"), StringParam("TRUNCATE_NONE".into()));
        assert_eq!(option("normalize"), StringParam("NORMALIZE_L2".into()));
        assert_eq!(option("output_dim"), Int64Param(width as i64));
    }
}

#[test]
fn ties_keep_their_places_and_a_near_tie_is_ranked_before_rounding() {
    let docs = [vec![1., 0.], vec![1., 0.], vec![1., 0.001], vec![-1., 0.]];
    assert_eq!(widths::scores(&[1., 0.], &docs), ["1.0000 (#1)", "1.0000 (#1)", "1.0000 (#3)", "-1.0000 (#4)"]);
}

#[tokio::test]
async fn one_passage_or_one_width_cannot_make_the_comparison() {
    let (server, at) = serve(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-bert-bundle")).await;
    let pairs = [("server", at.as_str()), ("query", "Who?"), ("text", "Fogg"), ("text", "Passepartout")];
    let reason = |s: String, part: &str| assert!(s.contains(part), "{s}");
    reason(widths::run(&Settings::of(&pairs[..3])).await.unwrap_err().to_string(), "two to six");
    reason(widths::run(&Settings::of(&pairs)).await.unwrap_err().to_string(), "widths 768 and 256");
    server.stop().await;
}

#[tokio::test]
async fn the_real_lesson_answers_when_its_bundle_is_installed() {
    let Some(dir) = std::env::var_os("TURBO_E2E_WIDTHS_BUNDLE") else {
        eprintln!("skipped: set TURBO_E2E_WIDTHS_BUNDLE for the Snowflake comparison");
        return;
    };
    let (server, at) = serve(&turbo_pins::require(dir)).await;
    let mut pairs = vec![("server", at.as_str())];
    pairs.extend(LESSON.block("widths", 0));
    let got = widths::run(&Settings::of(&pairs)).await.unwrap();
    assert!(got.contains("Represent this sentence for searching relevant passages: How did Fogg"), "{got}");
    let ship = got.lines().find(|line| line.starts_with("Fogg sailed")).unwrap();
    let ranks: Vec<_> = ship.split_whitespace().filter(|word| word.starts_with("(#")).collect();
    assert_eq!(ranks, ["(#2)", "(#1)", "(#1)", "(#2)"], "{got}");
    // By how much the ship leads the train, with all the numbers and with a third of them.
    let scores = |start: &str| -> Vec<f64> {
        let line = got.lines().find(|line| line.starts_with(start)).unwrap();
        line.split_whitespace().filter_map(|word| word.parse().ok()).collect()
    };
    let (ship, train) = (scores("Fogg sailed"), scores("The train took"));
    let said = LESSON.says("By how much? 0.5051 to 0.5006, or 0.0045. With all 768 numbers the lead was 0.0105.");
    assert_eq!((ship[2], train[2]), (0.5051, 0.5006), "{said} {got}");
    let lead = |column: usize| format!("{:.4}", ship[column] - train[column]);
    assert_eq!((lead(2), lead(1)), ("0.0045".to_owned(), "0.0105".to_owned()), "{said} {got}");
    let said = LESSON.says("a passage goes from 3,072 bytes to 1,024. A million passages save 2,048,000,000 bytes.");
    let [all, short] = [768, 256].map(|numbers| numbers * size_of::<f32>());
    assert_eq!((all, short, 1_000_000 * (all - short)), (3072, 1024, 2_048_000_000), "{said}");
    let long = "a ".repeat(540) + "ship";
    for key in ["text", "query"] {
        let mut too_long = pairs.clone();
        too_long.iter_mut().find(|p| p.0 == key).unwrap().1 = long.as_str();
        let why = widths::run(&Settings::of(&too_long)).await.unwrap_err().to_string();
        assert!(why.contains("CAPACITY"), "{why}");
    }
    server.stop().await;
}
