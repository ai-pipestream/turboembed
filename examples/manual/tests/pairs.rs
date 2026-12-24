//! The `pairs` example, run against a real server in this process (it
//! must serve a model to start; the steps read none): the lesson's
//! printed block from the lesson's own `turbo run pairs` settings, the
//! forms the lesson states, and the refusals.

use std::path::{Path, PathBuf};

use turbo_analysis::DocumentGraph;
use turbo_client::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedResultOptions};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/pairs.rs"]
mod pairs;

const NFC: &str = "turbo:normalize:nfc";
const NFKC: &str = "turbo:normalize:nfkc";
const SPACES: &str = "turbo:normalize:whitespace";
const FOLD: &str = "turbo:normalize:case-fold";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded, and its address. A server
/// starts with a model; the normalization steps read none.
async fn served() -> (Server, String) {
    let listen = "127.0.0.1:0".parse().unwrap();
    let bundle = root().join("testdata/tiny-bert-bundle");
    let model = ModelConfig::parse(&format!("name=tiny-bert,bundle={},device=cpu,sessions=1", bundle.display()));
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn page() -> String {
    std::fs::read_to_string(root().join("manual/text/normalization.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The values of the lesson's `key` lines in its `turbo run pairs` block.
fn block(key: &str) -> Vec<String> {
    let page = page();
    let block = &page[page.find("```turbo run pairs\n").expect("a pairs block")..];
    let block = &block[..block[3..].find("```").expect("the end of the block") + 3];
    let prefix = format!("{key}: ");
    block.lines().filter_map(|l| l.strip_prefix(&prefix)).map(str::to_owned).collect()
}

/// The `text` fence after the link to the program.
fn fence() -> String {
    let page = page();
    let after = &page[page.find("[pairs program](../examples/pairs.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    fence[..fence.find("```").expect("the end of the printed block")].to_owned()
}

async fn run(at: &str, lines: &[&str], steps: &[&str]) -> Result<String, String> {
    let mut settings = vec![("server", at)];
    settings.extend(lines.iter().map(|l| ("pair", *l)));
    settings.extend(steps.iter().map(|s| ("step", *s)));
    pairs::run(&Settings::of(&settings)).await.map_err(|why| why.to_string())
}

/// The `equal since` cell of each row.
fn since(out: &str) -> Vec<&str> {
    out.lines()
        .skip(3)
        .map(|l| {
            let cell = l.split_once(" and ").unwrap().1.trim_start_matches(|c: char| c.is_ascii_digit()).trim_start();
            cell.split_once("  ").unwrap().0
        })
        .collect()
}

/// `text` after `steps`, as the server writes it.
async fn after(at: &str, text: &str, steps: &[&str]) -> String {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        steps: steps.iter().map(|s| (*s).to_owned()).collect(),
        typed_result: Some(TypedResultOptions {
            view: steps.len() as u32,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = pairs::analyzed(at, request).await.unwrap();
    let mut views = DocumentGraph::from_bytes(&answer.graph).unwrap().views;
    views.pop().unwrap().text.unwrap()
}

#[tokio::test]
async fn pairs_prints_the_lessons_block() {
    let (server, at) = served().await;
    let (lines, steps) = (block("pair"), block("step"));
    let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
    let steps: Vec<&str> = steps.iter().map(String::as_str).collect();
    assert_eq!((lines.len(), steps.as_slice()), (8, [NFC, NFKC, FOLD].as_slice()));
    let out = run(&at, &lines, &steps).await.unwrap();
    assert_eq!(out, fence(), "the lesson's block under `pairs program` is the program's output");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");
    let said =
        says("Eight pairs of words go through three normalization steps: five pairs become equal, and three never do.");
    assert_eq!(
        since(&out),
        ["nfc", "nfkc", "nfkc", "case-fold", "case-fold", "never", "never", "never"],
        "{said}\n{out}"
    );
    server.stop().await;
}

#[tokio::test]
async fn the_steps_make_the_forms_the_lesson_states() {
    let (server, at) = served().await;
    let said = says("But `²` counts as a form of `2`, so `10²` becomes `102`, and those are different numbers.");
    assert_eq!(after(&at, "10²", &[NFC, NFKC]).await, "102", "{said}");
    assert_eq!(after(&at, "10²", &[NFC]).await, "10²", "{said}");
    let said = says("The German `ß` becomes `ss`, so `Straße` and `STRASSE` are equal.");
    assert_eq!(after(&at, "Straße", &[FOLD]).await, "strasse", "{said}");
    assert_eq!(after(&at, "STRASSE", &[FOLD]).await, "strasse", "{said}");
    let said = says(
        "The Greek `ς`, an `s` that only stands at the end of a word, becomes the ordinary `σ`, \
         and so `φως` (\"light\") is found in capitals, as `ΦΩΣ`, too.",
    );
    assert_eq!(after(&at, "φως", &[FOLD]).await, "φωσ", "{said}");
    assert_eq!(after(&at, "ΦΩΣ", &[FOLD]).await, "φωσ", "{said}");
    let said = says(
        "it turns that `İ` into an `i` followed by a combining dot (U+0307). \
         You can hardly see the dot, but the word is 10 bytes long with it, and `istanbul` has 8.",
    );
    let folded = after(&at, "İSTANBUL", &[FOLD]).await;
    assert_eq!((folded.as_str(), folded.len(), "istanbul".len()), ("i\u{307}stanbul", 10, 8), "{said}");
    let said = says("none of these steps removes an accent or straightens a quote.");
    assert_eq!(after(&at, "résumé l’Inde", &[NFC, NFKC, FOLD]).await, "résumé l’inde", "{said}");

    // The words stay apart whatever the steps do with spaces and line breaks.
    let two = ["a b | a  b", "Ab | ab"];
    for (steps, want) in [
        (vec![NFC, SPACES, FOLD], ["whitespace", "case-fold"]),
        (vec!["turbo:normalize", SPACES, FOLD], ["normalize", "case-fold"]),
        (vec![SPACES, SPACES, FOLD], ["whitespace", "case-fold"]),
    ] {
        let out = run(&at, &two, &steps).await.unwrap();
        assert!(out.starts_with("2 of the 2 pairs are equal after the last step\n"), "{steps:?}: {out}");
        assert_eq!(since(&out), want, "{steps:?}: {out}");
    }

    // One pair, and one that is equal as sent.
    let one = run(&at, &["a | a"], &[NFC]).await.unwrap();
    assert_eq!(
        one,
        "the pair is equal after the last step\n\n  bytes  equal since  pair\n1 and 1  as sent      a | a\n"
    );
    let not = run(&at, &["a | b"], &[NFC]).await.unwrap();
    assert!(not.starts_with("the pair is not equal after the last step\n"), "{not}");

    // Nothing is left of a word of soft hyphens. It is an empty word, until
    // a step tidies up the spaces around it.
    let invisible = "turbo:normalize:invisible";
    let hyphen = ["\\u{AD} | a"];
    assert_eq!(since(&run(&at, &hyphen, &[invisible]).await.unwrap()), ["never"]);
    let why = run(&at, &hyphen, &[invisible, SPACES]).await.unwrap_err();
    assert_eq!(
        why,
        "a step left nothing of a word, so the pairs can't be told apart after turbo:normalize:whitespace: \
         2 words were sent, and 1 word came back"
    );
    server.stop().await;
}

#[tokio::test]
async fn pairs_refuses_what_it_cannot_run_before_it_calls() {
    // No server is at this address, and none is asked.
    let nowhere = "http://127.0.0.1:9";
    let lines =
        ["ab", "a | b | c", " | b", "a | ", "a\\u{A} | b", "a \\u{7C} b | c", "a \\u{FF5C} b | c", "a \u{ff5c} b | c"];
    for line in lines {
        assert_eq!(
            run(nowhere, &[line], &[NFC]).await.unwrap_err(),
            format!("--pair `{line}` is not two words with one | between them, each on one line")
        );
    }
    assert_eq!(
        run(nowhere, &[], &[NFC]).await.unwrap_err(),
        "the block has no pair: give one or more --pair 'word | word'"
    );
    assert_eq!(
        run(nowhere, &["a | b"], &[]).await.unwrap_err(),
        "the block has no step: give one or more --step turbo:normalize"
    );
    assert_eq!(
        run(nowhere, &["a | b"], &[NFC, "turbo-numeric:numbers"]).await.unwrap_err(),
        "--step `turbo-numeric:numbers` is not a normalization step: \
         this block takes turbo:normalize and turbo:normalize:NAME"
    );
    let extra = Settings::of(&[("server", nowhere), ("text", "a")]);
    assert_eq!(
        pairs::run(&extra).await.unwrap_err().to_string(),
        "--text is not a setting of this block: it takes --pair, --step, --server"
    );
}
