//! The `normalize` example, run against a real server in this process
//! (it must serve a model to start; the steps read none): the lesson's
//! printed block from the lesson's own `turbo run normalize` settings,
//! every change the lesson asks the reader to make, and the refusals.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedResultOptions};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/normalize.rs"]
mod normalize;

const INVISIBLE: &str = "turbo:normalize:invisible";
const NFKC: &str = "turbo:normalize:nfkc";
const NFC: &str = "turbo:normalize:nfc";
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

/// The values of the lesson's `key` lines in its `turbo run normalize` block.
fn block(key: &str) -> Vec<String> {
    let page = page();
    let block = &page[page.find("```turbo run normalize\n").expect("a normalize block")..];
    let block = &block[..block[3..].find("```").expect("the end of the block") + 3];
    let prefix = format!("{key}: ");
    block.lines().filter_map(|l| l.strip_prefix(&prefix)).map(str::to_owned).collect()
}

/// The `text` fence after the link to the program.
fn fence() -> String {
    let page = page();
    let after = &page[page.find("[normalize program](../examples/normalize.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    fence[..fence.find("```").expect("the end of the printed block")].to_owned()
}

/// The lesson's block run with `steps` in place of its own, and `more` settings.
async fn printed(at: &str, steps: &[&str], more: &[(&str, &str)]) -> String {
    let (texts, queries) = (block("text"), block("query"));
    let mut pairs = vec![("server", at)];
    pairs.extend(texts.iter().map(|t| ("text", t.as_str())));
    pairs.extend(queries.iter().map(|q| ("query", q.as_str())));
    pairs.extend(steps.iter().map(|s| ("step", *s)));
    pairs.extend_from_slice(more);
    normalize::run(&Settings::of(&pairs)).await.unwrap()
}

/// The text of every view of the lesson's text after `steps`.
async fn views(at: &str, steps: &[&str]) -> Vec<String> {
    let text = block("text").iter().map(|l| normalize::unescaped(l)).collect::<Vec<_>>().join("\n");
    let steps: Vec<String> = steps.iter().map(|s| (*s).to_owned()).collect();
    let views = normalize::normalized(at, &text, &steps).await.unwrap();
    views.into_iter().map(|v| v.text.unwrap()).collect()
}

/// The `found` cell of each view's row, as a number.
fn found(out: &str) -> Vec<usize> {
    let table = out.split("\n\n").nth(1).unwrap();
    let cell = |line: &str| line.split_once(" of ").unwrap().0.split_whitespace().last().unwrap().parse().unwrap();
    table.lines().skip(1).map(cell).collect()
}

/// The queries the last view does not have.
fn lost(out: &str) -> Vec<&str> {
    out.lines().filter_map(|l| l.strip_prefix("not found")).map(str::trim).collect()
}

#[tokio::test]
async fn normalize_prints_the_lessons_block() {
    let (server, at) = served().await;
    let steps = block("step");
    let steps: Vec<&str> = steps.iter().map(String::as_str).collect();
    assert_eq!(steps, [INVISIBLE, NFKC, SPACES, FOLD]);
    let out = printed(&at, &steps, &[]).await;
    assert_eq!(out, fence(), "the lesson's block under `normalize program` is the program's output");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");
    assert_eq!(out, printed(&at, &steps, &[("normalize-query", "yes")]).await);
    server.stop().await;
}

#[tokio::test]
async fn the_server_does_what_the_lesson_says() {
    let (server, at) = served().await;
    let four = [INVISIBLE, NFKC, SPACES, FOLD];

    // Queries as typed: `Phileas Fogg` is found after `nfkc` and lost after `case-fold`.
    let typed = printed(&at, &four, &[("normalize-query", "no")]).await;
    let said = says("is found after `nfkc` and lost again after `case-fold`, so the last view has 5 of the 6.");
    assert_eq!(found(&typed), [0, 1, 4, 5, 5], "{said}\n{typed}");
    assert_eq!(lost(&typed), ["Phileas Fogg"], "{said}");
    let all = views(&at, &four).await;
    assert!(all[2].contains("Phileas Fogg") && !all[4].contains("Phileas Fogg"), "{said}: {all:?}");

    // The whitespace step first.
    let first = [SPACES, INVISIBLE, NFKC, FOLD];
    let said = says("Now `mandat d'arrestation` is never found.");
    assert_eq!(lost(&printed(&at, &first, &[]).await), ["mandat d'arrestation"], "{said}");
    let all = views(&at, &first).await;
    assert!(all.iter().all(|text| !text.contains("mandat d'arrestation")), "{said}: {all:?}");
    let said = says("so the step left a space on each side of it.");
    assert!(all[1].contains("mandat \u{200B} d'arrestation"), "{said}: {:?}", all[1]);
    let said = says("two spaces stayed where your query has one.");
    assert!(all[4].contains("mandat  d'arrestation"), "{said}: {:?}", all[4]);

    // `turbo:normalize` alone, and with the whitespace step after it.
    let said = says(
        "then does what `nfkc` does, then tidies up the spaces. \
         It keeps your line breaks, though, so here it would miss `mandat d'arrestation`.",
    );
    let one = views(&at, &["turbo:normalize"]).await;
    let (sent, made) = (&one[0], &one[1]);
    for gone in ['\u{AD}', '\u{200B}', '\u{301}', '\u{FB01}', '\u{A0}'] {
        assert!(sent.contains(gone) && !made.contains(gone), "{said}: U+{:04X} in {made:?}", gone as u32);
    }
    assert!(made.contains("détective") && made.contains("Je file") && made.contains("Phileas Fogg"), "{said}");
    assert!(!made.contains("  ") && !made.contains(" \n"), "{said}: {made:?}");
    assert_eq!(made.matches('\n').count(), 2, "{said}: {made:?}");
    let alone = printed(&at, &["turbo:normalize"], &[]).await;
    assert_eq!(lost(&alone), ["mandat d'arrestation", "londres"], "{alone}");
    let both = printed(&at, &["turbo:normalize", SPACES], &[]).await;
    let said = says("Adding `turbo:normalize:whitespace` after it finds the phrase, but it costs you the paragraphs");
    assert_eq!(lost(&both), ["londres"], "{said}\n{both}");

    // Two paragraphs, the first of them on two lines.
    let paragraphs = "First paragraph,\nwrapped.\n\nSecond paragraph.";
    let last = async |steps: &[&str]| {
        let steps: Vec<String> = steps.iter().map(|s| (*s).to_owned()).collect();
        normalize::normalized(&at, paragraphs, &steps).await.unwrap().pop().unwrap().text.unwrap()
    };
    assert_eq!(last(&["turbo:normalize"]).await, "First paragraph,\nwrapped.\nSecond paragraph.", "{said}");
    assert_eq!(last(&["turbo:normalize", SPACES]).await, "First paragraph, wrapped. Second paragraph.", "{said}");
    let said = says("For a text with wrapped lines and paragraphs, name the three steps yourself.");
    assert_eq!(last(&[INVISIBLE, NFKC, SPACES]).await, "First paragraph, wrapped.\nSecond paragraph.", "{said}");

    // Without `nfkc`, and with `nfc` in its place.
    let said = says("delete `turbo:normalize:nfkc` and click **Run**. You lose only `détective`.");
    let without = printed(&at, &[INVISIBLE, SPACES, FOLD], &[]).await;
    assert_eq!(lost(&without), ["détective"], "{said}\n{without}");
    let said = says("The whitespace step makes a space of the no-break space too, and `case-fold` writes `ﬁ` as `fi`.");
    let all = views(&at, &[INVISIBLE, SPACES, FOLD]).await;
    assert!(all[1].contains("Phileas\u{A0}Fogg") && all[2].contains("Phileas Fogg"), "{said}: {all:?}");
    assert!(all[2].contains("\u{FB01}le") && all[3].contains("je file voleur"), "{said}: {all:?}");
    let said = says("Then write `turbo:normalize:nfc` in its place, and all six are found again.");
    let nfc = printed(&at, &[INVISIBLE, NFC, SPACES, FOLD], &[]).await;
    assert_eq!(found(&nfc).last(), Some(&6), "{said}\n{nfc}");

    // The same with a `²` in the text: NFC leaves it alone, and NFKC does not.
    let said = says(
        "| do that in a text where `10²` must not become `102` | the same, with `turbo:normalize:nfc` in place of",
    );
    let after = async |steps: [&str; 4]| {
        let steps: Vec<String> = steps.iter().map(|s| (*s).to_owned()).collect();
        normalize::normalized(&at, "10² m", &steps).await.unwrap().pop().unwrap().text.unwrap()
    };
    assert_eq!(after([INVISIBLE, NFC, SPACES, FOLD]).await, "10² m", "{said}");
    assert_eq!(after(four).await, "102 m", "{said}");

    // The table under `Show the text you sent`.
    let out = printed(&at, &four, &[]).await;
    for (query, view, sent) in [
        ("administration", (42, 56), (43, 59)),
        ("détective", (196, 206), (206, 217)),
        ("mandat d'arrestation", (143, 163), (148, 172)),
    ] {
        let said = says(&format!(
            "| `{query}` | {}..{}, {} bytes | {}..{}, {} bytes |",
            view.0,
            view.1,
            view.1 - view.0,
            sent.0,
            sent.1,
            sent.1 - sent.0
        ));
        let row = out.lines().find(|l| l.ends_with(query)).unwrap();
        let cells: Vec<&str> = row.split_whitespace().take(2).collect();
        assert_eq!(cells, [format!("{}..{}", view.0, view.1), format!("{}..{}", sent.0, sent.1)], "{said}");
    }
    server.stop().await;
}

/// The places, amounts of money and dates the server finds in `text`
/// after `steps`, as the text sent has them.
async fn finds(at: &str, text: &str, steps: &[&str]) -> Vec<String> {
    let find = ["turbo-tokenize:uax29-untyped", "turbo-geo:names", "turbo-numeric:money", "turbo-numeric:temporal"];
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        steps: steps.iter().chain(&find).map(|s| (*s).to_owned()).collect(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let typed = normalize::analyzed(at, request).await.unwrap().typed.unwrap();
    let found = typed.layers.iter().filter(|layer| layer.id != "turbo:tokens").flat_map(|layer| &layer.annotations);
    found.map(|a| text[a.spans[0].start as usize..a.spans[0].end as usize].to_owned()).collect()
}

#[tokio::test]
async fn the_steps_that_find_places_dates_and_money_read_a_view_from_before_the_fold() {
    let (server, at) = served().await;
    let said = says(
        "They read the text as it was before `case-fold`, because capitals can matter: \
         `CHF 20` is an amount of money, and `chf 20` isn't.",
    );
    let text = "Fogg paid CHF 20 in Suez on 2 October 1872.";
    let want = ["CHF 20", "2 October 1872", "Suez"];
    for steps in [&[][..], &[INVISIBLE, NFKC, SPACES, FOLD], &[FOLD, INVISIBLE, NFKC, SPACES]] {
        assert_eq!(finds(&at, text, steps).await, want, "{said}: {steps:?}");
    }
    assert!(!finds(&at, "Fogg paid chf 20 in Suez.", &[]).await.contains(&"chf 20".to_owned()), "{said}");
    server.stop().await;
}

#[tokio::test]
async fn queries_with_different_whitespace_keep_their_own_rows() {
    let (server, at) = served().await;
    let settings = [
        ("server", at.as_str()),
        ("text", "a  b\na b"),
        ("query", "a b"),
        ("query", "a  b"),
        ("query", "a\\u{A}b"),
        ("step", NFC),
    ];
    let out = normalize::run(&Settings::of(&settings)).await.unwrap();
    let labels: Vec<_> = out.lines().skip_while(|l| !l.starts_with("last view")).skip(1).collect();
    assert_eq!(labels.len(), 3);
    assert!(labels[0].ends_with("  a b"));
    assert!(labels[1].ends_with("  a\\u{20}\\u{20}b"));
    assert!(labels[2].ends_with("  a\\u{A}b"));
    server.stop().await;
}

#[tokio::test]
async fn the_queries_show_joiners_and_format_characters() {
    let (server, at) = served().await;
    let mut settings = vec![("server", at.as_str()), ("text", "ab"), ("step", INVISIBLE)];
    let queries = ["ab", "a\\u{200D}b", "a\\u{200C}b", "a\\u{2060}b", "a\\u{202E}b"];
    settings.extend(queries.map(|q| ("query", q)));
    let out = normalize::run(&Settings::of(&settings)).await.unwrap();
    let rows: Vec<_> = out.lines().skip_while(|l| !l.starts_with("last view")).skip(1).collect();
    assert_eq!(rows.len(), queries.len());
    for (i, row) in rows.iter().enumerate() {
        assert!(row.ends_with(queries[i]), "{row}");
        assert_eq!(row.starts_with("not found"), matches!(i, 1 | 2));
    }
    server.stop().await;
}

#[tokio::test]
async fn both_matches_of_a_folded_letter_map_back_to_its_source_bytes() {
    let (server, at) = served().await;
    let settings = [
        ("server", at.as_str()),
        ("text", "🦉ß"),
        ("query", "s"),
        ("step", INVISIBLE),
        ("step", NFKC),
        ("step", SPACES),
        ("step", FOLD),
    ];
    let out = normalize::run(&Settings::of(&settings)).await.unwrap();
    let rows: Vec<_> = out.lines().rev().take(2).map(|row| row.split_whitespace().collect::<Vec<_>>()).collect();
    assert_eq!(rows, [["5..6", "4..6", "s"], ["4..5", "4..6", "s"]]);
    server.stop().await;
}

#[tokio::test]
async fn every_place_of_a_query_has_its_row_and_a_query_that_is_nowhere_says_so() {
    let (server, at) = served().await;
    let settings = [
        ("server", at.as_str()),
        ("text", "a\\u{AD} file file"),
        ("query", "file"),
        ("query", "zzz"),
        // Nothing is left of this one after the step, so it has no place.
        ("query", "\\u{AD}"),
        ("step", INVISIBLE),
    ];
    let out = normalize::run(&Settings::of(&settings)).await.unwrap();
    assert_eq!(
        out,
        "13 bytes sent, 1 view made with 1 edit\n\n\
         bytes  edits  found   view\n   \
         13         2 of 3  as sent\n   \
         11      1  1 of 3  invisible\n\n\
         last view  text sent  query\n     \
         2..6       4..8  file\n    \
         7..11      9..13  file\n\
         not found             zzz\n\
         not found             \\u{AD}\n"
    );
    server.stop().await;
}

#[tokio::test]
async fn normalize_refuses_what_it_cannot_run_before_it_calls() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    let (text, query, step) = (("text", "a"), ("query", "a"), ("step", NFC));
    let why = async |more: &[(&str, &str)]| {
        let mut pairs = vec![nowhere];
        pairs.extend_from_slice(more);
        normalize::run(&Settings::of(&pairs)).await.unwrap_err().to_string()
    };
    assert_eq!(why(&[query, step]).await, "the block has no text: give one or more --text 'line'");
    assert_eq!(why(&[text, step]).await, "the block has no query: give one or more --query 'words'");
    assert_eq!(why(&[text, query]).await, "the block has no step: give one or more --step turbo:normalize");
    for other in ["turbo-tokenize:uax29-untyped", "turbo:normalized-term-indexer"] {
        assert_eq!(
            why(&[text, query, step, ("step", other)]).await,
            format!(
                "--step `{other}` is not a normalization step: \
                 this block takes turbo:normalize and turbo:normalize:NAME"
            )
        );
    }
    assert_eq!(
        why(&[text, query, step, ("normalize-query", "maybe")]).await,
        "--normalize-query `maybe` is not yes or no: yes puts each query through the steps, no looks for it as typed"
    );
    assert_eq!(
        why(&[text, query, step, ("fold", "yes")]).await,
        "--fold is not a setting of this block: it takes --normalize-query, --query, --step, --text, --server"
    );
}
