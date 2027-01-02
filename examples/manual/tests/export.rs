//! The `export` example, run against a real server in this process on a
//! graph the `graph` example saved: the lesson's printed block, the
//! formats this graph has the layers for against the lesson's table, the
//! `tsv` file against what the lesson says of it, two formats that leave the vectors
//! out, and the refusals. The lesson's block needs the lesson's own
//! model, potion-base-8M; the tiny test model checks the mechanics.

use std::path::{Path, PathBuf};

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::{DocumentGraphRequest, ListOutputFormatsRequest};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/export.rs"]
mod export;
// The program that writes the graph this one reads.
#[allow(dead_code)]
#[path = "../../../manual/examples/graph.rs"]
mod graph;

const LESSON_MODEL: &str = "potion-base-8M";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The lesson's model: under the folder of real bundles the browser runs
/// name (`TURBO_E2E_LESSON_BUNDLES`), else under `.lessons/bundles` of
/// this checkout, where the workflow makes it. None when neither holds
/// it: a test of the lesson's numbers then says so and does nothing.
fn lesson_bundle() -> Option<PathBuf> {
    let folder =
        std::env::var_os("TURBO_E2E_LESSON_BUNDLES").map_or_else(|| root().join(".lessons/bundles"), PathBuf::from);
    let bundle = folder.join(LESSON_MODEL);
    if bundle.join("manifest.json").is_file() {
        return Some(turbo_pins::require(bundle));
    }
    eprintln!("skipped: no {LESSON_MODEL} bundle in {}; set TURBO_E2E_LESSON_BUNDLES", folder.display());
    None
}

/// A server with one model loaded under `name`, and its address.
async fn serving(name: &str, bundle: &Path) -> (Server, String) {
    let model = ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display()));
    let listen = "127.0.0.1:0".parse().unwrap();
    let server =
        Server::start(listen, vec![model.unwrap()], DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn page() -> String {
    std::fs::read_to_string(root().join("manual/graph/document-graph.md")).unwrap()
}

/// The lesson says `sentence`, whatever its line breaks.
fn says(sentence: &str) -> String {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(flat.contains(sentence), "the lesson no longer says: {sentence}");
    format!("the lesson says: {sentence}")
}

/// The settings of a `turbo run NAME` block of the lesson, captions and
/// pictures left out.
fn block(name: &str) -> Vec<(String, String)> {
    let page = page();
    let start = format!("```turbo run {name}\n");
    let block = &page[page.find(&start).unwrap_or_else(|| panic!("a {name} block")) + start.len()..];
    let block = &block[..block.find("```").expect("the end of the block")];
    let settings = block.lines().filter_map(|l| l.split_once(": "));
    settings.filter(|(k, _)| !["caption", "image"].contains(k)).map(|(k, v)| (k.to_owned(), v.to_owned())).collect()
}

/// The block the lesson prints after the link to the export program.
fn printed_block() -> String {
    let page = page();
    let after = &page[page.find("[export program](../examples/export.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    fence[..fence.find("```").expect("the end of the printed block")].to_owned()
}

/// A table of the lesson, by its heading row: each row's cells, with the
/// backticks and the outer bars taken off.
fn table(heading: &str) -> Vec<Vec<String>> {
    let page = page();
    let rows = page.lines().skip_while(|l| *l != heading).skip(2).take_while(|l| l.starts_with('|'));
    rows.map(|l| l.trim_matches('|').split('|').map(|c| c.trim().replace('`', "")).collect()).collect()
}

/// A folder of this test's own for the files the programs write.
fn folder(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-manual-export-{}-{name}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the graph program on `model` with the lesson's `graph` block, saving in
/// `dir`, with `max-tokens` left out when `budget` is false, and gives
/// the path of the saved file.
async fn saved(at: &str, model: &str, dir: &Path, budget: bool) -> String {
    let mut pairs: Vec<(String, String)> = vec![("server".into(), at.into()), ("model".into(), model.into())];
    for (k, v) in block("graph") {
        if k == "max-tokens" && !budget {
            continue;
        }
        let v = if k == "save" { dir.join(&v).display().to_string() } else { v };
        pairs.push((k, v));
    }
    let file = pairs.iter().find(|p| p.0 == "save").expect("a save setting").1.clone();
    let pairs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    graph::run(&Settings::of(&pairs)).await.unwrap();
    file
}

async fn printed(at: &str, file: &str, format: Option<&str>) -> Result<String, String> {
    let mut pairs = vec![("server", at), ("graph", file)];
    pairs.extend(format.map(|f| ("format", f)));
    export::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

/// The file the printout holds: what comes after its first empty line.
fn file_of(out: &str) -> &str {
    out.split_once("\n\n").unwrap().1
}

#[tokio::test]
async fn export_prints_the_lessons_block() {
    let Some(bundle) = lesson_bundle() else { return };
    let (server, at) = serving(LESSON_MODEL, &bundle).await;
    let dir = folder("lesson");
    let file = saved(&at, LESSON_MODEL, &dir, true).await;
    let settings = block("export");
    let format = settings.iter().find(|s| s.0 == "format").map(|s| s.1.as_str());
    let out = printed(&at, &file, format).await.unwrap();
    let shown = printed_block();
    assert!(
        out.starts_with(&shown),
        "the lesson's block under `export program` is the beginning of the program's output:\n{out}"
    );
    what_the_lesson_says_of_its_files(&at, &file, LESSON_MODEL).await;
    let text = "東京🚃. I saw London. Café in New York.";
    graph::run(&Settings::of(&[("server", &at), ("model", LESSON_MODEL), ("text", text), ("save", &file)]))
        .await
        .unwrap();
    let ann = printed(&at, &file, Some("brat")).await.unwrap();
    assert!(ann.contains("location 11 17\tLondon"), "{ann}");
    assert!(ann.contains("location 27 35\tNew York"), "{ann}");
    server.stop().await;
}

#[tokio::test]
async fn export_writes_the_formats_that_the_graph_has_the_layers_for() {
    let (server, at) = serving("tiny-bert", &root().join("testdata/tiny-bert-bundle")).await;
    let dir = folder("formats");
    let file = saved(&at, "tiny-bert", &dir, false).await;

    // The formats the server lists whose layers are all in the graph, with
    // the extensions of the lesson's table.
    let mut client = AnalysisServiceClient::connect(at.clone()).await.unwrap();
    let listed = client.list_output_formats(ListOutputFormatsRequest {}).await.unwrap().into_inner().formats;
    let request = DocumentGraphRequest { graph: std::fs::read(&file).unwrap().into(), ..Default::default() };
    let layers = client.round_trip_document_graph(request).await.unwrap().into_inner().layers;
    let (fits, lacks): (Vec<_>, Vec<_>) =
        listed.iter().partition(|f| f.required_layers.iter().all(|need| layers.iter().any(|l| l.layer == *need)));
    let mut served: Vec<(String, String)> =
        fits.iter().map(|f| (f.format_id.clone(), format!(".{}", f.file_extension))).collect();
    served.sort();
    let stated: Vec<(String, String)> =
        table("| Format | File | What it is |").into_iter().map(|r| (r[0].clone(), r[1].clone())).collect();
    assert_eq!(served, stated, "the lesson's table of formats");
    // The block leaves out the others because the server refuses them.
    for f in lacks {
        let why = printed(&at, &file, Some(&f.format_id)).await.unwrap_err();
        assert!(why.starts_with(&format!("the server did not write {}: ", f.format_id)), "{why}");
    }

    // The `tsv` file, also with the format left out: a line of names and a line a word.
    let tsv = printed(&at, &file, Some("tsv")).await.unwrap();
    assert_eq!(printed(&at, &file, None).await.unwrap(), tsv, "tsv when the block names no format");
    let descriptor = listed.iter().find(|f| f.format_id == "tsv").unwrap();
    let content = file_of(&tsv);
    let lines: Vec<&str> = content.lines().collect();
    let head = format!("tsv, {}, {} bytes, {} lines.\n", descriptor.media_type, content.len(), lines.len());
    assert!(tsv.starts_with(&head), "{tsv}");

    // A format the server does not have is refused in its own words.
    let why = printed(&at, &file, Some("docx")).await.unwrap_err();
    assert!(why.starts_with("the server did not write docx: ") && why.contains("unknown format_id 'docx'"), "{why}");
    server.stop().await;
}

/// What the lesson says of the `tsv` file, and of the two formats it
/// asks the reader to try, held to the files the server writes.
async fn what_the_lesson_says_of_its_files(at: &str, file: &str, model: &str) {
    let tsv = printed(at, file, Some("tsv")).await.unwrap();
    let lines: Vec<&str> = file_of(&tsv).lines().collect();
    let tokens = tokens_in(at, model).await;
    let said = says(&format!("a line of column names and then {tokens} lines, one for each word"));
    assert_eq!(lines.len(), tokens + 1, "{said}");
    let names: Vec<&str> = lines[0].split('\t').collect();
    let column = |name: &str| names.iter().position(|n| *n == name).unwrap_or_else(|| panic!("no column {name}"));
    let cells: Vec<Vec<&str>> = lines[1..].iter().map(|l| l.split('\t').collect()).collect();
    let said = says("Scroll to token 10. It is `London`, and its column `entity` reads `B-location`");
    let ten = cells.iter().find(|c| c[column("token")] == "10").unwrap();
    assert_eq!((ten[column("text")], ten[column("entity")]), ("London", "B-location"), "{said}");
    let said = says("`Hong Kong`, tokens 53 and 54, reads `B-location` and then `I-location`.");
    let tagged = |token: &str| {
        cells.iter().find(|c| c[column("token")] == token).map(|c| (c[column("text")], c[column("entity")]))
    };
    assert_eq!([tagged("53"), tagged("54")], [Some(("Hong", "B-location")), Some(("Kong", "I-location"))], "{said}");
    let said = says("Three columns are empty: `pos`, `lemma` and `stem`.");
    for c in &cells {
        assert_eq!(c.len(), names.len(), "{c:?}");
        assert_eq!([c[column("pos")], c[column("lemma")], c[column("stem")]], ["", "", ""], "{said}");
    }

    // The standoff file and the report come back, and hold no vector.
    let said = says("neither has the vectors");
    let brat = printed(at, file, Some("brat")).await.unwrap();
    assert!(brat.starts_with("brat, text/x-brat-ann; charset=utf-8, "), "{brat}");
    for line in file_of(&brat).lines() {
        assert!(line.starts_with('T') || line.starts_with('A'), "{said}: a brat line {line:?}");
    }
    let markdown = printed(at, file, Some("markdown")).await.unwrap();
    assert!(markdown.starts_with("markdown, text/markdown; charset=utf-8, "), "{markdown}");
    let report = file_of(&markdown).to_lowercase();
    assert!(report.contains("## chunks"), "{markdown}");
    assert!(!report.contains("vector") && !report.contains("embedding"), "{said}:\n{markdown}");
}

/// The words of the lesson's text: the annotations of its `turbo:tokens` layer.
async fn tokens_in(at: &str, model: &str) -> usize {
    let mut pairs: Vec<(String, String)> = block("graph");
    pairs.retain(|(k, _)| k == "text");
    let pairs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut request = graph::request_of(&Settings::of(&pairs)).unwrap();
    request.model = model.into();
    let answer = graph::analyzed(at, request).await.unwrap();
    answer.layers.iter().find(|l| l.layer == "turbo:tokens").unwrap().items as usize
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn export_refuses_what_its_block_refuses_before_it_calls() {
    let dir = folder("refusals");
    let nowhere = "http://127.0.0.1:9";
    let missing = dir.join("journey.graph").display().to_string();
    assert_eq!(
        printed(nowhere, &missing, None).await.unwrap_err(),
        format!("There is no file {missing}: the graph program writes it when it runs with --save {missing}.")
    );
    let refused = async |pairs: &[(&str, &str)]| export::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(
        refused(&[("server", nowhere), ("graph", &missing), ("formats", "tsv")]).await,
        "--formats is not a setting of this block: it takes --format, --graph, --server"
    );
    assert_eq!(refused(&[("server", nowhere)]).await, "the block has no graph: give --graph FILE");
}

#[test]
fn a_file_is_counted_in_lines_as_a_reader_counts_them() {
    assert_eq!(export::lines(b""), "0 lines");
    assert_eq!(export::lines(b"one"), "1 line");
    assert_eq!(export::lines(b"one\n"), "1 line");
    assert_eq!(export::lines(b"one\ntwo"), "2 lines");
    assert_eq!(export::lines(b"one\r\ntwo\r\n"), "2 lines");
}
