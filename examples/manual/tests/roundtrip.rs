//! The `roundtrip` example, run against a real server in this process
//! on a graph the `graph` example saved: the lesson's printed block, the
//! three changes the lesson asks for that the server refuses and the one
//! it takes, each held to the bytes it changes, and the refusals the
//! program makes before it calls. The lesson's block and the change in
//! the last layer need the lesson's own model, potion-base-8M; the
//! changes in the head and the text are tried on the tiny test model too.
//! The graph's size is the machine's (its last layer names the processor
//! that computed the vectors): the lesson's count holds by its own rule.

use std::path::{Path, PathBuf};

use turbo_analysis::DocumentGraph;
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{CapabilitiesRequest, DocumentGraphRequest};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;
use turbo_scratch::Scratch;

// An example is a program: its `main` is not called here, its `run` is.
#[allow(dead_code)]
#[path = "../../../manual/examples/roundtrip.rs"]
mod roundtrip;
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

/// The number the lesson writes between `before` and `after`, with or
/// without commas, whatever its line breaks.
fn stated(before: &str, after: &str) -> usize {
    let flat = page().split_whitespace().collect::<Vec<_>>().join(" ");
    for (at, _) in flat.match_indices(before) {
        let rest = &flat[at + before.len()..];
        let digits = rest.split(|c: char| !c.is_ascii_digit() && c != ',').next().unwrap_or("").trim_end_matches(',');
        if !digits.is_empty() && rest[digits.len()..].starts_with(after) {
            return digits.replace(',', "").parse().unwrap();
        }
    }
    panic!("the lesson no longer says: {before}N{after}")
}

/// The lesson's rule: a graph is as many bytes longer or shorter than
/// the lesson's as this machine's processor name is longer or shorter
/// than the lesson's.
fn graph_size(lesson_total: usize, lesson_name: usize, name: usize) -> usize {
    lesson_total - lesson_name + name
}

/// A printout with this machine's count of the graph's bytes, `size`,
/// written as the lesson writes it, `lesson_total`.
fn as_the_lesson(out: &str, size: usize, lesson_total: usize) -> String {
    out.replace(&format!("{size} bytes"), &format!("{lesson_total} bytes"))
}

/// Holds `graph` to the lesson's rule, by the processor its last layer
/// names, which is the one the server says it runs the lesson's model
/// on, and gives the lesson's own count of the graph's bytes.
async fn lesson_total_for(at: &str, graph: &[u8]) -> usize {
    let read = DocumentGraph::from_bytes(graph).unwrap();
    let last = read.layers.last().unwrap();
    let device = &last.provenance.execution.as_ref().expect("the vectors name where they were computed").device;
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let caps = client.capabilities(CapabilitiesRequest::default()).await.unwrap().into_inner();
    let bundle = caps.bundles.iter().find(|b| b.name == LESSON_MODEL).expect("the lesson's model is served");
    assert_eq!(bundle.execution.as_ref().map(|e| &e.device_name), Some(device), "the processor the model runs on");
    let total = stated("On the machine this lesson was written on it is ", ".");
    let name = stated("It was ", " bytes long on the machine this lesson was written on");
    assert_eq!(graph.len(), graph_size(total, name, device.len()), "a processor name of {} bytes", device.len());
    total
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

/// The block the lesson prints after the link to the roundtrip program.
fn printed_block() -> String {
    let page = page();
    let after = &page[page.find("[roundtrip program](../examples/roundtrip.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    fence[..fence.find("```").expect("the end of the printed block")].to_owned()
}

/// A folder of this test's own for the files the programs write.
fn folder(name: &str) -> Scratch {
    let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-manual-roundtrip-{}-{name}", std::process::id())));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the graph program on `model` with the settings of `graph_block`, saving in
/// `dir`, and gives the path of the saved file.
async fn saved(at: &str, model: &str, dir: &Path, graph_block: &[(String, String)]) -> String {
    let mut pairs: Vec<(String, String)> = vec![("server".into(), at.into()), ("model".into(), model.into())];
    for (k, v) in graph_block {
        let v = if k == "save" { dir.join(v).display().to_string() } else { v.clone() };
        pairs.push((k.clone(), v));
    }
    let file = pairs.iter().find(|p| p.0 == "save").expect("a save setting").1.clone();
    let pairs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    graph::run(&Settings::of(&pairs)).await.unwrap();
    file
}

async fn printed(at: &str, file: &str, change: Option<&str>) -> Result<String, String> {
    let mut pairs = vec![("server", at), ("graph", file)];
    pairs.extend(change.map(|c| ("change", c)));
    roundtrip::run(&Settings::of(&pairs)).await.map_err(|why| why.to_string())
}

/// What the server sends back for `bytes`, by its own call.
async fn round_trip(at: &str, bytes: &[u8]) -> Result<Vec<u8>, String> {
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let request = DocumentGraphRequest { graph: bytes.to_vec().into(), ..Default::default() };
    match client.round_trip_document_graph(request).await {
        Ok(answer) => Ok(answer.into_inner().graph.to_vec()),
        Err(status) => Err(format!("{:?}: {}", status.code(), status.message())),
    }
}

/// The changes the lesson asks for that the server refuses: the byte,
/// what it is and becomes, and the server's words the lesson quotes.
async fn refusals_hold(at: &str, file: &str) {
    let bytes = std::fs::read(file).unwrap();
    let flipped = |at: usize| bytes[at] ^ 1;
    let said = says("Byte 0 is the `T` of `TGRF`, and it becomes a `U`.");
    assert_eq!((bytes[0], flipped(0)), (b'T', b'U'), "{said}");
    let said = says("That byte holds the version, and the 3 becomes a 2.");
    assert_eq!((bytes[4], flipped(4)), (3, 2), "{said}");
    let said = says("the `s` of `servant` becomes an `r`.");
    let servant = bytes.windows(7).position(|w| w == b"servant").expect("servant in the graph");
    assert_eq!((servant, bytes[100], flipped(100)), (100, b's', b'r'), "{said}");
    let n = bytes.len();
    for (change, words) in [
        ("0", "not a document graph (bad magic)"),
        ("4", "document graph format 2, this build reads 3"),
        ("100", "the source bytes are not the source text's UTF-8"),
    ] {
        says(&format!("`{words}`"));
        let out = printed(at, file, Some(change)).await.unwrap();
        let head = format!("Sent {n} bytes with one bit of byte {change} flipped. The server refused the graph: ");
        assert!(out.starts_with(&head), "{out}");
        assert!(
            out.contains(&format!("INVALID_ARGUMENT, {words}")),
            "{}\n{out}",
            says("The server answers `INVALID_ARGUMENT`")
        );
        assert!(out.ends_with(".\n") && out.lines().count() == 1, "{out}");
        // The server's own answer to the same bytes, by its own call: a refusal.
        let mut changed = bytes.clone();
        let at_byte: usize = change.parse().unwrap();
        changed[at_byte] ^= 1;
        let why = round_trip(at, &changed).await.unwrap_err();
        assert!(why.starts_with("InvalidArgument: ") && why.contains(words), "{why}");
    }
}

#[tokio::test]
async fn roundtrip_prints_the_lessons_block_and_its_changes() {
    let Some(bundle) = lesson_bundle() else { return };
    let (server, at) = serving(LESSON_MODEL, &bundle).await;
    let dir = folder("lesson");
    let file = saved(&at, LESSON_MODEL, &dir, &block("graph")).await;
    let settings = block("roundtrip");
    assert_eq!(settings, [("graph".to_owned(), "journey.graph".to_owned())], "the lesson's roundtrip block");
    let out = printed(&at, &file, None).await.unwrap();
    let bytes = std::fs::read(&file).unwrap();
    // The lesson prints its own machine's count of the graph's bytes: this one's, put in its place by the rule.
    let total = lesson_total_for(&at, &bytes).await;
    let shown = as_the_lesson(&out, bytes.len(), total);
    assert_eq!(shown, printed_block(), "the lesson's block under `roundtrip program` is the program's output");
    assert_eq!(round_trip(&at, &bytes).await.unwrap(), bytes, "{}", says("Every byte is the same."));
    refusals_hold(&at, &file).await;

    // Byte 9000 is in the body of the last layer, among the numbers of a vector, and the server takes it.
    let said = says("That byte is in the body of the last layer, among the numbers of the vectors.");
    let read = DocumentGraph::from_bytes(&bytes).unwrap();
    let last = read.layers.last().unwrap().body.as_ref().unwrap();
    let start = bytes.windows(last.len()).position(|w| w == last.as_slice()).unwrap();
    assert!((start..start + last.len()).contains(&9000), "{said}: the body is bytes {start} to {}", start + last.len());
    // The first block's answer again, for the vectors' numbers.
    let graph_block = block("graph");
    let pairs: Vec<(&str, &str)> = graph_block.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut request = graph::request_of(&Settings::of(&pairs)).unwrap();
    request.model = LESSON_MODEL.into();
    let answer = graph::analyzed(&at, request).await.unwrap();
    assert_eq!(answer.graph.to_vec(), bytes, "the same request, the same graph");
    let typed = answer.typed.unwrap();
    let vectors = &typed.layers.iter().find(|l| l.id == "turbo:embeddings<turbo:chunks>").unwrap().annotations;
    let among = vectors.iter().any(|v| {
        let Some(Value::Vector(x)) = &v.value else { return false };
        let numbers: Vec<u8> = x.values.iter().flat_map(|n| n.to_le_bytes()).collect();
        let at = bytes.windows(numbers.len()).position(|w| w == numbers.as_slice()).expect("a vector's numbers");
        (at..at + numbers.len()).contains(&9000)
    });
    assert!(among, "{said}: byte 9000 is one of the four bytes of a vector's number");
    let n = bytes.len();
    // What the server read, as the line without a change says it.
    let read = out.strip_prefix(&format!("Sent {n} bytes. ")).and_then(|r| r.split_once(" and sent back")).unwrap().0;
    let out = printed(&at, &file, Some("9000")).await.unwrap();
    assert_eq!(
        out,
        format!(
            "Sent {n} bytes with one bit of byte 9000 flipped. {read} and sent back {n} bytes: every byte is the \
             same as the byte that was sent.\n"
        ),
        "{}",
        says("the bytes that come back are the bytes you sent, with your change in them.")
    );
    let mut changed = bytes.clone();
    changed[9000] ^= 1;
    assert_eq!(round_trip(&at, &changed).await.unwrap(), changed);
    // The file cannot tell, but the receipt's `result_id` is the graph's SHA-256, and the changed bytes have another.
    let said = says(
        "The file has no checksum of its own, so to catch a change like this one, store the `result_id` beside the \
         graph, and compare the hash when you load it.",
    );
    let receipt = typed.receipt.as_ref().and_then(|r| r.result.as_ref()).expect("the receipt's result");
    assert_eq!(turbo_sha256::sha256(&bytes).to_hex(), receipt.result_id, "{said}");
    assert_ne!(turbo_sha256::sha256(&changed).to_hex(), receipt.result_id, "{said}");
    server.stop().await;
}

/// The changes in the head and the text, on the tiny test model: where
/// they fall does not depend on the model.
#[tokio::test]
async fn roundtrip_draws_a_refusal_as_its_answer() {
    let (server, at) = serving("tiny-bert", &root().join("testdata/tiny-bert-bundle")).await;
    let dir = folder("tiny");
    let mut graph_block = block("graph");
    graph_block.retain(|(k, _)| k != "max-tokens");
    let file = saved(&at, "tiny-bert", &dir, &graph_block).await;
    refusals_hold(&at, &file).await;
    let n = std::fs::read(&file).unwrap().len();
    let out = printed(&at, &file, None).await.unwrap();
    assert!(out.starts_with(&format!("Sent {n} bytes. The server read ")), "{out}");
    assert!(out.ends_with(&format!(" and sent back {n} bytes: every byte is the same.\n")), "{out}");
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn roundtrip_refuses_what_its_block_refuses_before_it_calls() {
    let dir = folder("refusals");
    let file = dir.join("five.graph");
    std::fs::write(&file, b"TGRF\x03").unwrap();
    let file = file.display().to_string();
    let nowhere = "http://127.0.0.1:9";
    for bad in ["x", "-1", "5", "1.5", "+3", "99999999999999999999999"] {
        assert_eq!(
            printed(nowhere, &file, Some(bad)).await.unwrap_err(),
            "Change byte must be a whole number from 0 to 4.",
            "change {bad}"
        );
    }
    let missing = dir.join("journey.graph").display().to_string();
    assert_eq!(
        printed(nowhere, &missing, None).await.unwrap_err(),
        format!("There is no file {missing}: the graph program writes it when it runs with --save {missing}.")
    );
    let refused = async |pairs: &[(&str, &str)]| roundtrip::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(
        refused(&[("server", nowhere), ("graph", &file), ("flip", "3")]).await,
        "--flip is not a setting of this block: it takes --change, --graph, --server"
    );
    assert_eq!(refused(&[("server", nowhere)]).await, "the block has no graph: give --graph FILE");
}

#[test]
fn the_reason_is_the_servers_words_after_its_last_colon_and_a_difference_is_found() {
    let said = "TURBO_E_INVALID_ARGUMENT: document graph: malformed document graph: not a document graph (bad magic)";
    assert_eq!(roundtrip::why(said), "not a document graph (bad magic)");
    assert_eq!(roundtrip::why("no colon"), "no colon");
    assert_eq!(roundtrip::differs(b"abc", b"abc"), None);
    assert_eq!(roundtrip::differs(b"abc", b"abd"), Some(2));
    assert_eq!(roundtrip::differs(b"abc", b"ab"), Some(2));
    assert_eq!(roundtrip::differs(b"ab", b"abc"), Some(2));
    assert_eq!(roundtrip::change_of(None, 5), Ok(None));
    assert_eq!(roundtrip::change_of(Some("4"), 5), Ok(Some(4)));
    assert_eq!(roundtrip::change_of(Some(" 0 "), 5), Ok(Some(0)));
}

/// No test can change the processor: the rule is held on invented lengths.
#[test]
fn the_lessons_count_stands_in_for_this_machines_by_the_rule() {
    assert_eq!(graph_size(11617, 37, 30), 11610);
    assert_eq!(graph_size(11617, 37, 37), 11617);
    assert_eq!(graph_size(11617, 37, 52), 11632);
    let out =
        "Sent 11632 bytes. The server read 9 layers and 1 view and sent back 11632 bytes: every byte is the same.\n";
    assert_eq!(
        as_the_lesson(out, 11632, 11617),
        "Sent 11617 bytes. The server read 9 layers and 1 view and sent back 11617 bytes: every byte is the same.\n"
    );
}
