//! The `graph` example, run against a real server in this process: the
//! lesson's printed block, every number the lesson "The document graph"
//! states about the first block's answer, held to the server's own
//! answer, the saved bytes read back by the server and by the library,
//! and the refusals. The lesson's numbers are the model's, so those tests
//! serve the lesson's own model, potion-base-8M; the tiny test model
//! checks the mechanics. The graph's size is the machine's: its last
//! layer names the processor that computed the vectors, so the size the
//! lesson states holds where that name is as long as the lesson says,
//! and anywhere else by the rule the lesson gives (`graph_size`).

use std::path::{Path, PathBuf};

use turbo_analysis::{DocumentGraph, FORMAT_VERSION};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    CapabilitiesRequest, DocumentGraphResponse, InspectDocumentGraphRequest, OffsetMode, TypedAnnotation,
    TypedDocumentResult,
};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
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
        return Some(bundle);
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

/// The graph's size and the processor's name, in bytes, on the machine
/// the lesson was written on, as the lesson states them.
fn lesson_sizes() -> (usize, usize) {
    let total = stated("On the machine this lesson was written on it is ", ".");
    (total, stated("It was ", " bytes long on the machine this lesson was written on"))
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

/// The processor the graph's last layer names, held to the one the
/// server says it runs the lesson's model on.
async fn processor(at: &str, graph: &[u8]) -> String {
    let read = DocumentGraph::from_bytes(graph).unwrap();
    let last = read.layers.last().unwrap();
    assert_eq!(last.layer, "turbo:embeddings<turbo:chunks>");
    let device = last.provenance.execution.as_ref().expect("the vectors name where they were computed").device.clone();
    let mut client = AnalysisServiceClient::connect(at.to_owned()).await.unwrap();
    let caps = client.capabilities(CapabilitiesRequest::default()).await.unwrap().into_inner();
    let bundle = caps.bundles.iter().find(|b| b.name == LESSON_MODEL).expect("the lesson's model is served");
    let runs_on = bundle.execution.as_ref().map(|e| e.device_name.as_str());
    assert_eq!(runs_on, Some(device.as_str()), "the graph names the processor the server runs the model on");
    device
}

/// Holds `graph` to the lesson's rule on this machine, and gives the
/// lesson's own count of the graph's bytes.
async fn lesson_total_for(at: &str, graph: &[u8]) -> usize {
    let (total, name) = lesson_sizes();
    let here = processor(at, graph).await.len();
    let said = says("The line over the first picture says how many bytes your graph has.");
    assert_eq!(graph.len(), graph_size(total, name, here), "{said} Its processor's name is {here} bytes long.");
    total
}

/// The settings of the lesson's `turbo run graph` block, as the program
/// takes them, and the block the lesson prints after the link to the
/// program.
fn lesson() -> (Vec<(String, String)>, String) {
    let page = page();
    let block = &page[page.find("```turbo run graph\n").expect("a graph block") + 19..];
    let block = &block[..block.find("```").expect("the end of the block")];
    let settings = block
        .lines()
        .filter_map(|l| l.split_once(": "))
        .filter(|(k, _)| !["caption", "image"].contains(k))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    let after = &page[page.find("[graph program](../examples/graph.rs)").expect("the link to the program")..];
    let fence = &after[after.find("```text\n").expect("the printed block") + 8..];
    (settings, fence[..fence.find("```").expect("the end of the printed block")].to_owned())
}

/// A folder of this test's own for the files a program writes.
fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("turbo-manual-graph-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The program's printout for the lesson's block, with `save` in `dir`.
async fn printed(at: &str, dir: &Path, settings: &[(String, String)]) -> String {
    let mut pairs: Vec<(String, String)> = vec![("server".into(), at.into())];
    for (k, v) in settings {
        let v = if k == "save" { dir.join(v).display().to_string() } else { v.clone() };
        pairs.push((k.clone(), v));
    }
    let pairs: Vec<(&str, &str)> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    graph::run(&Settings::of(&pairs)).await.unwrap()
}

/// The first block's answer, by the program's own request.
async fn answer_of(at: &str, settings: &[(String, String)]) -> DocumentGraphResponse {
    let pairs: Vec<(&str, &str)> = settings.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut request = graph::request_of(&Settings::of(&pairs)).unwrap();
    request.model = LESSON_MODEL.into();
    graph::analyzed(at, request).await.unwrap()
}

fn layer<'a>(typed: &'a TypedDocumentResult, id: &str) -> &'a [TypedAnnotation] {
    &typed.layers.iter().find(|l| l.id == id && l.instance.is_empty()).unwrap_or_else(|| panic!("{id}")).annotations
}

fn span(a: &TypedAnnotation) -> (u32, u32) {
    (a.spans[0].start, a.spans[a.spans.len() - 1].end)
}

/// `the sentences, the subwords and the boundaries`, as the lesson names
/// the layers in its prose.
fn named(layers: &[String]) -> String {
    listed(&layers.iter().map(|l| format!("the {}", l.strip_prefix("turbo:").unwrap())).collect::<Vec<_>>())
}

/// `a, b and c`, as the lesson's prose lists things.
fn listed(words: &[String]) -> String {
    match words.split_last() {
        Some((last, [])) => last.clone(),
        Some((last, rest)) => format!("{} and {last}", rest.join(", ")),
        None => String::new(),
    }
}

/// The size of each layer's record, in the graph's order: what the
/// graph's bytes grow by when the layer is added after the ones before it.
fn record_sizes(read: &DocumentGraph) -> Vec<usize> {
    let upto = |k: usize| DocumentGraph { layers: read.layers[..k].to_vec(), ..read.clone() }.to_bytes().unwrap().len();
    (0..read.layers.len()).map(|k| upto(k + 1) - upto(k)).collect()
}

#[tokio::test]
async fn graph_prints_the_lessons_block_and_saves_the_graph() {
    let Some(bundle) = lesson_bundle() else { return };
    let (server, at) = serving(LESSON_MODEL, &bundle).await;
    let (settings, block) = lesson();
    let dir = folder("block");
    let out = printed(&at, &dir, &settings).await;
    let saved = std::fs::read(dir.join("journey.graph")).unwrap();
    // The lesson prints its own machine's count of the graph's bytes: this one's, put in its place by the rule.
    let total = lesson_total_for(&at, &saved).await;
    let shown = as_the_lesson(&out.replace(&format!("{}/", dir.display()), ""), saved.len(), total);
    assert_eq!(shown, block, "the lesson's block under `graph program` is the program's output");
    assert!(out.lines().all(|l| !l.ends_with(' ')), "no line ends with a space:\n{out}");
    assert!(out.ends_with(&format!("\nSaved {} bytes as {}.\n", saved.len(), dir.join("journey.graph").display())));
    // The bytes saved are the graph of the answer, and a second run gives the same bytes.
    let answer = answer_of(&at, &settings).await;
    assert_eq!(saved, answer.graph.to_vec(), "the file holds the answer's graph");
    let again = answer_of(&at, &settings).await;
    let said = says("Run the first block again and you get the same bytes again.");
    assert_eq!(again.graph, answer.graph, "{said}");
    says(
        "The count of the graph's bytes, here and in the next output, is the one from the machine this lesson was written on",
    );
    std::fs::remove_dir_all(&dir).unwrap();
    server.stop().await;
}

#[tokio::test]
async fn every_number_the_lesson_states_about_the_first_answer_is_the_servers() {
    let Some(bundle) = lesson_bundle() else { return };
    let (server, at) = serving(LESSON_MODEL, &bundle).await;
    let (settings, _) = lesson();
    let answer = answer_of(&at, &settings).await;
    let typed = answer.typed.as_ref().unwrap();

    // The table "Nine layers over one text": layer, step and annotations, in the graph's order.
    let page = page();
    let rows: Vec<Vec<String>> = page
        .lines()
        .skip_while(|l| !l.starts_with("| Layer | Written by the step | Annotations |"))
        .skip(2)
        .take_while(|l| l.starts_with('|'))
        .map(|l| l.trim_matches('|').split('|').map(|c| c.trim().replace('`', "")).collect())
        .collect();
    let got: Vec<Vec<String>> =
        answer.layers.iter().map(|l| vec![l.layer.clone(), l.annotator.clone(), l.items.to_string()]).collect();
    let stated: Vec<Vec<String>> = rows.iter().map(|r| r[..3].to_vec()).collect();
    assert_eq!(stated, got, "the lesson's table \"Nine layers over one text\"");
    let total: u32 = answer.layers.iter().map(|l| l.items).sum();
    says(&format!("That is {total} annotations in nine layers."));
    assert_eq!(answer.layers.len(), 9);
    let said = says(&format!("The text is {} bytes long", typed.raw_text.len()));
    assert_eq!(
        typed.raw_text,
        settings.iter().filter(|s| s.0 == "text").map(|s| s.1.as_str()).collect::<Vec<_>>().join("\n\n"),
        "{said}"
    );

    // The chunks: the whole text and three passages, by their model tokens.
    let chunks: Vec<_> = layer(typed, "turbo:chunks")
        .iter()
        .map(|a| match &a.value {
            Some(Value::Chunk(c)) => (c.clone(), span(a)),
            other => panic!("a chunk row holds {other:?}"),
        })
        .collect();
    assert_eq!(chunks.len(), 4, "{}", says("The table at the foot of the block then lists the four chunks"));
    let tokens: Vec<u32> = chunks.iter().map(|c| c.0.model_tokens).collect();
    let said = says(&format!(
        "the whole text has {}. So it was cut into three, with {}, {} and {} tokens",
        tokens[0], tokens[1], tokens[2], tokens[3]
    ));
    assert!(chunks[0].0.over_budget && tokens[1..].iter().all(|&t| t <= 48), "{said}");
    let said = says("Chunk 0 is the whole text, kept as the parent of the three");
    assert_eq!(
        (chunks[0].0.level, chunks[0].0.parent_index, chunks[0].1),
        (1, None, (0, typed.raw_text.len() as u32)),
        "{said}"
    );
    for c in &chunks[1..] {
        assert_eq!((c.0.level, c.0.parent_index), (0, Some(0)), "{said}");
    }

    // Hong Kong, from the entity to the vector.
    let entities = layer(typed, "turbo:entities");
    let (e, place) = (entities.iter().enumerate())
        .find(|(_, a)| matches!(&a.value, Some(Value::Entity(x)) if x.canonical == "Hong Kong"))
        .expect("an entity Hong Kong");
    let Some(Value::Entity(hk)) = &place.value else { unreachable!() };
    let (start, end) = span(place);
    assert_eq!(&typed.raw_text[start as usize..end as usize], "Hong Kong");
    says(&format!("It is entity {e}, at bytes {start} to {end}."));
    says(&format!("The entity has a `token_start` of {} and a `token_end` of {}.", hk.token_start, hk.token_end));
    says(&format!("so that is tokens {} and {}.", hk.token_start, hk.token_end - 1));
    let words = &layer(typed, "turbo:tokens")[hk.token_start as usize..hk.token_end as usize];
    let surfaces: Vec<&str> = (words.iter())
        .map(|a| match &a.value {
            Some(Value::Token(t)) => t.surface.as_str(),
            other => panic!("a token row holds {other:?}"),
        })
        .collect();
    assert_eq!(surfaces, ["Hong", "Kong"]);
    says(&format!("It is made of tokens {} and {}, the words `Hong` and `Kong`.", hk.token_start, hk.token_end - 1));
    let sentence: Vec<u32> = (words.iter())
        .map(|a| match &a.value {
            Some(Value::Token(t)) => t.sentence_index.unwrap_or(0),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(sentence[0], sentence[1]);
    let s = sentence[0];
    says(&format!("Those tokens are in sentence {s}."));
    let (c, chunk) = (chunks.iter().enumerate())
        .find(|(_, c)| c.0.level == 0 && c.0.sentence_start <= s && s < c.0.sentence_end)
        .expect("a chunk that holds the sentence");
    says(&format!("Sentence {s} is in chunk {c}, the passage under the heading `Across the Pacific`."));
    let heading = typed.raw_text.find("## Across the Pacific").unwrap() as u32;
    assert_eq!(chunk.1.0, heading, "chunk {c} starts at the heading");
    // The range ends where the next begins: the sentences are the start and every one before the end.
    let held: Vec<String> = (chunk.0.sentence_start..chunk.0.sentence_end).map(|k| k.to_string()).collect();
    assert!(held.contains(&s.to_string()), "chunk {c} holds sentence {s}");
    says(&format!(
        "Each chunk has the range of its sentences: chunk {c} has a `sentence_start` of {} and a `sentence_end` of {}, \
         which is sentences {}.",
        chunk.0.sentence_start,
        chunk.0.sentence_end,
        listed(&held)
    ));
    let vectors = layer(typed, "turbo:embeddings<turbo:chunks>");
    assert_eq!(vectors.len(), chunks.len(), "one vector for each chunk");
    let numbered = says("A vector has the number of its chunk as its `target_index`.");
    for (i, v) in vectors.iter().enumerate() {
        let Some(Value::Vector(x)) = &v.value else { panic!("a vector row holds {:?}", v.value) };
        assert_eq!((x.target_index as usize, span(v)), (i, chunks[i].1), "{numbered} Vector {i} is chunk {i}'s.");
        let said = says("four vectors of 256 numbers");
        assert_eq!((x.dim, x.values.len()), (256, 256), "{said}");
    }
    says(&format!("Chunk {c} has vector {c}."));

    // What each layer was made from: the chunks and the vectors, as the prose names them.
    let reads = |id: &str| graph::made_from(typed, id, "");
    let mut chunks_from = reads("turbo:chunks");
    says(&format!("The chunks were made from {}.", named(&chunks_from)));
    let mut vectors_from = reads("turbo:embeddings<turbo:chunks>");
    // The prose names the vectors' two in the other order: the same two.
    vectors_from.reverse();
    says(&format!("The vectors were made from {}.", named(&vectors_from)));
    chunks_from.sort();
    assert_eq!(chunks_from.len(), 4);

    // The receipt names the result by the SHA-256 of the graph's bytes.
    let said = says("that is the SHA-256 of the graph's bytes written in hexadecimal");
    let receipt = typed.receipt.as_ref().and_then(|r| r.result.as_ref()).expect("the receipt's result");
    assert_eq!(receipt.result_id, turbo_sha256::sha256(&answer.graph).to_hex(), "{said}");
    server.stop().await;
}

#[tokio::test]
async fn the_saved_bytes_read_back_as_the_same_graph() {
    let Some(bundle) = lesson_bundle() else { return };
    let (server, at) = serving(LESSON_MODEL, &bundle).await;
    let (settings, _) = lesson();
    let dir = folder("inspect");
    printed(&at, &dir, &settings).await;
    let saved = std::fs::read(dir.join("journey.graph")).unwrap();
    let answer = answer_of(&at, &settings).await;

    // The server reads the bytes into the same nine layers.
    let said = says("answers with the same nine layers that the first block got");
    let mut client = AnalysisServiceClient::connect(at.clone()).await.unwrap();
    let request = InspectDocumentGraphRequest {
        doc_id: "lesson".into(),
        graph: saved.clone(),
        view: 0,
        offsets: OffsetMode::Utf8 as i32,
        ..Default::default()
    };
    let inspected = client.inspect_document_graph(request).await.unwrap().into_inner();
    let counts: Vec<(String, usize)> = inspected.layers.iter().map(|l| (l.id.clone(), l.annotations.len())).collect();
    let first: Vec<(String, usize)> = answer.layers.iter().map(|l| (l.layer.clone(), l.items as usize)).collect();
    assert_eq!(counts, first, "{said}");

    // The library reads the same bytes into the parts the lesson draws.
    let read = DocumentGraph::from_bytes(&saved).unwrap();
    assert_eq!(&saved[..4], b"TGRF", "{}", says("The first four bytes are the letters `TGRF`."));
    let said = says(&format!("The next two bytes are the `version` of the format, {}.", read.version));
    assert_eq!((read.version, u16::from_le_bytes([saved[4], saved[5]])), (FORMAT_VERSION, 3), "{said}");
    assert_eq!(read.source.text, answer.typed.as_ref().unwrap().raw_text);
    says(&format!("The **source** is the text as it was sent, {} bytes.", read.source.bytes.len()));
    assert_eq!(read.views.len(), 1, "{}", says("This document has one view, the text as sent."));
    assert_eq!(read.layers.len(), 9, "nine layer records");
    // The library writes the same bytes back, so a layer's record is what its bytes add to the graph.
    assert_eq!(read.to_bytes().unwrap(), saved, "the library writes the graph it read");
    let records = record_sizes(&read);
    let layers_part = saved.len() - (DocumentGraph { layers: vec![], ..read.clone() }.to_bytes().unwrap().len() - 4);
    assert_eq!(layers_part, 4 + records.iter().sum::<usize>(), "the layers' part is their count and their records");
    let said = says("The **layers** are all the other bytes, nine tenths of the file.");
    assert_eq!((10 * layers_part + saved.len() / 2) / saved.len(), 9, "{said}: {layers_part} of {} bytes", saved.len());
    let k = |name: &str| read.layers.iter().position(|l| l.layer == name).unwrap();
    let boundaries = k("turbo:boundaries");
    let items = read.layers[boundaries].body.as_ref().unwrap().len();
    says(&format!("The eight boundaries take {items} bytes, and their whole record is {}.", records[boundaries]));
    assert_eq!(read.layers[boundaries].len, 8);
    let last = read.layers.last().unwrap();
    assert_eq!(last.layer, "turbo:embeddings<turbo:chunks>");
    let said = says("The largest record is the last one");
    assert_eq!(records.iter().max(), records.last(), "{said}: {records:?}");
    // The four vectors' numbers, as the typed answer has them, are in the last layer's body, four bytes per number.
    let said = says("four vectors of 256 numbers, at four bytes per number, are 4,096 bytes by themselves");
    let body = last.body.as_ref().unwrap();
    let vectors = layer(answer.typed.as_ref().unwrap(), "turbo:embeddings<turbo:chunks>");
    let mut found = vec![];
    for v in vectors {
        let Some(Value::Vector(x)) = &v.value else { panic!("a vector row holds {:?}", v.value) };
        let numbers: Vec<u8> = x.values.iter().flat_map(|n| n.to_le_bytes()).collect();
        assert_eq!(numbers.len(), 256 * 4, "{said}");
        found.push(
            body.windows(numbers.len())
                .position(|w| w == numbers.as_slice())
                .expect("the vector's numbers in the body"),
        );
    }
    found.sort();
    assert_eq!(found.len(), 4, "{said}");
    assert!(found.windows(2).all(|w| w[1] - w[0] >= 1024), "{said}: four runs of 1,024 bytes apart, at {found:?}");
    std::fs::remove_dir_all(&dir).unwrap();
    server.stop().await;
}

/// The mechanics on the tiny test model: the printout is the answer's
/// own layers, and the file holds the answer's bytes.
#[tokio::test]
async fn graph_prints_every_layer_of_the_answer_and_saves_its_bytes() {
    let (server, at) = serving("tiny-bert", &root().join("testdata/tiny-bert-bundle")).await;
    let dir = folder("tiny");
    let file = dir.join("one.graph").display().to_string();
    let text = [("text", "# Ships"), ("text", "The steamer left Suez. It sailed to Bombay.")];
    let mut pairs = vec![("server", at.as_str()), ("save", file.as_str())];
    pairs.extend(text);
    let out = graph::run(&Settings::of(&pairs)).await.unwrap();
    let saved = std::fs::read(&file).unwrap();
    let mut request = graph::request_of(&Settings::of(&text)).unwrap();
    request.model = "tiny-bert".into();
    let answer = graph::analyzed(&at, request).await.unwrap();
    assert_eq!(saved, answer.graph.to_vec());
    let typed = answer.typed.as_ref().unwrap();
    let mut want = graph::printed(&answer, typed);
    want.push_str(&format!("\nSaved {} bytes as {file}.\n", saved.len()));
    assert_eq!(out, want);
    let rows: Vec<&str> = out.lines().skip(3).take_while(|l| !l.is_empty()).collect();
    assert_eq!(rows.len(), answer.layers.len(), "{out}");
    for (row, l) in rows.iter().zip(&answer.layers) {
        assert!(row.starts_with(&format!("{} ", l.layer)), "{row}");
        let from = graph::made_from(typed, &l.layer, &l.instance);
        assert!(!from.is_empty() && row.ends_with(&from.join(", ")), "{row}");
    }
    // Without `save` the printout stops after the table, and no file is written.
    let plain = graph::run(&Settings::of(&[("server", at.as_str()), text[0], text[1]])).await.unwrap();
    assert_eq!(plain, graph::printed(&answer, typed));
    std::fs::remove_dir_all(&dir).unwrap();
    server.stop().await;
}

/// Every refusal comes before any call: no server is at this address.
#[tokio::test]
async fn graph_refuses_what_its_block_refuses_before_it_calls() {
    let nowhere = ("server", "http://127.0.0.1:9");
    let refused = async |pairs: &[(&str, &str)]| graph::run(&Settings::of(pairs)).await.unwrap_err().to_string();
    assert_eq!(refused(&[nowhere]).await, "the block has no text: give one or more --text 'paragraph'");
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("saves", "x.graph")]).await,
        "--saves is not a setting of this block: it takes --max-tokens, --model, --save, --text, --server"
    );
    for bad in ["0", "-3", "1.5", "many"] {
        assert_eq!(
            refused(&[nowhere, ("text", "A ship."), ("max-tokens", bad)]).await,
            format!("--max-tokens `{bad}` is not a whole number of at least 1: it is the most tokens a chunk holds")
        );
    }
    assert_eq!(
        refused(&[nowhere, ("text", "A ship."), ("save", "a"), ("save", "b")]).await,
        "--save is given twice: this block takes it once"
    );
    // The budget is left out of the request when the block gives none.
    let request = graph::request_of(&Settings::of(&[("text", "a"), ("text", "b")])).unwrap();
    assert_eq!((request.text.as_str(), request.chunk_budget), ("a\n\nb", None));
}

/// No test can change the processor, so the rule is held on invented
/// lengths: the lesson's own example and a longer name.
#[test]
fn the_size_rule_moves_the_graph_by_the_difference_of_the_names() {
    let (total, name) = lesson_sizes();
    let (example, shorter) = (
        stated("so if yours is ", " bytes long, your graph is"),
        stated("bytes long, your graph is ", " bytes shorter."),
    );
    assert_eq!(graph_size(total, name, example), total - shorter, "the lesson's own example");
    assert_eq!(graph_size(total, name, name), total);
    assert_eq!(graph_size(11591, 37, 30), 11584);
    assert_eq!(graph_size(11591, 37, 52), 11606);
    let out = "9 layers over 378 bytes of text: 207 annotations. The graph is 11584 bytes.\n\nSaved 11584 bytes as journey.graph.\n";
    assert_eq!(
        as_the_lesson(out, 11584, 11591),
        "9 layers over 378 bytes of text: 207 annotations. The graph is 11591 bytes.\n\nSaved 11591 bytes as journey.graph.\n"
    );
    assert_eq!(as_the_lesson(out, 11591, 11591), out);
}

#[test]
fn the_table_lines_up_with_annotations_on_the_right() {
    let heading = ["layer", "written by", "annotations", "made from"].map(str::to_owned);
    let row = |cells: [&str; 4]| cells.map(str::to_owned).to_vec();
    let rows = [row(["turbo:a", "step:one", "9", "turbo:view"]), row(["turbo:longer", "s", "1234", ""])];
    assert_eq!(
        graph::table(&heading, &rows),
        "layer         written by  annotations  made from\n\
         turbo:a       step:one              9  turbo:view\n\
         turbo:longer  s                  1234\n"
    );
}
