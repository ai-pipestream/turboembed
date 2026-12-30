//! Every run block's example, run against a real server in this
//! process, and the examples held to `manual/blocks.md`: a run block
//! has an example, and an example is some run block's.
//!
//! It's a rule that if your change breaks a lesson's example, you update
//! the lesson in the same pull request (docs/manual.md).

use std::path::{Path, PathBuf};

use turbo_client::{RemoteClient, RemoteEndpointConfig};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, ModelConfig};
use turbo_kserve::{Serve, Server};
use turbo_manual::{BlockKind, Manual, Options};
use turbo_manual_examples::Settings;

// An example is a program: its `main` is not called here, its `run` is.
use distill::embed;
#[allow(dead_code)]
#[path = "../../../manual/examples/clients.rs"]
mod clients;
// Run against a server in `tests/centroids.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/centroids.rs"]
mod centroids;
// Run against a server in `tests/kmeans.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/kmeans.rs"]
mod kmeans;
// Run against a server in `tests/nearest.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/nearest.rs"]
mod nearest;
// Run against a server in `tests/cosine.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/cosine.rs"]
mod cosine;
// Run against a server in `tests/cuts.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/cuts.rs"]
mod cuts;
// Run against a server in `tests/solve.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/solve.rs"]
mod solve;
// Run against a server in `tests/views.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/views.rs"]
mod views;
// Run against a server in `tests/normalize.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/normalize.rs"]
mod normalize;
// Run against a server in `tests/pairs.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/pairs.rs"]
mod pairs;
// Run against a server in `tests/recall.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/recall.rs"]
mod recall;
// Run against a server in `tests/quantize.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/quantize.rs"]
mod quantize;
// Run against a server in `tests/offsets.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/offsets.rs"]
mod offsets;
// Run against a server in `tests/tokens.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/tokens.rs"]
mod tokens;
// Run against a server in `tests/stream.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/answers.rs"]
mod answers;
#[allow(dead_code)]
#[path = "../../../manual/examples/atlas.rs"]
mod atlas;
#[allow(dead_code)]
#[path = "../../../manual/examples/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../../../manual/examples/distill.rs"]
mod distill;
#[allow(dead_code)]
#[path = "../../../manual/examples/drift.rs"]
mod drift;
#[allow(dead_code)]
#[path = "../../../manual/examples/pooled.rs"]
mod pooled;
#[allow(dead_code)]
#[path = "../../../manual/examples/relations.rs"]
mod relations;
#[allow(dead_code)]
#[path = "../../../manual/examples/salience.rs"]
mod salience;
#[allow(dead_code)]
#[path = "../../../manual/examples/search.rs"]
mod search;
#[allow(dead_code)]
#[path = "../../../manual/examples/stream.rs"]
mod stream;
// Run against a server in `tests/values.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/values.rs"]
mod values;
#[allow(dead_code)]
#[path = "../../../manual/examples/widths.rs"]
mod widths;
// Run against a server in `tests/filters.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/filters.rs"]
mod filters;
// Run against a server in `tests/graph.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/graph.rs"]
mod graph;
// Run against a server in `tests/roundtrip.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/roundtrip.rs"]
mod roundtrip;
// Run against a server in `tests/export.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/export.rs"]
mod export;
// Run against a server in `tests/models.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/models.rs"]
mod models;
// Run against a server in `tests/structure.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/blocks.rs"]
mod blocks;
// Run against a server in `tests/structure.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/context.rs"]
mod context;
// Run against a server in `tests/stems.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/stems.rs"]
mod stems;
// Run against a server in `tests/lemmas.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/lemmas.rs"]
mod lemmas;
// Run against a server in `tests/entities.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/entities.rs"]
mod entities;
// Run against a server in `tests/trees.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/parse.rs"]
mod parse;
// Run against a server in `tests/trees.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/triples.rs"]
mod triples;
// Run against a server in `tests/pii.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/checks.rs"]
mod checks;
// Run against a server in `tests/pii.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/pii.rs"]
mod pii;
// Run against a server in `tests/money.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/money.rs"]
mod money;
// Run against a server in `tests/copies.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/tiers.rs"]
mod tiers;
// Run against a server in `tests/copies.rs`; here for its settings.
#[allow(dead_code)]
#[path = "../../../manual/examples/trips.rs"]
mod trips;

/// The examples this crate's tests run.
const RUN: [&str; 44] = [
    "answers",
    "atlas",
    "blocks",
    "catalog",
    "centroids",
    "checks",
    "clients",
    "context",
    "cosine",
    "cuts",
    "distill",
    "drift",
    "embed",
    "export",
    "filters",
    "graph",
    "kmeans",
    "lemmas",
    "models",
    "money",
    "nearest",
    "normalize",
    "offsets",
    "pairs",
    "entities",
    "parse",
    "pii",
    "pooled",
    "quantize",
    "recall",
    "relations",
    "roundtrip",
    "salience",
    "search",
    "solve",
    "stems",
    "stream",
    "tiers",
    "tokens",
    "triples",
    "trips",
    "values",
    "views",
    "widths",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A server with the tiny test model loaded under two names, and its address.
async fn served() -> (Server, String) {
    let bundle = root().join("testdata/tiny-bert-bundle");
    let models = ["tiny-bert", "second"]
        .map(|name| ModelConfig::parse(&format!("name={name},bundle={},device=cpu,sessions=1", bundle.display())))
        .map(Result::unwrap);
    let listen = "127.0.0.1:0".parse().unwrap();
    let server = Server::start(listen, models.into(), DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await.unwrap();
    server.load().await.unwrap();
    let at = format!("http://{}", server.local_addr());
    (server, at)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (la, lb) = (length(a), length(b));
    if la == 0.0 || lb == 0.0 { 0.0 } else { dot / (la * lb) }
}

#[tokio::test]
async fn embed_prints_the_cosine_of_every_pair_of_its_texts() {
    let (server, at) = served().await;
    let texts = ["The cat sat on the mat.", "A kitten rested on the rug.", "Interest rates rose again in March."];
    let mut pairs = vec![("server", at.as_str())];
    pairs.extend(texts.map(|text| ("text", text)));
    let out = embed::run(&Settings::of(&pairs)).await.unwrap();
    let lines: Vec<&str> = out.lines().collect();
    // No model named: the first embedding model the server serves.
    assert_eq!(lines[0], "tiny-bert: 3 vectors of 32 numbers", "{out}");
    assert!(out.ends_with('\n') && lines.len() == 4, "{out}");
    // The same vectors by the client library's own call, and their cosines.
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let (flat, width) = client.embed_texts("tiny-bert", &texts, None, None, None).await.unwrap();
    let vectors: Vec<&[f32]> = flat.chunks(width).collect();
    for (i, line) in lines[1..].iter().enumerate() {
        let want: Vec<String> = vectors.iter().map(|other| format!("{:.3}", cosine(vectors[i], other))).collect();
        assert_eq!(*line, want.join("  "), "row {i} of\n{out}");
        assert_eq!(want[i], "1.000");
    }
    // The model the block names.
    pairs.push(("model", "second"));
    let named = embed::run(&Settings::of(&pairs)).await.unwrap();
    assert_eq!(named.lines().next(), Some("second: 3 vectors of 32 numbers"), "{named}");
    // One text: one vector, and its cosine with itself.
    let one = embed::run(&Settings::of(&[("server", &at), ("text", "one")])).await.unwrap();
    assert_eq!(one, "tiny-bert: 1 vector of 32 numbers\n1.000\n");
    // A refusal is the server's own words.
    let unknown = embed::run(&Settings::of(&[("server", &at), ("model", "nobody"), ("text", "one")])).await;
    let why = unknown.unwrap_err().to_string();
    assert!(why.contains("nobody"), "{why}");
    server.stop().await;
    // With no server there, the failure says so and nothing hangs.
    assert!(embed::run(&Settings::of(&pairs)).await.is_err());
}

// The test model's vectors have length 1, so the server run above cannot
// tell a cosine from a dot product. Vectors of other lengths can.
#[test]
fn the_cosine_embed_prints_does_not_grow_with_the_vectors() {
    let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-6, "{got} is not {want}");
    near(embed::cosine(&[3.0, 0.0], &[0.0, 4.0]), 0.0);
    near(embed::cosine(&[2.0, 0.0], &[5.0, 0.0]), 1.0);
    near(embed::cosine(&[1.0, 2.0], &[-2.0, -4.0]), -1.0);
    near(embed::cosine(&[3.0, 0.0], &[2.0, 2.0]), std::f32::consts::FRAC_1_SQRT_2);
    // A text with nothing in it to embed comes back as zeros. The page
    // draws 0 for it, and so does the program: never NaN.
    near(embed::cosine(&[0.0, 0.0], &[2.0, 2.0]), 0.0);
    near(embed::cosine(&[2.0, 2.0], &[0.0, 0.0]), 0.0);
    near(embed::cosine(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
    // A vector that holds no number gives no number, as on the page,
    // unless the other vector is zeros: then it is 0 there too.
    near(embed::cosine(&[f32::NAN, 0.0], &[0.0, 0.0]), 0.0);
    near(embed::cosine(&[0.0, 0.0], &[f32::NAN, 0.0]), 0.0);
    assert!(embed::cosine(&[f32::NAN, 0.0], &[1.0, 0.0]).is_nan());
}

/// The program reads four-byte floats. An answer in another datatype
/// would be read as half as many vectors of wrong numbers.
#[test]
fn embed_reads_four_byte_floats_and_refuses_another_datatype() {
    use turbo_client::proto::model_infer_response::InferOutputTensor;
    use turbo_client::proto::{InferTensorContents, ModelInferResponse};
    let vectors = [1.0f32, 2.0, 3.0, -4.5];
    let output = |datatype: &str| InferOutputTensor {
        name: "vectors".into(),
        datatype: datatype.into(),
        shape: vec![2, 2],
        ..Default::default()
    };
    let raw: Vec<u8> = vectors.iter().flat_map(|x| x.to_le_bytes()).collect();
    let answer = |datatype: &str| ModelInferResponse {
        outputs: vec![output(datatype)],
        raw_output_contents: vec![raw.clone().into()],
        ..Default::default()
    };
    assert_eq!(embed::numbers(&answer("FP32"), 2), Ok((2, vectors.to_vec())));
    // The same numbers as a list of floats.
    let listed = InferOutputTensor {
        contents: Some(InferTensorContents { fp32_contents: vectors.to_vec(), ..Default::default() }),
        ..output("FP32")
    };
    let answer_listed = ModelInferResponse { outputs: vec![listed], ..Default::default() };
    assert_eq!(embed::numbers(&answer_listed, 2), Ok((2, vectors.to_vec())));
    for other in ["FP16", "BF16", "INT8", ""] {
        let said = embed::numbers(&answer(other), 2).unwrap_err();
        assert_eq!(said, format!("the answer's numbers are {other}, and this program reads FP32"));
    }
    assert_eq!(embed::numbers(&ModelInferResponse::default(), 2).unwrap_err(), "the answer holds no output");
}

/// A malformed answer is refused, not misread: the wrong output name,
/// two outputs, numbers that do not fill the shape, a trailing byte
/// past the last whole float, and a zero width.
#[test]
fn embed_refuses_a_malformed_answer() {
    use turbo_client::proto::model_infer_response::InferOutputTensor;
    use turbo_client::proto::{InferTensorContents, ModelInferResponse};
    let output =
        InferOutputTensor { name: "vectors".into(), datatype: "FP32".into(), shape: vec![2, 2], ..Default::default() };
    let raw_of = |floats: &[f32]| floats.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let raw_answer = |outputs: Vec<InferOutputTensor>, bytes: Vec<u8>| ModelInferResponse {
        outputs,
        raw_output_contents: vec![bytes.into()],
        ..Default::default()
    };
    let floats = [1.0f32, 2.0, 3.0, -4.5, 5.0];
    // The bytes fit a 2 x 2 matrix, but the shape or the input count disagrees.
    for shape in [vec![2, 2, 3], vec![4], vec![0, 2], vec![-2, -2], vec![2, i64::MAX]] {
        let malformed = InferOutputTensor { shape, ..output.clone() };
        assert!(embed::numbers(&raw_answer(vec![malformed], raw_of(&floats[..4])), 2).is_err());
    }
    let matrix = raw_answer(vec![output.clone()], raw_of(&floats[..4]));
    for texts in [1, 3] {
        assert!(embed::numbers(&matrix, texts).unwrap_err().contains("one vector per text"));
    }
    // The wrong output name, and two outputs.
    let named = InferOutputTensor { name: "logits".into(), ..output.clone() };
    assert_eq!(
        embed::numbers(&raw_answer(vec![named], raw_of(&floats[..4])), 2).unwrap_err(),
        "the answer's output is `logits`, and this program reads `vectors`"
    );
    assert_eq!(
        embed::numbers(&raw_answer(vec![output.clone(), output.clone()], raw_of(&floats[..4])), 2).unwrap_err(),
        "the answer holds 2 outputs, and this program reads one"
    );
    // Five numbers for a [2, 2] shape, raw and listed.
    assert_eq!(
        embed::numbers(&raw_answer(vec![output.clone()], raw_of(&floats)), 2).unwrap_err(),
        "the answer holds 5 numbers for 2 vectors of 2"
    );
    let listed = InferOutputTensor {
        contents: Some(InferTensorContents { fp32_contents: floats.to_vec(), ..Default::default() }),
        ..output.clone()
    };
    assert_eq!(
        embed::numbers(&ModelInferResponse { outputs: vec![listed], ..Default::default() }, 2).unwrap_err(),
        "the answer holds 5 numbers for 2 vectors of 2"
    );
    // A trailing byte past the last whole float, and a zero width.
    let mut ragged = raw_of(&floats[..4]);
    ragged.push(9);
    assert_eq!(
        embed::numbers(&raw_answer(vec![output.clone()], ragged), 2).unwrap_err(),
        "the answer holds 1 byte past its last whole float"
    );
    let flat = InferOutputTensor { shape: vec![2, 0], ..output.clone() };
    assert_eq!(
        embed::numbers(&raw_answer(vec![flat], Vec::new()), 2).unwrap_err(),
        "the answer's vectors have no width"
    );
}

/// A mistyped setting must not be a run on the first served model, or
/// a call with no text: the program refuses it before it calls.
#[tokio::test]
async fn an_example_refuses_a_setting_its_block_does_not_have() {
    // No server is at this address, and none is asked.
    let nowhere = ("server", "http://127.0.0.1:9");
    for (key, value) in [("modle", "nobody"), ("texts", "one")] {
        let why = embed::run(&Settings::of(&[nowhere, ("text", "cat"), (key, value)])).await.unwrap_err().to_string();
        assert_eq!(why, format!("--{key} is not a setting of this block: it takes --model, --text, --server"));
    }
    // A lesson refuses `model:` given twice, and so does the program: it
    // must not run on the first and drop the second.
    let twice = Settings::of(&[nowhere, ("text", "cat"), ("model", "a"), ("model", "b")]);
    assert_eq!(embed::run(&twice).await.unwrap_err().to_string(), "--model is given twice: this block takes it once");
    // What each program takes is what `manual/blocks.md` lists for its block.
    let manual = Manual::from_dir(&root().join("manual"), &Options::default()).unwrap();
    let listed = |name: &str| {
        let block = manual.registry.blocks.iter().find(|b| b.kind == BlockKind::Run && b.name == name).unwrap();
        // `text+` for a setting that may repeat, as the table writes it.
        let mut names: Vec<String> =
            block.settings.iter().map(|s| if s.repeats { format!("{}+", s.name) } else { s.name.clone() }).collect();
        names.sort_unstable();
        names
    };
    assert_eq!(embed::SETTINGS.map(str::to_owned).to_vec(), listed("embed"), "`run embed` in manual/blocks.md");
    assert_eq!(
        centroids::SETTINGS.map(str::to_owned).to_vec(),
        listed("centroids"),
        "`run centroids` in manual/blocks.md"
    );
    assert_eq!(kmeans::SETTINGS.map(str::to_owned).to_vec(), listed("kmeans"), "`run kmeans` in manual/blocks.md");
    assert_eq!(nearest::SETTINGS.map(str::to_owned).to_vec(), listed("nearest"), "`run nearest` in manual/blocks.md");
    assert_eq!(cosine::SETTINGS.map(str::to_owned).to_vec(), listed("cosine"), "`run cosine` in manual/blocks.md");
    assert_eq!(cuts::SETTINGS.map(str::to_owned).to_vec(), listed("cuts"), "`run cuts` in manual/blocks.md");
    assert_eq!(solve::SETTINGS.map(str::to_owned).to_vec(), listed("solve"), "`run solve` in manual/blocks.md");
    assert_eq!(views::SETTINGS.map(str::to_owned).to_vec(), listed("views"), "`run views` in manual/blocks.md");
    assert_eq!(
        normalize::SETTINGS.map(str::to_owned).to_vec(),
        listed("normalize"),
        "`run normalize` in manual/blocks.md"
    );
    assert_eq!(pairs::SETTINGS.map(str::to_owned).to_vec(), listed("pairs"), "`run pairs` in manual/blocks.md");
    assert_eq!(recall::SETTINGS.map(str::to_owned).to_vec(), listed("recall"), "`run recall` in manual/blocks.md");
    assert_eq!(
        quantize::SETTINGS.map(str::to_owned).to_vec(),
        listed("quantize"),
        "`run quantize` in manual/blocks.md"
    );
    assert_eq!(offsets::SETTINGS.map(str::to_owned).to_vec(), listed("offsets"), "`run offsets` in manual/blocks.md");
    assert_eq!(tokens::SETTINGS.map(str::to_owned).to_vec(), listed("tokens"), "`run tokens` in manual/blocks.md");
    assert_eq!(stream::SETTINGS.map(str::to_owned).to_vec(), listed("stream"), "`run stream` in manual/blocks.md");
    assert_eq!(
        relations::SETTINGS.map(str::to_owned).to_vec(),
        listed("relations"),
        "`run relations` in manual/blocks.md"
    );
    assert_eq!(salience::SETTINGS.map(str::to_owned).to_vec(), listed("salience"));
    assert_eq!(answers::SETTINGS.map(str::to_owned).to_vec(), listed("answers"));
    assert_eq!(drift::SETTINGS.map(str::to_owned).to_vec(), listed("drift"));
    assert_eq!(clients::SETTINGS.map(str::to_owned).to_vec(), listed("clients"));
    assert_eq!(distill::SETTINGS.map(str::to_owned).to_vec(), listed("distill"));
    assert_eq!(catalog::SETTINGS.map(str::to_owned).to_vec(), listed("catalog"));
    assert_eq!(search::SETTINGS.map(str::to_owned).to_vec(), listed("search"));
    assert_eq!(atlas::SETTINGS.map(str::to_owned).to_vec(), listed("atlas"), "`run atlas` in manual/blocks.md");
    assert_eq!(pooled::SETTINGS.map(str::to_owned).to_vec(), listed("pooled"), "`run pooled` in manual/blocks.md");
    assert_eq!(widths::SETTINGS.map(str::to_owned).to_vec(), listed("widths"), "`run widths` in manual/blocks.md");
    assert_eq!(values::SETTINGS.map(str::to_owned).to_vec(), listed("values"), "`run values` in manual/blocks.md");
    assert_eq!(filters::SETTINGS.map(str::to_owned).to_vec(), listed("filters"), "`run filters` in manual/blocks.md");
    assert_eq!(graph::SETTINGS.map(str::to_owned).to_vec(), listed("graph"), "`run graph` in manual/blocks.md");
    assert_eq!(
        roundtrip::SETTINGS.map(str::to_owned).to_vec(),
        listed("roundtrip"),
        "`run roundtrip` in manual/blocks.md"
    );
    assert_eq!(export::SETTINGS.map(str::to_owned).to_vec(), listed("export"), "`run export` in manual/blocks.md");
    assert_eq!(models::SETTINGS.map(str::to_owned).to_vec(), listed("models"), "`run models` in manual/blocks.md");
    assert_eq!(blocks::SETTINGS.map(str::to_owned).to_vec(), listed("blocks"), "`run blocks` in manual/blocks.md");
    assert_eq!(context::SETTINGS.map(str::to_owned).to_vec(), listed("context"), "`run context` in manual/blocks.md");
    assert_eq!(stems::SETTINGS.map(str::to_owned).to_vec(), listed("stems"), "`run stems` in manual/blocks.md");
    assert_eq!(lemmas::SETTINGS.map(str::to_owned).to_vec(), listed("lemmas"), "`run lemmas` in manual/blocks.md");
    assert_eq!(
        entities::SETTINGS.map(str::to_owned).to_vec(),
        listed("entities"),
        "`run entities` in manual/blocks.md"
    );
    assert_eq!(parse::SETTINGS.map(str::to_owned).to_vec(), listed("parse"), "`run parse` in manual/blocks.md");
    assert_eq!(triples::SETTINGS.map(str::to_owned).to_vec(), listed("triples"), "`run triples` in manual/blocks.md");
    assert_eq!(checks::SETTINGS.map(str::to_owned).to_vec(), listed("checks"), "`run checks` in manual/blocks.md");
    assert_eq!(money::SETTINGS.map(str::to_owned).to_vec(), listed("money"), "`run money` in manual/blocks.md");
    assert_eq!(pii::SETTINGS.map(str::to_owned).to_vec(), listed("pii"), "`run pii` in manual/blocks.md");
    assert_eq!(tiers::SETTINGS.map(str::to_owned).to_vec(), listed("tiers"), "`run tiers` in manual/blocks.md");
    assert_eq!(trips::SETTINGS.map(str::to_owned).to_vec(), listed("trips"), "`run trips` in manual/blocks.md");
}

/// The command a lesson page shows under a block is typed into a shell,
/// which must hand the example the block's settings, whatever they hold.
#[cfg(unix)]
#[test]
fn a_shell_gives_the_example_the_settings_the_page_shows() {
    let texts = ["The cat's mat.", "a <b> & \"c\" $HOME `id` \\ * ~", "--dashes ; first # and 'quotes'"];
    let block: String = texts.iter().map(|text| format!("text: {text}\n")).collect();
    let mut files = turbo_manual::Files::new();
    let mut put = |path: &str, text: String| drop(files.insert(path.to_owned(), text.into_bytes()));
    put("SUMMARY.md", "# Summary\n\n# Start\n\n- [Shell](shell.md)\n".into());
    put("blocks.md", std::fs::read_to_string(root().join("manual/blocks.md")).unwrap());
    put("shell.md", format!("---\ntitle: Shell\n---\n\n# Shell\n\n```turbo run embed\n{block}```\n"));
    put("examples/embed.rs", "fn main() {}\n".into());
    let manual = Manual::load(&files, &Options::default()).unwrap();
    let html = &manual.lessons[0].html;
    let shown = html.split_once("or zsh: <code>").and_then(|(_, rest)| rest.split_once("</code>")).unwrap().0;
    let command = shown.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&amp;", "&");
    let start = format!("cargo run -p {} --example embed --", turbo_manual::EXAMPLES_PACKAGE);
    let arguments = command.strip_prefix(&start).unwrap_or_else(|| panic!("{command}"));
    // The shell's own reading of the arguments, one to a line.
    let script = format!("printf '%s\\n'{arguments}");
    let out = std::process::Command::new("sh").arg("-c").arg(&script).output().unwrap();
    assert!(out.status.success(), "{script}: {}", String::from_utf8_lossy(&out.stderr));
    let read = Settings::parse(String::from_utf8(out.stdout).unwrap().lines().map(str::to_owned)).unwrap();
    assert_eq!(read, Settings::of(&texts.map(|text| ("text", text))), "{script}");
}

#[test]
fn every_run_block_has_its_example_and_every_example_its_block() {
    let manual = Manual::from_dir(&root().join("manual"), &Options::default()).unwrap();
    let blocks = manual.registry.blocks.iter().filter(|block| block.kind == BlockKind::Run);
    let mut blocks: Vec<&str> = blocks.map(|block| block.name.as_str()).collect();
    blocks.sort_unstable();
    assert!(!blocks.is_empty(), "manual/blocks.md lists no run block");
    let mut run = RUN.to_vec();
    run.sort_unstable();
    assert_eq!(run, blocks, "the examples these tests run are not the run blocks of manual/blocks.md");
    // The sources, beside the lessons.
    let mut files: Vec<String> = std::fs::read_dir(root().join("manual/examples"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort_unstable();
    assert_eq!(files, blocks.iter().map(|name| format!("{name}.rs")).collect::<Vec<_>>());
    // The targets `cargo run --example NAME` finds.
    let manifest = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap();
    let mut targets: Vec<&str> = manifest.split("[[example]]\n").skip(1).collect();
    targets.sort_unstable();
    assert_eq!(targets.len(), blocks.len(), "{manifest}");
    for (target, name) in targets.iter().zip(&blocks) {
        let lines = format!("name = \"{name}\"\npath = \"../../manual/examples/{name}.rs\"\n");
        assert!(target.starts_with(&lines), "the manifest's example for `{name}` is:\n{target}");
    }
}

#[tokio::test]
async fn clients_report_shape_and_first_coordinate() {
    let (server, at) = served().await;
    let inputs = ["A red kite flew over the hill.", "Un café à Zürich."];
    let client = RemoteClient::new(RemoteEndpointConfig::new(at.clone()));
    let (values, _) = client.embed_texts("tiny-bert", &inputs, None, None, None).await.unwrap();
    let settings = Settings::of(&[("server", &at), ("text", inputs[0]), ("text", inputs[1])]);
    let out = clients::run(&settings).await.unwrap();
    assert_eq!(out, format!("tiny-bert [2, 32] first {:.6}\n", values[0]));
    assert!(clients::run(&Settings::of(&[("server", &at)])).await.is_err());
    drop(server);
}
