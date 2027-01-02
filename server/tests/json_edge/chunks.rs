//! `POST /v1/chunks` is AnalyzeDocumentProgressive over the chunking
//! steps: the same cuts, token counts, texts and vectors as the typed
//! projection that call completes with, for every field the route
//! takes, and the call's own refusals, step failures, tokens and counts.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};
use tokio_stream::StreamExt as _;
use turbo_kserve::AuthConfig;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::proto::result::{
    AnalysisStepFailure, AnalyzePipelineRequest, ChunkBudget, OffsetMode, TypedDocumentResult, TypedResultOptions,
};

use crate::json_edge::common::Analysis;
use crate::json_edge::guards::{counted, refused_as, says};
use crate::json_edge::http::{get, post, post_with};
use crate::json_edge::kserve::*;
use crate::json_edge::{CHUNKS, analysis, serve_edge, tiny_edge};

const ANALYZE_PROGRESSIVE: &str = "turbo.result.v1.AnalysisService/AnalyzeDocumentProgressive";

/// A document of headings, paragraphs and a list, with text outside
/// ASCII and outside the BMP so the three offset units differ.
const TEXT: &str = "# Caf\u{e9} notes \u{1F680}\n\n\
    The first paragraph opens the report. It names the people who wrote it and the week they met. \
    Nothing in it is long, but it has several sentences.\n\n\
    ## Findings\n\n\
    The second section holds the findings. Each finding is one sentence of plain words. \
    The na\u{ef}ve reading of the numbers was wrong, and the r\u{e9}sum\u{e9} of the method says why. \
    A reader who skips ahead still finds the totals here.\n\n\
    - one item of the list\n- another item, a little longer than the first\n\n\
    ## Closing\n\n\
    The last paragraph closes the report \u{1F680}. It thanks the reader and names the next meeting.\n";

/// The AnalyzeDocumentProgressive request the route's page says a JSON
/// request is.
fn grpc_request(
    model: &str,
    text: &str,
    offsets: OffsetMode,
    budget: (u32, u32),
    embeddings: bool,
) -> AnalyzePipelineRequest {
    let mut steps = vec![
        "turbo-structure:blocks",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:structure-boundaries",
        "turbo:subwords",
        "turbo:chunker",
    ];
    if embeddings {
        steps.push("turbo:chunk-vectors");
    }
    AnalyzePipelineRequest {
        text: text.into(),
        model: model.into(),
        offsets: offsets as i32,
        steps: steps.into_iter().map(String::from).collect(),
        chunk_budget: (budget != (0, 0)).then_some(ChunkBudget {
            max_tokens: budget.0,
            target_tokens: budget.1,
            ..Default::default()
        }),
        typed_result: Some(TypedResultOptions { view: 0, offsets: offsets as i32, chunk_text: false }),
        ..Default::default()
    }
}

/// The call read to its end: its typed projection and its step failures.
async fn progressive(
    c: &mut Analysis,
    request: AnalyzePipelineRequest,
) -> (Option<TypedDocumentResult>, Vec<AnalysisStepFailure>) {
    let mut events = c.analyze_document_progressive(request).await.unwrap().into_inner();
    let (mut typed, mut failures) = (None, Vec::new());
    while let Some(event) = events.next().await {
        match event.unwrap().event {
            Some(Event::Complete(done)) => typed = done.typed,
            Some(Event::StepFailed(step)) => failures.push(step),
            _ => {}
        }
    }
    (typed, failures)
}

/// One row of the call's chunk layer: its span, level, parent, tokens,
/// over-budget mark, and its text and vector when asked for.
#[derive(Debug, Clone, PartialEq)]
struct Chunk {
    start: u32,
    end: u32,
    level: u32,
    parent: Option<u32>,
    tokens: u32,
    over_budget: bool,
    text: Option<String>,
    vector: Option<Vec<f32>>,
}

/// The chunks of a typed projection, with each one's vector when the
/// projection has the vector layer.
fn chunks_of(typed: &TypedDocumentResult) -> Vec<Chunk> {
    let layer = |id: &str| typed.layers.iter().find(|l| l.id == id && l.instance.is_empty());
    let vectors = layer("turbo:embeddings<turbo:chunks>");
    let chunks = layer("turbo:chunks").expect("a chunk layer");
    chunks
        .annotations
        .iter()
        .enumerate()
        .map(|(k, a)| {
            let Some(Typed::Chunk(chunk)) = &a.value else { panic!("{a:?}") };
            assert_eq!(a.spans.len(), 1, "{a:?}");
            let vector = vectors.map(|v| match &v.annotations[k].value {
                Some(Typed::Vector(v)) => {
                    assert!(!v.empty && v.target_index as usize == k, "{v:?}");
                    v.values.clone()
                }
                other => panic!("{other:?}"),
            });
            Chunk {
                start: a.spans[0].start,
                end: a.spans[0].end,
                level: chunk.level,
                parent: chunk.parent_index,
                tokens: chunk.model_tokens,
                over_budget: chunk.over_budget,
                text: None,
                vector,
            }
        })
        .collect()
}

/// The body the route answers for `chunks`: each number the shortest
/// decimal that reads back as the call's float32.
fn body_of(chunks: &[Chunk], offsets: &str) -> String {
    let each: Vec<String> = chunks
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let parent = c.parent.map_or("null".to_owned(), |p| p.to_string());
            let mut out = format!(
                "{{\"object\":\"chunk\",\"index\":{index},\"start\":{},\"end\":{},\"level\":{},\"parent\":{parent},\
                 \"tokens\":{},\"over_budget\":{}",
                c.start, c.end, c.level, c.tokens, c.over_budget
            );
            if let Some(text) = &c.text {
                out += &format!(",\"text\":{}", Value::from(text.as_str()));
            }
            if let Some(vector) = &c.vector {
                let values: Vec<String> = vector.iter().map(f32::to_string).collect();
                out += &format!(",\"embedding\":[{}]", values.join(","));
            }
            out + "}"
        })
        .collect();
    format!("{{\"object\":\"list\",\"model\":\"{NAME}\",\"offsets\":\"{offsets}\",\"data\":[{}]}}", each.join(","))
}

/// `start..end` of `text` in `offsets` units.
fn slice(text: &str, offsets: OffsetMode, start: u32, end: u32) -> String {
    let (start, end) = (start as usize, end as usize);
    match offsets {
        OffsetMode::Utf8 => text[start..end].to_owned(),
        OffsetMode::Utf16 => String::from_utf16(&text.encode_utf16().collect::<Vec<_>>()[start..end]).unwrap(),
        OffsetMode::CodePoint => text.chars().skip(start).take(end - start).collect(),
    }
}

/// Posts `request` and holds the answer's bytes to `want`.
async fn answers(addr: SocketAddr, request: &Value, want: &str) -> Value {
    let reply = post(addr, CHUNKS, request).await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(String::from_utf8_lossy(&reply.body), want, "{request}");
    reply.json()
}

#[tokio::test]
async fn the_chunks_are_the_progressive_calls_typed_projection() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut c = analysis(&s).await;
    let mut texts_by_unit = Vec::new();
    for (name, offsets) in
        [("utf8", OffsetMode::Utf8), ("utf16", OffsetMode::Utf16), ("code_point", OffsetMode::CodePoint)]
    {
        let (typed, failures) = progressive(&mut c, grpc_request(NAME, TEXT, offsets, (0, 0), true)).await;
        assert!(failures.is_empty(), "{failures:?}");
        let chunks = chunks_of(&typed.expect("the typed projection"));
        assert!(chunks.len() >= 3, "the text is several chunks: {chunks:?}");
        let mut request = json!({ "model": NAME, "text": TEXT, "offsets": name });
        if offsets == OffsetMode::Utf8 {
            // The unit of an unasked request is gRPC's own default.
            request.as_object_mut().unwrap().remove("offsets");
        }
        let answer = answers(addr, &request, &body_of(&chunks, name)).await;
        let data = answer["data"].as_array().unwrap();
        // Each row is a span of the text in the unit asked for, with its
        // own vector.
        let span = |d: &Value| (d["start"].as_u64().unwrap() as u32, d["end"].as_u64().unwrap() as u32);
        let texts: Vec<String> = data.iter().map(|d| slice(TEXT, offsets, span(d).0, span(d).1)).collect();
        assert!(texts.iter().all(|t| !t.trim().is_empty()), "{texts:?}");
        for d in data {
            assert_eq!(d.as_object().unwrap().len(), 9, "{d}");
            assert_eq!(d["embedding"].as_array().unwrap().len(), 32);
        }
        // The level 0 rows are the chunks: in document order, apart, and
        // within the model's window. A row above is a section, the
        // parent of the chunks cut from it, and comes before them.
        let leaves: Vec<&Value> = data.iter().filter(|d| d["level"] == 0).collect();
        assert!(leaves.len() >= 3 && leaves.len() < data.len(), "{answer}");
        assert!(leaves.windows(2).all(|w| span(w[0]).1 <= span(w[1]).0), "{answer}");
        for leaf in &leaves {
            assert!(leaf["tokens"].as_u64().unwrap() <= 62 && leaf["over_budget"] == false, "{leaf}");
            let parent = &data[leaf["parent"].as_u64().expect("a chunk under a heading has a parent") as usize];
            assert!(parent["index"].as_u64() < leaf["index"].as_u64() && parent["level"] == 1, "{parent}");
            assert!(span(parent).0 <= span(leaf).0 && span(leaf).1 <= span(parent).1, "{leaf} in {parent}");
        }
        assert!(data.iter().filter(|d| d["level"] != 0).all(|d| d["parent"].is_null()), "{answer}");
        texts_by_unit.push(texts);
    }
    // The three units name the same chunks.
    assert!(texts_by_unit[0].iter().any(|t| !t.is_ascii()), "{texts_by_unit:?}");
    assert_eq!(texts_by_unit[0], texts_by_unit[1]);
    assert_eq!(texts_by_unit[0], texts_by_unit[2]);

    // `return_embeddings` off is the call without its vector step: the
    // same chunks and no vectors, there and here.
    let (with, _) = progressive(&mut c, grpc_request(NAME, TEXT, OffsetMode::Utf8, (0, 0), true)).await;
    let (without, failures) = progressive(&mut c, grpc_request(NAME, TEXT, OffsetMode::Utf8, (0, 0), false)).await;
    assert!(failures.is_empty(), "{failures:?}");
    let (with, without) = (chunks_of(&with.unwrap()), chunks_of(&without.unwrap()));
    assert!(without.iter().all(|c| c.vector.is_none()));
    let spans = |chunks: &[Chunk]| chunks.iter().map(|c| (c.start, c.end, c.tokens)).collect::<Vec<_>>();
    assert_eq!(spans(&with), spans(&without));
    let request = json!({ "model": NAME, "text": TEXT, "return_embeddings": false });
    let answer = answers(addr, &request, &body_of(&without, "utf8")).await;
    assert_eq!(answer["data"][0].as_object().unwrap().len(), 8, "{answer}");

    // A text of nothing is the call's answer of no chunks.
    let (typed, _) = progressive(&mut c, grpc_request(NAME, "", OffsetMode::Utf8, (0, 0), true)).await;
    let none = chunks_of(&typed.unwrap());
    assert!(none.is_empty(), "{none:?}");
    answers(addr, &json!({ "model": NAME, "text": "" }), &body_of(&none, "utf8")).await;
    s.stop().await;
}

/// `return_text` (#3692) is the call's `typed_result.chunk_text`: each
/// row's `text` is the text the call gives its chunk, the slice of the
/// text sent at the row's span, in every unit. Left out or `false`, the
/// call is asked for none and the answer is the one without it.
#[tokio::test]
async fn return_text_is_the_calls_chunk_text() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut c = analysis(&s).await;
    for (name, offsets) in
        [("utf8", OffsetMode::Utf8), ("utf16", OffsetMode::Utf16), ("code_point", OffsetMode::CodePoint)]
    {
        let mut asked = grpc_request(NAME, TEXT, offsets, (0, 0), false);
        asked.typed_result.as_mut().unwrap().chunk_text = true;
        let (typed, failures) = progressive(&mut c, asked).await;
        assert!(failures.is_empty(), "{failures:?}");
        let typed = typed.expect("the typed projection");
        let layer = typed.layers.iter().find(|l| l.id == "turbo:chunks" && l.instance.is_empty()).unwrap();
        let mut chunks = chunks_of(&typed);
        for (chunk, annotation) in chunks.iter_mut().zip(&layer.annotations) {
            let Some(Typed::Chunk(asked)) = &annotation.value else { panic!("{annotation:?}") };
            assert_eq!(asked.text, slice(TEXT, offsets, chunk.start, chunk.end), "{name}");
            chunk.text = Some(asked.text.clone());
        }
        let request = json!({ "model": NAME, "text": TEXT, "offsets": name, "return_text": true,
            "return_embeddings": false });
        let answer = answers(addr, &request, &body_of(&chunks, name)).await;
        let data = answer["data"].as_array().unwrap();
        assert!(data.len() >= 3 && data.iter().all(|d| d.as_object().unwrap().len() == 9), "{answer}");
        assert!(data.iter().any(|d| d["text"].as_str().unwrap().contains('\u{1F680}')), "{answer}");
        // Unasked, no row has a text, as before.
        let (plain, _) = progressive(&mut c, grpc_request(NAME, TEXT, offsets, (0, 0), false)).await;
        let plain = chunks_of(&plain.unwrap());
        chunks.iter_mut().for_each(|c| c.text = None);
        assert_eq!(plain, chunks);
        for unasked in [json!(false), Value::Null] {
            let request = json!({ "model": NAME, "text": TEXT, "offsets": name, "return_text": unasked,
                "return_embeddings": false });
            answers(addr, &request, &body_of(&plain, name)).await;
        }
    }
    // An empty document, asked for text, is still the call's empty list.
    // Nothing is invented at the edge.
    let mut empty_req = grpc_request(NAME, "", OffsetMode::Utf8, (0, 0), false);
    empty_req.typed_result.as_mut().unwrap().chunk_text = true;
    let (empty_typed, empty_failures) = progressive(&mut c, empty_req).await;
    assert!(empty_failures.is_empty(), "{empty_failures:?}");
    let empty_typed = empty_typed.expect("the typed projection");
    let layer = empty_typed.layers.iter().find(|l| l.id == "turbo:chunks" && l.instance.is_empty()).unwrap();
    assert!(layer.annotations.is_empty(), "{layer:?}");
    let none = chunks_of(&empty_typed);
    let request = json!({ "model": NAME, "text": "", "return_text": true, "return_embeddings": false });
    let answer = answers(addr, &request, &body_of(&none, "utf8")).await;
    assert!(answer["data"].as_array().unwrap().is_empty(), "{answer}");
    s.stop().await;
}

/// `max_tokens` and `target_tokens` are the call's `chunk_budget`: a
/// smaller budget cuts the text into more chunks, each within it, and
/// the route answers those.
#[tokio::test]
async fn the_budget_is_the_calls_chunk_budget() {
    let (s, _c, addr) = tiny_edge(1).await;
    let mut c = analysis(&s).await;
    let chunks = async |c: &mut Analysis, budget: (u32, u32)| {
        let (typed, failures) = progressive(c, grpc_request(NAME, TEXT, OffsetMode::CodePoint, budget, true)).await;
        assert!(failures.is_empty(), "{budget:?}: {failures:?}");
        chunks_of(&typed.expect("the typed projection"))
    };
    let default = chunks(&mut c, (0, 0)).await;
    let mut counts = vec![default.len()];
    for (max_tokens, target_tokens) in [(40u32, 0u32), (24, 0), (24, 8), (0, 12)] {
        let cut = chunks(&mut c, (max_tokens, target_tokens)).await;
        let most = if max_tokens == 0 { 64 } else { max_tokens };
        assert!(cut.iter().all(|c| c.over_budget || c.tokens <= most), "{max_tokens}: {cut:?}");
        assert!(cut.iter().any(|c| !c.over_budget), "{cut:?}");
        assert!(
            cut.len() > default.len(),
            "{max_tokens}/{target_tokens}: {} chunks, {} by default",
            cut.len(),
            default.len()
        );
        let mut request = json!({ "model": NAME, "text": TEXT, "offsets": "code_point" });
        for (name, value) in [("max_tokens", max_tokens), ("target_tokens", target_tokens)] {
            if value != 0 {
                request[name] = json!(value);
            }
        }
        answers(addr, &request, &body_of(&cut, "code_point")).await;
        counts.push(cut.len());
    }
    // A tighter ceiling is more chunks, and so is a smaller target under one ceiling.
    assert!(counts[1] < counts[2] && counts[2] <= counts[3], "{counts:?}");
    // 0 is the field left out: the model's default.
    let zeros = json!({ "model": NAME, "text": TEXT, "offsets": "code_point", "max_tokens": 0, "target_tokens": 0 });
    answers(addr, &zeros, &body_of(&default, "code_point")).await;

    // A budget the model's window cannot hold, or with no room for text,
    // is the call's refusal naming its field.
    for (budget, names) in [
        ((65u32, 0u32), "max_tokens 65 is over the"),
        ((2, 0), "max_tokens 2 leaves no room for text"),
        ((24, 25), "target_tokens 25 is over max_tokens 24"),
    ] {
        let grpc = c.analyze_document_progressive(grpc_request(NAME, TEXT, OffsetMode::Utf8, budget, true)).await;
        let grpc = grpc.err().unwrap_or_else(|| panic!("{budget:?} was served"));
        assert_eq!(refusal(&grpc), (Code::InvalidArgument, 256, 19), "{grpc:?}");
        assert!(grpc.message().contains(names), "{grpc:?}");
        let request = json!({ "model": NAME, "text": TEXT, "max_tokens": budget.0, "target_tokens": budget.1 });
        let reply = post(addr, CHUNKS, &request).await;
        assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "TURBO_E_INVALID_ARGUMENT"), "{budget:?}");
        assert_eq!(reply.error().2, grpc.message());
    }
    // A budget on a pipeline with no chunker is refused over gRPC.
    let mut unchunked = grpc_request(NAME, TEXT, OffsetMode::Utf8, (24, 0), false);
    unchunked.steps.retain(|s| s != "turbo:chunker");
    let grpc = c.analyze_document_progressive(unchunked).await.expect_err("a budget with no chunker was served");
    assert_eq!(refusal(&grpc), (Code::InvalidArgument, 256, 19), "{grpc:?}");
    assert!(grpc.message().contains("the steps do not include turbo:chunker"), "{grpc:?}");
    s.stop().await;
}

static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A copy of the tiny static bundle whose row of the token "zebra" is
/// NaN, so a chunk holding that word pools to a vector the call
/// refuses. Removed on drop.
struct Poisoned(PathBuf);

impl Drop for Poisoned {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        match entry.file_type().unwrap().is_dir() {
            true => copy_dir(&entry.path(), &to.join(entry.file_name())),
            false => drop(std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap()),
        }
    }
}

fn poisoned() -> Poisoned {
    const ZEBRA: usize = 29145;
    const DIM: usize = 16;
    const TABLE: &str = "weights/static.safetensors";
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = root.join("target/json-edge-tests").join(format!("poisoned-{}-{serial}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    copy_dir(&root.join("testdata/tiny-static-bundle"), &dir);
    let mut bytes = std::fs::read(dir.join(TABLE)).unwrap();
    let header = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let row = 8 + header + ZEBRA * DIM * 2;
    for d in 0..DIM {
        // F16 quiet NaN.
        bytes[row + 2 * d..row + 2 * d + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
    }
    std::fs::write(dir.join(TABLE), &bytes).unwrap();
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let entry = manifest["files"].as_array_mut().unwrap().iter_mut().find(|f| f["path"] == TABLE).unwrap();
    entry["sha256"] = json!(turbo::bundle::sha256_hex(&bytes));
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    Poisoned(dir)
}

/// What the call refuses, and a step of it that fails, the route
/// refuses with the call's own message: never a 200 with chunks missing
/// what was asked for.
#[tokio::test]
async fn refusals_and_step_failures_are_the_calls_own() {
    let bundle = poisoned();
    let static_model = ModelConfig { name: Some("static".into()), ..model(&bundle.0, 1) };
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1), static_model], MAX, Serve::default()).await;
    let mut c = analysis(&s).await;
    let grpc = c.analyze_document_progressive(grpc_request("nope", TEXT, OffsetMode::Utf8, (0, 0), true)).await;
    let grpc = grpc.expect_err("an unserved model was served");
    assert_eq!(grpc.code(), Code::NotFound, "{grpc:?}");
    let reply = post(addr, CHUNKS, &json!({ "model": "nope", "text": TEXT })).await;
    assert_eq!(refused_as(&reply), says(404, "invalid_request_error", "TURBO_E_BUNDLE_NOT_FOUND"));
    assert_eq!(reply.error().2, grpc.message());

    // The static model chunks and embeds a clean text.
    let clean = "A horse stands in the field. It eats the grass.";
    let (typed, failures) = progressive(&mut c, grpc_request("static", clean, OffsetMode::Utf8, (0, 0), true)).await;
    assert!(failures.is_empty(), "{failures:?}");
    let chunks = chunks_of(&typed.unwrap());
    let reply = post(addr, CHUNKS, &json!({ "model": "static", "text": clean })).await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(String::from_utf8_lossy(&reply.body), body_of(&chunks, "utf8").replace(NAME, "static"));
    // A text whose chunk vector is not finite fails the vector step,
    // and the stream still completes: the route answers the failure.
    let broken = "A zebra stands in the field. It eats the grass.";
    let (typed, failures) = progressive(&mut c, grpc_request("static", broken, OffsetMode::Utf8, (0, 0), true)).await;
    assert!(typed.is_some(), "the call completes past a failed step");
    let failure = failures.iter().find(|f| f.step_id == "turbo:chunk-vectors").expect("the vector step failed");
    let failure = failure.failure.as_ref().unwrap();
    assert_eq!(failure.turbo_code, turbo_kserve::api::TURBO_E_INTERNAL);
    let reply = post(addr, CHUNKS, &json!({ "model": "static", "text": broken })).await;
    assert_eq!(refused_as(&reply), says(500, "server_error", "TURBO_E_INTERNAL"));
    assert!(reply.error().2.contains(&failure.message), "{:?} is not {:?}", reply.error(), failure.message);
    // Its chunks without vectors are still the call's answer.
    let spans_only =
        post(addr, CHUNKS, &json!({ "model": "static", "text": broken, "return_embeddings": false })).await;
    assert_eq!(spans_only.status, 200, "{}", String::from_utf8_lossy(&spans_only.body));

    for (request, names) in [
        (json!({ "model": "", "text": TEXT }), "`model` must not be blank"),
        (json!({ "model": " \t\u{2003}", "text": TEXT, "return_embeddings": false }), "`model` must not be blank"),
        (json!({ "model": NAME }), "`text` is required"),
        (json!({ "model": NAME, "text": TEXT, "overlap": 8 }), "field `overlap`"),
        (json!({ "model": NAME, "text": TEXT, "offsets": "chars" }), "offsets `chars`"),
        (json!({ "model": NAME, "text": TEXT, "max_tokens": -4 }), "`max_tokens` takes a whole number of tokens"),
    ] {
        let reply = post(addr, CHUNKS, &request).await;
        assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"), "{request}");
        assert!(reply.error().2.contains(names), "{request}: {:?}", reply.error());
    }
    let reply = get(addr, CHUNKS).await;
    assert_eq!((reply.status, reply.header("allow")), (405, Some("POST")));
    for (code, count) in [("OK", 4), ("NOT_FOUND", 2), ("INTERNAL", 1), ("INVALID_ARGUMENT", 6), ("UNIMPLEMENTED", 0)] {
        assert_eq!(counted(&s, ANALYZE_PROGRESSIVE, code), count, "{code}");
    }
    s.stop().await;
}

/// The tokens that open AnalyzeDocumentProgressive over gRPC open the
/// route, and a `grpc-timeout` is the call's deadline.
#[tokio::test]
async fn the_route_is_held_to_the_calls_tokens_and_deadline() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let serve = Serve { auth: Some(auth), ..Serve::default() };
    let (s, _c, addr) = serve_edge(vec![model(&tiny(), 1)], MAX, serve).await;
    let mut c = analysis(&s).await;
    let body = json!({ "model": NAME, "text": TEXT });
    let token = [("authorization", "Bearer read-token")];
    for headers in [&[][..], &[("authorization", "Bearer wrong")][..]] {
        let mut grpc = tonic::Request::new(grpc_request(NAME, TEXT, OffsetMode::Utf8, (0, 0), true));
        for (name, value) in headers {
            grpc.metadata_mut().insert(*name, value.parse().unwrap());
        }
        let grpc = c.analyze_document_progressive(grpc).await.expect_err("no token was needed");
        assert_eq!(grpc.code(), Code::Unauthenticated);
        let reply = post_with(addr, CHUNKS, headers, &body).await;
        assert_eq!(refused_as(&reply), says(401, "authentication_error", "UNAUTHENTICATED"));
        assert_eq!(reply.error().2, grpc.message());
    }
    assert_eq!(post_with(addr, CHUNKS, &token, &body).await.status, 200);

    // With the model's one session held the call waits for it, and is
    // cut at its deadline: DEADLINE_EXCEEDED as a 504.
    let held = s.hold(NAME).unwrap();
    let waiting = [token[0], ("grpc-timeout", "300m")];
    let started = std::time::Instant::now();
    let reply = post_with(addr, CHUNKS, &waiting, &body).await;
    assert_eq!(refused_as(&reply), says(504, "server_error", "DEADLINE_EXCEEDED"));
    assert!(started.elapsed() >= Duration::from_millis(200), "{:?}", started.elapsed());
    drop(held);
    assert_eq!(post_with(addr, CHUNKS, &waiting, &body).await.status, 200);
    assert_eq!(counted(&s, ANALYZE_PROGRESSIVE, "DEADLINE_EXCEEDED"), 1);
    assert_eq!(counted(&s, ANALYZE_PROGRESSIVE, "UNAUTHENTICATED"), 4, "two over gRPC, two over JSON");
    s.stop().await;
}
