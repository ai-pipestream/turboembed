//! Tests of the chunks route's reading and writing (chunks.rs).

use super::*;
use crate::proto::result::{ChunkAnnotation, SpanFragment, TypedAnnotation, TypedDocumentResult, VectorAnnotation};

fn request() -> ChunksRequest {
    ChunksRequest {
        model: "m".into(),
        text: "t".into(),
        max_tokens: 0,
        target_tokens: 0,
        offsets: OffsetMode::Utf8,
        embeddings: true,
        chunk_text: false,
    }
}

#[test]
fn model_name_must_contain_a_non_whitespace_character() {
    for model in ["", " ", r"\t\r\n", r"\u00a0\u2003", "　"] {
        let body = format!(r#"{{"model":"{model}","text":"t"}}"#);
        let bad = parse(body.as_bytes()).unwrap_err();
        assert_eq!(bad.0, "field `model` must not be blank", "{model:?}");
    }
    let parsed = parse(r#"{"model":" café ","text":"t"}"#.as_bytes()).unwrap();
    assert_eq!(parsed.into_grpc().model, " café ");
}

#[test]
fn every_field_is_read() {
    assert_eq!(parse(br#"{"model":"m","text":"t"}"#).unwrap(), request());
    let full = parse(
        br#"{"text":"a \u00e9\n","model":"org/m","max_tokens":128,"target_tokens":96,"offsets":"utf16",
            "return_embeddings":false,"return_text":true}"#,
    )
    .unwrap();
    let want = ChunksRequest {
        model: "org/m".into(),
        text: "a \u{e9}\n".into(),
        max_tokens: 128,
        target_tokens: 96,
        offsets: OffsetMode::Utf16,
        embeddings: false,
        chunk_text: true,
    };
    assert_eq!(full, want);
    let nulls = parse(
        br#"{"model":"m","text":"t","max_tokens":null,"target_tokens":null,"offsets":null,"return_embeddings":null,
            "return_text":null}"#,
    )
    .unwrap();
    assert_eq!(nulls, request());
    for (name, mode) in
        [("utf8", OffsetMode::Utf8), ("utf16", OffsetMode::Utf16), ("code_point", OffsetMode::CodePoint)]
    {
        let body = format!(r#"{{"model":"m","text":"","offsets":"{name}"}}"#);
        assert_eq!(parse(body.as_bytes()).unwrap().offsets, mode);
    }
}

#[test]
fn a_request_the_route_does_not_take_is_refused_by_name() {
    let with = |rest: &str| format!(r#"{{"model":"m","text":"t",{rest}}}"#);
    for (body, says) in [
        (r#"{"text":"t"}"#.to_owned(), "`model` is required"),
        (r#"{"model":"m"}"#.to_owned(), "`text` is required"),
        (r#"{"model":"m","text":["t"]}"#.to_owned(), "`text` takes a string"),
        (r#"{"model":null,"text":"t"}"#.to_owned(), "`model` takes a string"),
        (with(r#""max_tokens":-1"#), "`max_tokens` takes a whole number of tokens, not -1"),
        (with(r#""max_tokens":4294967296"#), "`max_tokens` takes a whole number of tokens, not 4294967296"),
        (with(r#""max_tokens":"64""#), "`max_tokens` takes a whole number of tokens ("),
        (with(r#""target_tokens":1.5"#), "`target_tokens` takes a whole number of tokens ("),
        (with(r#""offsets":"bytes""#), "offsets `bytes` is not \"utf8\", \"utf16\" or \"code_point\""),
        (with(r#""offsets":1"#), "`offsets` takes \"utf8\", \"utf16\" or \"code_point\""),
        (with(r#""return_embeddings":"no""#), "`return_embeddings` takes true or false"),
        (with(r#""return_text":1"#), "`return_text` takes true or false"),
        (with(r#""return_text":true,"return_text":false"#), "`return_text` is given twice"),
        (with(r#""input":"t""#), "field `input` is not one this route takes: model, text, max_tokens"),
        (with(r#""overlap":16"#), "field `overlap` is not one this route takes"),
        (with(r#""steps":null"#), "field `steps` is not one this route takes"),
        (with(r#""text":"again""#), "`text` is given twice"),
        (r#"{"model":"m","text":"t"}{}"#.to_owned(), "text after the JSON value"),
        ("\"t\"".to_owned(), "expected an object"),
    ] {
        let e = parse(body.as_bytes()).expect_err(&body);
        assert!(e.0.contains(says), "{body}: {}", e.0);
    }
}

#[test]
fn the_request_becomes_the_progressive_call_over_the_chunking_steps() {
    let plain = request().into_grpc();
    let mut steps: Vec<String> = STEPS.iter().map(|s| s.to_string()).collect();
    let without = steps.clone();
    steps.push(VECTORS_STEP.into());
    // Nothing else is set: no profile, no budget, every other option the call's default.
    let unset = AnalyzePipelineRequest {
        text: "t".into(),
        model: "m".into(),
        steps,
        offsets: OffsetMode::Utf8 as i32,
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
        ..Default::default()
    };
    assert_eq!(plain, unset);

    let asked = ChunksRequest { max_tokens: 64, offsets: OffsetMode::CodePoint, embeddings: false, ..request() };
    let asked = asked.into_grpc();
    assert_eq!(asked.steps, without);
    assert_eq!(asked.chunk_budget, Some(ChunkBudget { max_tokens: 64, target_tokens: 0, size_weight: 0 }));
    let code_point = OffsetMode::CodePoint as i32;
    assert_eq!(
        (asked.offsets, asked.typed_result),
        (code_point, Some(TypedResultOptions { view: 0, offsets: code_point, chunk_text: false }))
    );
    // `return_text` asks the call's projection for each chunk's text, and changes nothing else.
    let text = ChunksRequest { chunk_text: true, ..request() }.into_grpc();
    let typed_result = Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true });
    assert_eq!(text, AnalyzePipelineRequest { typed_result, ..plain });
    let target = ChunksRequest { target_tokens: 40, ..request() }.into_grpc();
    assert_eq!(target.chunk_budget, Some(ChunkBudget { max_tokens: 0, target_tokens: 40, size_weight: 0 }));
}

fn chunk(start: u32, end: u32, model_tokens: u32, over_budget: bool) -> TypedAnnotation {
    leveled(start, end, model_tokens, over_budget, (0, None))
}

fn leveled(start: u32, end: u32, model_tokens: u32, over_budget: bool, level: (u32, Option<u32>)) -> TypedAnnotation {
    TypedAnnotation {
        spans: vec![SpanFragment { start, end, ..Default::default() }],
        value: Some(Value::Chunk(ChunkAnnotation {
            level: level.0,
            parent_index: level.1,
            model_tokens,
            over_budget,
            cut_reason: "not written".into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn vector(target_index: u32, values: &[f32], empty: bool) -> TypedAnnotation {
    let value = VectorAnnotation { target_index, dim: 2, empty, values: values.to_vec() };
    TypedAnnotation { value: Some(Value::Vector(value)), ..Default::default() }
}

fn typed_layer(id: &str, annotations: Vec<TypedAnnotation>) -> TypedLayer {
    TypedLayer { id: id.into(), status: LayerWireStatus::Ok as i32, annotations, ..Default::default() }
}

fn complete(layers: Vec<TypedLayer>) -> DocumentGraphResponse {
    let typed = TypedDocumentResult { offsets: OffsetMode::Utf16 as i32, layers, ..Default::default() };
    DocumentGraphResponse { typed: Some(typed), ..Default::default() }
}

fn shape(embeddings: bool) -> Shape {
    Shape { model: "a \"m\"".into(), offsets: OffsetMode::Utf16, embeddings, text: false }
}

fn answer() -> DocumentGraphResponse {
    complete(vec![
        typed_layer("turbo:sentences", Vec::new()),
        typed_layer(
            CHUNKS,
            vec![leveled(0, 40, 26, true, (1, None)), leveled(0, 12, 7, false, (0, Some(0))), chunk(40, 40, 2, false)],
        ),
        typed_layer(
            VECTORS,
            vec![vector(0, &[0.5, -0.25], false), vector(1, &[1.0, 0.1], false), vector(2, &[0.0, 0.0], true)],
        ),
    ])
}

#[test]
fn the_answer_is_the_chunks_of_the_typed_projection() {
    assert_eq!(
        render(&answer(), &shape(true)).unwrap(),
        "{\"object\":\"list\",\"model\":\"a \\\"m\\\"\",\"offsets\":\"utf16\",\"data\":[\
         {\"object\":\"chunk\",\"index\":0,\"start\":0,\"end\":40,\"level\":1,\"parent\":null,\
         \"tokens\":26,\"over_budget\":true,\"embedding\":[0.5,-0.25]},\
         {\"object\":\"chunk\",\"index\":1,\"start\":0,\"end\":12,\"level\":0,\"parent\":0,\
         \"tokens\":7,\"over_budget\":false,\"embedding\":[1,0.1]},\
         {\"object\":\"chunk\",\"index\":2,\"start\":40,\"end\":40,\"level\":0,\"parent\":null,\
         \"tokens\":2,\"over_budget\":false,\"embedding\":null}]}"
    );
    // Without embeddings the vector layer is neither needed nor read.
    let spans_only = complete(vec![typed_layer(CHUNKS, vec![chunk(3, 9, 4, false)])]);
    assert_eq!(
        render(&spans_only, &shape(false)).unwrap(),
        "{\"object\":\"list\",\"model\":\"a \\\"m\\\"\",\"offsets\":\"utf16\",\"data\":[\
         {\"object\":\"chunk\",\"index\":0,\"start\":3,\"end\":9,\"level\":0,\"parent\":null,\
         \"tokens\":4,\"over_budget\":false}]}"
    );
    // Asked for, each row has the call's text of its chunk, written as a
    // JSON string, before its vector; a chunk of no text has "".
    let mut texts = answer();
    let named = ["a \"Caf\u{e9}\"\n\u{1F680}", "", ""];
    for (annotation, name) in texts.typed.as_mut().unwrap().layers[1].annotations.iter_mut().zip(named) {
        let Some(Value::Chunk(chunk)) = &mut annotation.value else { unreachable!() };
        chunk.text = name.into();
    }
    texts.typed.as_mut().unwrap().layers[1].annotations[1].spans[0].end = 0;
    assert_eq!(
        render(&texts, &Shape { text: true, ..shape(true) }).unwrap(),
        "{\"object\":\"list\",\"model\":\"a \\\"m\\\"\",\"offsets\":\"utf16\",\"data\":[\
         {\"object\":\"chunk\",\"index\":0,\"start\":0,\"end\":40,\"level\":1,\"parent\":null,\
         \"tokens\":26,\"over_budget\":true,\"text\":\"a \\\"Caf\u{e9}\\\"\\n\u{1F680}\",\"embedding\":[0.5,-0.25]},\
         {\"object\":\"chunk\",\"index\":1,\"start\":0,\"end\":0,\"level\":0,\"parent\":0,\
         \"tokens\":7,\"over_budget\":false,\"text\":\"\",\"embedding\":[1,0.1]},\
         {\"object\":\"chunk\",\"index\":2,\"start\":40,\"end\":40,\"level\":0,\"parent\":null,\
         \"tokens\":2,\"over_budget\":false,\"text\":\"\",\"embedding\":null}]}"
    );
    let empty = complete(vec![typed_layer(CHUNKS, Vec::new()), typed_layer(VECTORS, Vec::new())]);
    assert_eq!(
        render(&empty, &shape(true)).unwrap(),
        r#"{"object":"list","model":"a \"m\"","offsets":"utf16","data":[]}"#
    );
}

#[test]
fn an_answer_the_route_cannot_write_is_an_internal_error() {
    let mut cases: Vec<(DocumentGraphResponse, bool, &str)> = vec![
        (DocumentGraphResponse::default(), true, "it has no typed projection"),
        (complete(Vec::new()), false, "it has no turbo:chunks layer"),
        (complete(vec![typed_layer(CHUNKS, Vec::new())]), true, "it has no turbo:embeddings<turbo:chunks> layer"),
    ];
    // A layer that is not the default instance, or not OK, is not read.
    let mut named = answer();
    named.typed.as_mut().unwrap().layers[1].instance = "other".into();
    cases.push((named, true, "it has no turbo:chunks layer"));
    let mut failed = answer();
    failed.typed.as_mut().unwrap().layers[2].status = LayerWireStatus::Failed as i32;
    cases.push((failed, true, "its turbo:embeddings<turbo:chunks> layer has status 3"));
    let mut other_offsets = answer();
    other_offsets.typed.as_mut().unwrap().offsets = OffsetMode::Utf8 as i32;
    cases.push((other_offsets, true, "its projection is not the one asked for"));
    let mut other_view = answer();
    other_view.typed.as_mut().unwrap().view = 1;
    cases.push((other_view, true, "its projection is not the one asked for"));
    let layers = |chunks, vectors| complete(vec![typed_layer(CHUNKS, chunks), typed_layer(VECTORS, vectors)]);
    let one = || vec![chunk(0, 4, 3, false)];
    cases.push((layers(one(), Vec::new()), true, "1 chunks and 0 vectors"));
    cases.push((layers(one(), vec![vector(1, &[0.5, 0.5], false)]), true, "the vector of chunk 0 is not its own"));
    cases.push((layers(one(), vec![vector(0, &[0.5], false)]), true, "the vector of chunk 0 is not its own"));
    cases.push((layers(one(), vec![vector(0, &[0.5, f32::NAN], false)]), true, "holds a value JSON has no number for"));
    cases.push((layers(one(), one()), true, "chunk 0 has no vector entry"));
    cases.push((layers(vec![vector(0, &[0.5, 0.5], false)], Vec::new()), false, "chunk 0 is not one span"));
    let mut split = chunk(0, 4, 3, false);
    split.spans.push(SpanFragment { start: 6, end: 9, ..Default::default() });
    cases.push((layers(vec![split], Vec::new()), false, "chunk 0 is not one span"));
    let mut cases: Vec<_> = cases.into_iter().map(|(resp, embeddings, says)| (resp, shape(embeddings), says)).collect();
    // A chunk of some text the call answered no text for, when asked.
    cases.push((layers(one(), Vec::new()), Shape { text: true, ..shape(false) }, "chunk 0 has no text"));
    for (resp, shape, says) in cases {
        let refusal = render(&resp, &shape).unwrap_err();
        assert_eq!((refusal.http.as_u16(), refusal.grpc), (500, tonic::Code::Internal));
        assert!(format!("{refusal:?}").contains(says), "{says}: {refusal:?}");
    }
}
