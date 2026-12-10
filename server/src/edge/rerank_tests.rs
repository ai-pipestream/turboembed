//! Tests of the rerank route's reading and writing (rerank.rs).

use super::*;
use crate::proto::result::{RerankedCandidateProto, SemanticHighlightSpanProto};

fn request(documents: &[&str]) -> RerankRequest {
    RerankRequest {
        model: "m".into(),
        query: "q".into(),
        documents: documents.iter().map(|d| d.to_string()).collect(),
        top_n: 0,
        return_documents: false,
        spans: None,
    }
}

#[test]
fn every_document_form_and_field_is_read() {
    assert_eq!(parse(br#"{"model":"m","query":"q","documents":["a","b"]}"#).unwrap(), request(&["a", "b"]));
    let full = parse(
        br#"{"documents":[{"text":"a \u00e9"},"b",{"text":""}],"query":"q","model":"m","top_n":2,
            "return_documents":true,"relevant_spans":{"mode":"enabled","threshold":0.3,"max_spans":10}}"#,
    )
    .unwrap();
    let want = RerankRequest {
        top_n: 2,
        return_documents: true,
        spans: Some(Spans { max_spans: 10, threshold: Some(0.3) }),
        ..request(&["a \u{e9}", "b", ""])
    };
    assert_eq!(full, want);
    // `null` is the field left out, for the fields the route takes and
    // for the ones of the same wire formats it has no option for.
    let nulls = parse(
        br#"{"model":"m","query":"q","documents":[],"top_n":null,"return_documents":null,"relevant_spans":null,
            "max_tokens_per_doc":null,"max_chunks_per_doc":null,"rank_fields":null,"priority":null}"#,
    )
    .unwrap();
    assert_eq!(nulls, request(&[]));
    let spans = |json: &str| {
        let body = format!(r#"{{"model":"m","query":"q","documents":["a"],"relevant_spans":{json}}}"#);
        parse(body.as_bytes()).map(|r| r.spans)
    };
    assert_eq!(spans(r#"{"mode":"enabled"}"#), Ok(Some(Spans { max_spans: 0, threshold: None })));
    assert_eq!(spans(r#"{"mode":"enabled","max_spans":null,"threshold":null}"#).unwrap().unwrap().max_spans, 0);
    assert_eq!(spans(r#"{"mode":"enabled","threshold":-1e-2}"#).unwrap().unwrap().threshold, Some(-0.01));
    // Disabled asks for none, whatever else it carries.
    assert_eq!(spans(r#"{"mode":"disabled","max_spans":3}"#), Ok(None));
    assert_eq!(parse(br#"{"model":"m","query":"q","documents":["a"],"top_n":0}"#).unwrap().top_n, 0);
    assert_eq!(parse(br#"{"model":"m","query":"q","documents":["a"],"top_n":4294967295}"#).unwrap().top_n, u32::MAX);
}

#[test]
fn a_request_the_route_does_not_take_is_refused_by_name() {
    let with = |rest: &str| format!(r#"{{"model":"m","query":"q","documents":["a"],{rest}}}"#);
    for (body, says) in [
        (r#"{"query":"q","documents":["a"]}"#.to_owned(), "`model` is required"),
        (r#"{"model":"m","documents":["a"]}"#.to_owned(), "`query` is required"),
        (r#"{"model":"m","query":"q"}"#.to_owned(), "`documents` is required"),
        (r#"{"model":"m","query":7,"documents":["a"]}"#.to_owned(), "`query` takes a string"),
        (r#"{"model":"m","query":"q","documents":"a"}"#.to_owned(), "`documents` takes an array of strings or"),
        (r#"{"model":"m","query":"q","documents":[1]}"#.to_owned(), "`documents` takes an array of strings or"),
        (r#"{"model":"m","query":"q","documents":[["a"]]}"#.to_owned(), "`documents` takes an array of strings or"),
        (r#"{"model":"m","query":"q","documents":["a",{}]}"#.to_owned(), "document 1 has no `text`"),
        (r#"{"model":"m","query":"q","documents":[{"text":7}]}"#.to_owned(), "`documents` takes an array"),
        (
            r#"{"model":"m","query":"q","documents":[{"text":"a","title":"t"}]}"#.to_owned(),
            "document 0 has a field `title`; a document is its `text`",
        ),
        (r#"{"model":"m","query":"q","documents":[{"image":"x"}]}"#.to_owned(), "document 0 has a field `image`"),
        (with(r#""top_n":-1"#), "`top_n` takes a whole number, 0 or more, not -1"),
        (with(r#""top_n":4294967296"#), "`top_n` takes a whole number, 0 or more, not 4294967296"),
        (with(r#""top_n":1.5"#), "`top_n` takes a whole number, 0 or more ("),
        (with(r#""top_n":"3""#), "`top_n` takes a whole number"),
        (with(r#""return_documents":"yes""#), "`return_documents` takes true or false"),
        (with(r#""return_documents":1"#), "`return_documents` takes true or false"),
        (with(r#""relevant_spans":true"#), "`relevant_spans` takes an object with a `mode`"),
        (with(r#""relevant_spans":"enabled""#), "`relevant_spans` takes an object with a `mode`"),
        (with(r#""relevant_spans":{}"#), "`relevant_spans.mode` is required"),
        (with(r#""relevant_spans":{"max_spans":2}"#), "`relevant_spans.mode` is required"),
        (with(r#""relevant_spans":{"mode":"on"}"#), "relevant_spans.mode `on` is not \"enabled\" or \"disabled\""),
        (with(r#""relevant_spans":{"mode":true}"#), "`relevant_spans.mode` takes \"enabled\" or \"disabled\""),
        (
            with(r#""relevant_spans":{"mode":"enabled","max_spans":0}"#),
            "`relevant_spans.max_spans` takes a whole number, 1 or more, not 0",
        ),
        (with(r#""relevant_spans":{"mode":"enabled","threshold":"0.3"}"#), "`relevant_spans.threshold` takes a number"),
        (with(r#""relevant_spans":{"mode":"enabled","threshold":1e999}"#), "`relevant_spans.threshold` takes a number"),
        (with(r#""relevant_spans":{"mode":"enabled","unit":"tokens"}"#), "field `relevant_spans.unit` is not one"),
        (with(r#""max_tokens_per_doc":512"#), "field `max_tokens_per_doc` is not one this route takes"),
        (with(r#""rank_fields":["title"]"#), "field `rank_fields` is not one this route takes"),
        (with(r#""return_highlights":true"#), "field `return_highlights` is not one this route takes: model, query"),
        (with(r#""input_type":null"#), "field `input_type` is not one this route takes"),
        (with(r#""model":"n""#), "`model` is given twice"),
        (r#"{"model":"m","query":"q","documents":["a"]} x"#.to_owned(), "text after the JSON value"),
        ("[]".to_owned(), "expected an object"),
    ] {
        let e = parse(body.as_bytes()).expect_err(&body);
        assert!(e.0.contains(says), "{body}: {}", e.0);
    }
}

#[test]
fn the_request_becomes_the_rerank_and_highlight_call() {
    let plain = request(&["first", "second"]).into_grpc();
    let texts: Vec<&str> = plain.candidates.iter().map(|c| c.text.as_str()).collect();
    assert_eq!((plain.query.as_str(), plain.rerank_model.as_str(), texts), ("q", "m", vec!["first", "second"]));
    assert_eq!(plain.highlight_mode, RerankHighlightMode::None as i32);
    assert_eq!((plain.top_n, plain.highlight_min_score, plain.max_snippets_per_candidate), (0, None, 0));
    // Nothing else is set: every other option is the call's default.
    let unset = RerankAndHighlightRequest {
        query: plain.query.clone(),
        rerank_model: plain.rerank_model.clone(),
        candidates: plain.candidates.clone(),
        offsets: OffsetMode::CodePoint as i32,
        highlight_mode: RerankHighlightMode::None as i32,
        highlight_top_k: 2,
        ..Default::default()
    };
    assert_eq!(plain, unset);
    assert!(plain.candidates.iter().all(|c| c.doc_id.is_empty() && c.parent_offset == 0));

    let spans = Some(Spans { max_spans: 3, threshold: Some(0.25) });
    let asked = RerankRequest { top_n: 2, spans, ..request(&["a", "b", "c"]) }.into_grpc();
    assert_eq!(asked.highlight_mode, RerankHighlightMode::Auto as i32);
    assert_eq!(asked.offsets, OffsetMode::CodePoint as i32);
    // Every result answered gets its spans, not the call's default first ten.
    assert_eq!((asked.top_n, asked.highlight_top_k), (2, 3));
    assert_eq!((asked.max_snippets_per_candidate, asked.highlight_min_score), (3, Some(0.25)));
}

fn result(input_index: u32, calibrated_probability: f64, spans: &[(u32, u32, f64)]) -> RerankedCandidateProto {
    RerankedCandidateProto {
        input_index,
        calibrated_probability,
        raw_logit: 9.0,
        highlights: spans
            .iter()
            .map(|&(span_start, span_end, score)| SemanticHighlightSpanProto {
                span_start,
                span_end,
                score,
                surface: "not written".into(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

fn shape(documents: Option<&[&str]>, spans: bool) -> Shape {
    Shape { model: "a \"m\"".into(), documents: documents.map(|d| d.iter().map(|t| t.to_string()).collect()), spans }
}

#[test]
fn the_answer_is_the_calls_results_in_the_calls_order() {
    let resp = RerankAndHighlightResponse {
        results: vec![result(2, 0.875, &[(0, 5, 0.5), (7, 9, 0.25)]), result(0, 0.1, &[])],
        ..Default::default()
    };
    const NO_TOKENS: &str = r#""meta":{"tokens":{"input_tokens":0}},"usage":{"total_tokens":0}}"#;
    assert_eq!(
        render(&resp, &shape(None, false)).unwrap(),
        r#"{"model":"a \"m\"","results":[{"index":2,"relevance_score":0.875},{"index":0,"relevance_score":0.1}],"#
            .to_owned()
            + NO_TOKENS
    );
    assert_eq!(
        render(&resp, &shape(Some(&["zero\n", "one", "two"]), true)).unwrap(),
        "{\"model\":\"a \\\"m\\\"\",\"results\":[\
         {\"index\":2,\"relevance_score\":0.875,\"document\":{\"text\":\"two\"},\
         \"relevant_spans\":[{\"start\":0,\"end\":5,\"score\":0.5},{\"start\":7,\"end\":9,\"score\":0.25}]},\
         {\"index\":0,\"relevance_score\":0.1,\"document\":{\"text\":\"zero\\n\"},\"relevant_spans\":[]}],"
            .to_owned()
            + NO_TOKENS
    );
    let none = RerankAndHighlightResponse::default();
    assert_eq!(
        render(&none, &shape(Some(&[]), true)).unwrap(),
        r#"{"model":"a \"m\"","results":[],"#.to_owned() + NO_TOKENS
    );
}

/// The call's rerank_input_tokens is the answer's token count, written
/// as it is in Cohere's spelling and in Jina's, the largest included
/// (#3693).
#[test]
fn the_calls_token_count_is_written_in_both_spellings() {
    let head = r#"{"model":"a \"m\"","results":[{"index":0,"relevance_score":0.5}],"#;
    for tokens in [1, 65, u64::MAX] {
        let resp = RerankAndHighlightResponse {
            results: vec![result(0, 0.5, &[])],
            rerank_input_tokens: tokens,
            ..Default::default()
        };
        let usage = format!(r#""meta":{{"tokens":{{"input_tokens":{tokens}}}}},"usage":{{"total_tokens":{tokens}}}}}"#);
        assert_eq!(render(&resp, &shape(None, false)).unwrap(), format!("{head}{usage}"));
    }
}

#[test]
fn an_answer_the_route_cannot_write_is_an_internal_error() {
    let of = |results| RerankAndHighlightResponse { results, ..Default::default() };
    for (resp, shape, says) in [
        (of(vec![result(0, f64::NAN, &[])]), shape(None, false), "result 0 has a score JSON has no number for"),
        (of(vec![result(0, 0.5, &[(0, 1, f64::INFINITY)])]), shape(None, true), "result 0 has a span score"),
        (
            of(vec![result(0, 0.5, &[]), result(3, 0.4, &[])]),
            shape(Some(&["a", "b"]), false),
            "result 1 names document 3",
        ),
    ] {
        let refusal = render(&resp, &shape).unwrap_err();
        assert_eq!((refusal.http.as_u16(), refusal.grpc), (500, tonic::Code::Internal));
        assert!(format!("{refusal:?}").contains(says), "{refusal:?}");
    }
}
