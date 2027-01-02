//! `POST /v1/rerank` is RerankAndHighlight: the same results in the same
//! order with the same scores and spans, for every field the route
//! takes, and the call's own refusals, tokens, deadlines and counts.

use std::net::SocketAddr;
use std::time::Duration;

use serde_json::{Value, json};
use turbo_kserve::AuthConfig;
use turbo_kserve::proto::result::{
    OffsetMode, RerankAndHighlightRequest, RerankAndHighlightResponse, RerankCandidateInputProto, RerankHighlightMode,
};

use crate::json_edge::common::{Analysis, BundleDir, make_rerank_bundle};
use crate::json_edge::guards::{counted, refused_as, says};
use crate::json_edge::http::{call, get, post, post_with};
use crate::json_edge::kserve::*;
use crate::json_edge::{RERANK, analysis, serve_edge};

const RERANK_AND_HIGHLIGHT: &str = "turbo.result.v1.AnalysisService/RerankAndHighlight";

const QUERY: &str = "password reset \u{1F680} settings";

/// Documents with text outside ASCII and outside the BMP, so a span's
/// code point offsets differ from its byte and UTF-16 offsets.
const DOCUMENTS: [&str; 4] = [
    "Caf\u{e9} menu note. To reset a password, open Settings \u{1F680} now! Footer line.",
    "Unrelated gardening tips for spring tomatoes. Water plants daily.",
    "Billing overview \u{1F680}. Password recovery lives under Security Settings.",
    "A short one.",
];

/// A server with a rerank model named `rerank` and the tiny embedding
/// model, the edge on, and the analysis client.
async fn serve_rerank(serve: Serve) -> (Server, Analysis, SocketAddr, BundleDir) {
    let bundle = make_rerank_bundle("PAIR_BERT");
    let rerank = ModelConfig { name: Some("rerank".into()), ..model(&bundle.0, 1) };
    let (s, _c, addr) = serve_edge(vec![rerank, model(&tiny(), 1)], MAX, serve).await;
    let c = analysis(&s).await;
    (s, c, addr, bundle)
}

/// The RerankAndHighlight request the route's page says a JSON request
/// is: every document a candidate, code point offsets, and highlights
/// of every answered result only when spans are asked for.
fn grpc_request(documents: &[&str], top_n: u32, spans: Option<(u32, Option<f64>)>) -> RerankAndHighlightRequest {
    RerankAndHighlightRequest {
        query: QUERY.into(),
        rerank_model: "rerank".into(),
        candidates: documents
            .iter()
            .map(|d| RerankCandidateInputProto { text: d.to_string(), ..Default::default() })
            .collect(),
        offsets: OffsetMode::CodePoint as i32,
        highlight_mode: if spans.is_some() { RerankHighlightMode::Auto } else { RerankHighlightMode::None } as i32,
        highlight_top_k: documents.len() as u32,
        max_snippets_per_candidate: spans.map_or(0, |s| s.0),
        top_n,
        highlight_min_score: spans.and_then(|s| s.1),
        ..Default::default()
    }
}

/// The body the route answers for `grpc`: its results in its order, each
/// number the shortest decimal that reads back as the call's float64,
/// then its `rerank_input_tokens` in Cohere's `meta` and Jina's `usage`.
fn body_of(grpc: &RerankAndHighlightResponse, documents: Option<&[&str]>, spans: bool) -> String {
    let results: Vec<String> = grpc
        .results
        .iter()
        .map(|r| {
            let mut out = format!("{{\"index\":{},\"relevance_score\":{}", r.input_index, r.calibrated_probability);
            if let Some(documents) = documents {
                out += &format!(",\"document\":{}", json!({ "text": documents[r.input_index as usize] }));
            }
            if spans {
                let each: Vec<String> = r
                    .highlights
                    .iter()
                    .map(|h| format!("{{\"start\":{},\"end\":{},\"score\":{}}}", h.span_start, h.span_end, h.score))
                    .collect();
                out += &format!(",\"relevant_spans\":[{}]", each.join(","));
            }
            out + "}"
        })
        .collect();
    let tokens = grpc.rerank_input_tokens;
    let meta = format!("\"meta\":{{\"tokens\":{{\"input_tokens\":{tokens}}}}}");
    let usage = format!("\"usage\":{{\"total_tokens\":{tokens}}}");
    format!("{{\"model\":\"rerank\",\"results\":[{}],{meta},{usage}}}", results.join(","))
}

async fn rerank(c: &mut Analysis, request: RerankAndHighlightRequest) -> RerankAndHighlightResponse {
    c.rerank_and_highlight(request).await.unwrap().into_inner()
}

/// Posts `request` and holds the answer's bytes to `want`.
async fn answers(addr: SocketAddr, request: Value, want: &str) -> Value {
    let reply = post(addr, RERANK, &request).await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(String::from_utf8_lossy(&reply.body), want, "{request}");
    reply.json()
}

#[tokio::test]
async fn the_results_are_the_rerank_and_highlight_answer() {
    let (s, mut c, addr, _bundle) = serve_rerank(Serve::default()).await;
    let all = rerank(&mut c, grpc_request(&DOCUMENTS, 0, None)).await;
    // The call's own order: best first, each score a probability.
    assert_eq!(all.results.len(), DOCUMENTS.len());
    assert!(all.results.windows(2).all(|w| w[0].calibrated_probability >= w[1].calibrated_probability));
    assert!(all.results.iter().all(|r| (0.0..=1.0).contains(&r.calibrated_probability)));
    assert!(all.results.iter().enumerate().any(|(k, r)| r.input_index as usize != k), "the order is not the input's");

    let request = json!({ "model": "rerank", "query": QUERY, "documents": DOCUMENTS });
    let answer = answers(addr, request.clone(), &body_of(&all, None, false)).await;
    assert_eq!(answer["results"][0].as_object().unwrap().len(), 2, "{answer}");
    // A document as an object is its text.
    let objects: Vec<Value> = DOCUMENTS.iter().map(|d| json!({ "text": d })).collect();
    answers(addr, json!({ "model": "rerank", "query": QUERY, "documents": objects }), &body_of(&all, None, false))
        .await;
    // `return_documents` gives each result the request's own document back.
    let mut with_documents = request.clone();
    with_documents["return_documents"] = json!(true);
    let answer = answers(addr, with_documents, &body_of(&all, Some(&DOCUMENTS), false)).await;
    for result in answer["results"].as_array().unwrap() {
        assert_eq!(result["document"]["text"], DOCUMENTS[result["index"].as_u64().unwrap() as usize]);
    }

    // `top_n` is the call's `top_n`: the best results, not a cut made here.
    for top_n in [1u32, 2, 4, 9] {
        let top = rerank(&mut c, grpc_request(&DOCUMENTS, top_n, None)).await;
        let kept = (top_n as usize).min(DOCUMENTS.len());
        assert_eq!(top.results, all.results[..kept], "top_n {top_n}");
        let mut asked = request.clone();
        asked["top_n"] = json!(top_n);
        answers(addr, asked, &body_of(&top, None, false)).await;
    }
    // No documents is the call's empty answer.
    let none = rerank(&mut c, grpc_request(&[], 0, None)).await;
    assert!(none.results.is_empty());
    let empty = json!({ "model": "rerank", "query": QUERY, "documents": [] });
    assert_eq!(none.rerank_input_tokens, 0);
    let answer = answers(addr, empty, &body_of(&none, None, false)).await;
    assert_eq!((&answer["meta"]["tokens"]["input_tokens"], &answer["usage"]["total_tokens"]), (&json!(0), &json!(0)));
    assert_eq!(counted(&s, RERANK_AND_HIGHLIGHT, "OK"), 14, "seven over gRPC, seven over JSON");
    s.stop().await;
}

/// `meta.tokens.input_tokens` and `usage.total_tokens` are the call's
/// `rerank_input_tokens` (#3693): every window the rerank model ran for
/// every document, counted alike whatever `top_n` and `relevant_spans`
/// ask, so a document longer than the window counts each of its windows.
#[tokio::test]
async fn usage_is_the_calls_token_count() {
    let (s, mut c, addr, bundle) = serve_rerank(Serve::default()).await;
    let long = "passage ".repeat(45);
    let documents = [DOCUMENTS[3], long.as_str()];
    // The bundle's own budgets, as the route sends none: the query kept
    // to 8 tokens, 32 to a window.
    let tokenizer = turbo::tokenizer::Tokenizer::load(&turbo::bundle::Bundle::open(&bundle.0).unwrap()).unwrap();
    let windows: Vec<Vec<u64>> = documents
        .iter()
        .map(|d| tokenizer.encode_pair(QUERY, d, 0, 0, 0).unwrap().iter().map(|w| w.ids.len() as u64).collect())
        .collect();
    assert_eq!((windows[0].len(), windows[1].len()), (1, 2), "{windows:?}");
    let want: u64 = windows.iter().flatten().sum();
    for (top_n, spans) in [(0, None), (1, None), (0, Some((0, None)))] {
        let grpc = rerank(&mut c, grpc_request(&documents, top_n, spans)).await;
        assert_eq!(grpc.rerank_input_tokens, want, "top_n {top_n}, spans {spans:?}");
        let mut request = json!({ "model": "rerank", "query": QUERY, "documents": documents, "top_n": top_n });
        if spans.is_some() {
            request["relevant_spans"] = json!({ "mode": "enabled" });
        }
        let answer = answers(addr, request, &body_of(&grpc, None, spans.is_some())).await;
        assert_eq!(answer["meta"], json!({ "tokens": { "input_tokens": want } }));
        assert_eq!(answer["usage"], json!({ "total_tokens": want }));
    }
    s.stop().await;
}

/// The code points `start..end` of `text`.
fn code_points(text: &str, start: u64, end: u64) -> String {
    text.chars().skip(start as usize).take((end - start) as usize).collect()
}

#[tokio::test]
async fn relevant_spans_are_the_calls_highlights_in_code_points() {
    let (s, mut c, addr, _bundle) = serve_rerank(Serve::default()).await;
    let request = json!({ "model": "rerank", "query": QUERY, "documents": DOCUMENTS });
    let asking = |spans: Value| {
        let mut asked = request.clone();
        asked["relevant_spans"] = spans;
        asked
    };
    let grpc = rerank(&mut c, grpc_request(&DOCUMENTS, 0, Some((0, None)))).await;
    let spans: Vec<f64> = grpc.results.iter().flat_map(|r| r.highlights.iter().map(|h| h.score)).collect();
    assert!(spans.len() >= 3, "the call highlights the documents: {grpc:?}");
    let answer = answers(addr, asking(json!({ "mode": "enabled" })), &body_of(&grpc, None, true)).await;
    // Each span is the code points of its document the call names.
    for (result, of) in answer["results"].as_array().unwrap().iter().zip(&grpc.results) {
        let document = DOCUMENTS[result["index"].as_u64().unwrap() as usize];
        assert_eq!(result["relevant_spans"].as_array().unwrap().len(), of.highlights.len());
        for (span, h) in result["relevant_spans"].as_array().unwrap().iter().zip(&of.highlights) {
            let text = code_points(document, span["start"].as_u64().unwrap(), span["end"].as_u64().unwrap());
            assert_eq!(text, h.surface, "{span} of {document:?}");
            assert_eq!(span.as_object().unwrap().len(), 3);
        }
    }
    let first = &grpc.results.iter().find(|r| r.input_index == 0).unwrap().highlights[0];
    assert!(first.span_start > 4, "a span past the first non-ASCII character: {first:?}");

    // `max_spans` is the call's `max_snippets_per_candidate`.
    for max_spans in [1u32, 3] {
        let grpc = rerank(&mut c, grpc_request(&DOCUMENTS, 0, Some((max_spans, None)))).await;
        assert!(grpc.results.iter().all(|r| r.highlights.len() <= max_spans as usize));
        let asked = asking(json!({ "mode": "enabled", "max_spans": max_spans }));
        answers(addr, asked, &body_of(&grpc, None, true)).await;
    }
    // `threshold` is the call's `highlight_min_score`: a floor between
    // the scores leaves out the spans under it, there and here.
    let (least, most) = spans.iter().fold((f64::MAX, f64::MIN), |(lo, hi), s| (lo.min(*s), hi.max(*s)));
    assert!(least < most, "{spans:?}");
    let floor = (least + most) / 2.0;
    let floored = rerank(&mut c, grpc_request(&DOCUMENTS, 0, Some((0, Some(floor))))).await;
    let kept: Vec<f64> = floored.results.iter().flat_map(|r| r.highlights.iter().map(|h| h.score)).collect();
    let want: Vec<f64> = spans.iter().copied().filter(|s| *s >= floor).collect();
    assert_eq!(kept, want);
    assert!(!kept.is_empty() && kept.len() < spans.len(), "{kept:?} of {spans:?}");
    answers(addr, asking(json!({ "mode": "enabled", "threshold": floor })), &body_of(&floored, None, true)).await;
    // With `top_n`, only the answered results are highlighted.
    let top = rerank(&mut c, grpc_request(&DOCUMENTS, 2, Some((0, None)))).await;
    assert_eq!(top.results, grpc.results[..2]);
    let mut asked = asking(json!({ "mode": "enabled" }));
    asked["top_n"] = json!(2);
    asked["return_documents"] = json!(true);
    answers(addr, asked, &body_of(&top, Some(&DOCUMENTS), true)).await;
    // Disabled is spans not asked for: no `relevant_spans` in the answer.
    let plain = rerank(&mut c, grpc_request(&DOCUMENTS, 0, None)).await;
    answers(addr, asking(json!({ "mode": "disabled" })), &body_of(&plain, None, false)).await;
    s.stop().await;
}

/// What the call refuses, the route refuses with the call's own message
/// under the HTTP status the page gives its status.
#[tokio::test]
async fn refusals_are_the_calls_own() {
    let (s, mut c, addr, _bundle) = serve_rerank(Serve::default()).await;
    let named = |model: &str| RerankAndHighlightRequest { rerank_model: model.into(), ..grpc_request(&["a"], 0, None) };
    let body = |model: &str| json!({ "model": model, "query": QUERY, "documents": ["a"] });
    for (model, code, says_as) in [
        ("nope", Code::NotFound, says(404, "invalid_request_error", "TURBO_E_BUNDLE_NOT_FOUND")),
        // An embedding model is not a reranker: gRPC's UNIMPLEMENTED, which no retry mends.
        (NAME, Code::Unimplemented, says(400, "invalid_request_error", "TURBO_E_UNSUPPORTED_OPTION")),
        ("", Code::InvalidArgument, says(400, "invalid_request_error", "TURBO_E_INVALID_ARGUMENT")),
    ] {
        let grpc = c.rerank_and_highlight(named(model)).await.unwrap_err();
        assert_eq!(grpc.code(), code, "{model}: {grpc:?}");
        let reply = post(addr, RERANK, &body(model)).await;
        assert_eq!(refused_as(&reply), says_as, "{model}");
        assert_eq!(reply.error().2, grpc.message());
    }
    // A floor that is not a number of the call's is refused before it is made.
    let mut odd = named("rerank");
    odd.highlight_min_score = Some(f64::NAN);
    let grpc = c.rerank_and_highlight(odd).await.unwrap_err();
    assert_eq!(grpc.code(), Code::InvalidArgument);
    assert!(grpc.message().contains("highlight_min_score must be finite"), "{grpc:?}");
    for (request, names) in [
        (json!({ "model": "rerank", "query": QUERY }), "`documents` is required"),
        (
            json!({ "model": "rerank", "query": QUERY, "documents": ["a"], "max_tokens_per_doc": 64 }),
            "`max_tokens_per_doc`",
        ),
        (
            json!({ "model": "rerank", "query": QUERY, "documents": [{ "title": "a" }] }),
            "document 0 has a field `title`",
        ),
        (
            json!({ "model": "rerank", "query": QUERY, "documents": ["a"], "relevant_spans": {} }),
            "`relevant_spans.mode`",
        ),
    ] {
        let reply = post(addr, RERANK, &request).await;
        assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"), "{request}");
        assert!(reply.error().2.contains(names), "{request}: {:?}", reply.error());
    }
    let reply = get(addr, RERANK).await;
    assert_eq!((reply.status, reply.header("allow")), (405, Some("POST")));
    assert_eq!(call(addr, "POST", RERANK, &[], Some(body("rerank").to_string().as_bytes())).await.status, 415);
    assert_eq!(get(addr, "/v1/rerank/").await.status, 404);
    s.stop().await;
}

/// The tokens that open RerankAndHighlight over gRPC open the route, a
/// `grpc-timeout` is the call's deadline, and a request is counted as
/// the call it made.
#[tokio::test]
async fn the_route_is_held_to_the_calls_tokens_and_deadline() {
    let auth = AuthConfig::from_tokens(["read-token"], ["admin-token"]).unwrap();
    let (s, mut c, addr, _bundle) = serve_rerank(Serve { auth: Some(auth), ..Serve::default() }).await;
    let body = json!({ "model": "rerank", "query": QUERY, "documents": DOCUMENTS });
    let token = [("authorization", "Bearer read-token")];
    for headers in [&[][..], &[("authorization", "Bearer wrong")][..]] {
        let mut grpc = tonic::Request::new(grpc_request(&DOCUMENTS, 0, None));
        for (name, value) in headers {
            grpc.metadata_mut().insert(*name, value.parse().unwrap());
        }
        let grpc = c.rerank_and_highlight(grpc).await.unwrap_err();
        assert_eq!(grpc.code(), Code::Unauthenticated);
        let reply = post_with(addr, RERANK, headers, &body).await;
        assert_eq!(refused_as(&reply), says(401, "authentication_error", "UNAUTHENTICATED"));
        assert_eq!(reply.error().2, grpc.message());
    }
    assert_eq!(post_with(addr, RERANK, &token, &body).await.status, 200);

    // With the model's one session held the call waits in its lane, and
    // is cut at its deadline: DEADLINE_EXCEEDED as a 504.
    let held = s.hold("rerank").unwrap();
    let waiting = [token[0], ("grpc-timeout", "200m")];
    let started = std::time::Instant::now();
    let reply = post_with(addr, RERANK, &waiting, &body).await;
    assert_eq!(refused_as(&reply), says(504, "server_error", "DEADLINE_EXCEEDED"));
    assert!(started.elapsed() >= Duration::from_millis(150), "{:?}", started.elapsed());
    drop(held);
    assert_eq!(post_with(addr, RERANK, &waiting, &body).await.status, 200);
    let reply = post_with(addr, RERANK, &[token[0], ("grpc-timeout", "soon")], &body).await;
    assert_eq!(refused_as(&reply), says(400, "invalid_request_error", "INVALID_ARGUMENT"));
    for (code, count) in [("OK", 2), ("UNAUTHENTICATED", 4), ("DEADLINE_EXCEEDED", 1), ("INVALID_ARGUMENT", 1)] {
        assert_eq!(counted(&s, RERANK_AND_HIGHLIGHT, code), count, "{code}");
    }
    assert_eq!(s.priority_queue_depths("rerank").unwrap(), (0, 0));
    s.stop().await;
}
