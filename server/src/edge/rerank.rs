//! `POST /v1/rerank` in the Cohere and Jina spelling, as the
//! RerankAndHighlight call it makes: the request read into a
//! `RerankAndHighlightRequest`, and the `RerankAndHighlightResponse`
//! written as the answer (docs/http-json.md). The order, the scores and
//! the spans are the call's own; nothing is computed here.

use super::error::Refusal;
use super::json::{self, Bad, Read, Reader};
use crate::proto::result::{
    OffsetMode, RerankAndHighlightRequest, RerankAndHighlightResponse, RerankCandidateInputProto, RerankHighlightMode,
};

/// The request's `relevant_spans` with `mode` `"enabled"`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Spans {
    /// RerankAndHighlight's `max_snippets_per_candidate`; 0 when not
    /// given, the call's default.
    pub(crate) max_spans: u32,
    /// RerankAndHighlight's `highlight_min_score`, as given.
    pub(crate) threshold: Option<f64>,
}

/// What a client sent: the fields of a Cohere or Jina rerank request the
/// edge takes. Any other field is refused by name.
#[derive(Debug, PartialEq)]
pub(crate) struct RerankRequest {
    pub(crate) model: String,
    pub(crate) query: String,
    /// Each document's text, in the request's order.
    pub(crate) documents: Vec<String>,
    /// RerankAndHighlight's `top_n`; 0 when not given, every document.
    pub(crate) top_n: u32,
    pub(crate) return_documents: bool,
    pub(crate) spans: Option<Spans>,
}

/// The fields this route takes, for a refusal of any other.
const FIELDS: &str = "model, query, documents, top_n, return_documents, relevant_spans";

/// Fields of Cohere's and Jina's requests this route has no gRPC option
/// for. `null` is the field left out; a value is refused by name.
const NOT_TAKEN: [&str; 4] = ["max_tokens_per_doc", "max_chunks_per_doc", "rank_fields", "priority"];

fn field(name: &str, takes: &str, e: Bad) -> Bad {
    Bad(format!("field `{name}` takes {takes} ({})", e.0))
}

/// An integer field held in a uint32 of at least `least`.
fn count(r: &mut Reader<'_>, name: &str, least: u32) -> Read<u32> {
    let takes = if least == 0 { "a whole number, 0 or more" } else { "a whole number, 1 or more" };
    let n = r.integer().map_err(|e| field(name, takes, e))?;
    u32::try_from(n).ok().filter(|n| *n >= least).ok_or_else(|| Bad(format!("field `{name}` takes {takes}, not {n}")))
}

/// Reads a request body.
pub(crate) fn parse(body: &[u8]) -> Read<RerankRequest> {
    let (mut model, mut query, mut documents) = (None, None, None);
    let (mut top_n, mut return_documents, mut spans) = (0, false, None);
    let mut r = Reader::new(body)?;
    r.object(|r, name| {
        match name {
            "model" => model = Some(r.string().map_err(|e| field(name, "a string", e))?),
            "query" => query = Some(r.string().map_err(|e| field(name, "a string", e))?),
            "documents" => documents = Some(read_documents(r)?),
            "top_n" | "return_documents" | "relevant_spans" if r.null() => {}
            "top_n" => top_n = count(r, name, 0)?,
            "return_documents" => return_documents = r.boolean().map_err(|e| field(name, "true or false", e))?,
            "relevant_spans" => spans = read_spans(r)?,
            other if NOT_TAKEN.contains(&other) && r.null() => {}
            other => return Err(Bad(format!("field `{other}` is not one this route takes: {FIELDS}"))),
        }
        Ok(())
    })?;
    r.end()?;
    let required = |name: &str| Bad(format!("field `{name}` is required"));
    Ok(RerankRequest {
        model: model.ok_or_else(|| required("model"))?,
        query: query.ok_or_else(|| required("query"))?,
        documents: documents.ok_or_else(|| required("documents"))?,
        top_n,
        return_documents,
        spans,
    })
}

const DOCUMENT_FORMS: &str = "an array of strings or of objects with a `text` string";

fn read_documents(r: &mut Reader<'_>) -> Read<Vec<String>> {
    let wrong = |e: Bad| field("documents", DOCUMENT_FORMS, e);
    let mut documents = Vec::new();
    r.array(|r| {
        if r.peek() == Some(b'"') {
            return r.string().map(|text| documents.push(text));
        }
        let mut text = None;
        r.object(|r, name| match name {
            "text" => r.string().map(|t| text = Some(t)),
            other => Err(Bad(format!("document {} has a field `{other}`; a document is its `text`", documents.len()))),
        })?;
        let text = text.ok_or_else(|| Bad(format!("document {} has no `text`", documents.len())))?;
        documents.push(text);
        Ok(())
    })
    .map_err(wrong)?;
    Ok(documents)
}

/// The `relevant_spans` object: none when its `mode` is `"disabled"`.
fn read_spans(r: &mut Reader<'_>) -> Read<Option<Spans>> {
    let (mut mode, mut max_spans, mut threshold) = (None, 0, None);
    if r.peek() != Some(b'{') {
        return Err(Bad("field `relevant_spans` takes an object with a `mode`".into()));
    }
    r.object(|r, name| {
        match name {
            "mode" => {
                mode = Some(match r.string().map_err(|e| field("relevant_spans.mode", MODES, e))?.as_str() {
                    "enabled" => true,
                    "disabled" => false,
                    other => return Err(Bad(format!("relevant_spans.mode `{other}` is not {MODES}"))),
                })
            }
            "max_spans" | "threshold" if r.null() => {}
            "max_spans" => max_spans = count(r, "relevant_spans.max_spans", 1)?,
            "threshold" => threshold = Some(r.number().map_err(|e| field("relevant_spans.threshold", "a number", e))?),
            other => {
                return Err(Bad(format!(
                    "field `relevant_spans.{other}` is not one this route takes: mode, max_spans, threshold"
                )));
            }
        }
        Ok(())
    })?;
    let enabled = mode.ok_or_else(|| Bad("field `relevant_spans.mode` is required".into()))?;
    Ok(enabled.then_some(Spans { max_spans, threshold }))
}

const MODES: &str = "\"enabled\" or \"disabled\"";

impl RerankRequest {
    /// The RerankAndHighlight request this is: `model` its rerank model,
    /// each document one candidate, `top_n` its `top_n`. With
    /// `relevant_spans` enabled it asks for highlights of every result
    /// answered, in code point offsets; without, for none.
    pub(crate) fn into_grpc(self) -> RerankAndHighlightRequest {
        let mode = if self.spans.is_some() { RerankHighlightMode::Auto } else { RerankHighlightMode::None };
        let spans = self.spans.unwrap_or(Spans { max_spans: 0, threshold: None });
        RerankAndHighlightRequest {
            query: self.query,
            rerank_model: self.model,
            highlight_top_k: u32::try_from(self.documents.len()).unwrap_or(u32::MAX),
            candidates: self
                .documents
                .into_iter()
                .map(|text| RerankCandidateInputProto { text, ..Default::default() })
                .collect(),
            offsets: OffsetMode::CodePoint as i32,
            highlight_mode: mode as i32,
            max_snippets_per_candidate: spans.max_spans,
            top_n: self.top_n,
            highlight_min_score: spans.threshold,
            ..Default::default()
        }
    }
}

fn odd(what: impl std::fmt::Display) -> Refusal {
    Refusal::internal(format!("the RerankAndHighlight answer is not one this route can write: {what}"))
}

/// What the answer carries beside the call's own results.
pub(crate) struct Shape {
    /// The served name the request gave.
    pub(crate) model: String,
    /// The request's documents, when it asked for them back.
    pub(crate) documents: Option<Vec<String>>,
    /// Whether the request asked for `relevant_spans`.
    pub(crate) spans: bool,
}

/// The answer in the Cohere and Jina spelling: the call's results in the
/// call's order, each with its input index and its calibrated
/// probability as the relevance score, then the call's
/// `rerank_input_tokens` as Cohere's `meta.tokens.input_tokens` and
/// Jina's `usage.total_tokens`.
pub(crate) fn render(resp: &RerankAndHighlightResponse, shape: &Shape) -> Result<String, Refusal> {
    let mut out = String::with_capacity(64 + resp.results.len() * 64);
    out.push_str("{\"model\":");
    json::string(&mut out, &shape.model);
    out.push_str(",\"results\":[");
    for (k, result) in resp.results.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"index\":{},\"relevance_score\":", result.input_index));
        if !json::double(&mut out, result.calibrated_probability) {
            return Err(odd(format_args!("result {k} has a score JSON has no number for")));
        }
        if let Some(documents) = &shape.documents {
            let text = documents
                .get(result.input_index as usize)
                .ok_or_else(|| odd(format_args!("result {k} names document {}", result.input_index)))?;
            out.push_str(",\"document\":{\"text\":");
            json::string(&mut out, text);
            out.push('}');
        }
        if shape.spans {
            out.push_str(",\"relevant_spans\":[");
            for (j, span) in result.highlights.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{{\"start\":{},\"end\":{},\"score\":", span.span_start, span.span_end));
                if !json::double(&mut out, span.score) {
                    return Err(odd(format_args!("result {k} has a span score JSON has no number for")));
                }
                out.push('}');
            }
            out.push(']');
        }
        out.push('}');
    }
    let tokens = resp.rerank_input_tokens;
    out.push_str(&format!("],\"meta\":{{\"tokens\":{{\"input_tokens\":{tokens}}}}}"));
    out.push_str(&format!(",\"usage\":{{\"total_tokens\":{tokens}}}}}"));
    Ok(out)
}

#[cfg(test)]
#[path = "rerank_tests.rs"]
mod tests;
