//! `POST /v1/chunks`, as the AnalyzeDocumentProgressive call it makes:
//! the request read into an `AnalyzePipelineRequest` that runs the
//! chunking steps and asks for the typed projection, and that
//! projection's chunk and chunk vector layers written as the answer
//! (docs/http-json.md). The cuts, the token counts, the texts and the
//! vectors are the call's own; nothing is computed here.

use super::error::Refusal;
use super::json::{self, Bad, Read, Reader};
use crate::proto::result::typed_annotation::Value;
use crate::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, DocumentGraphResponse, LayerWireStatus, OffsetMode, TypedLayer,
    TypedResultOptions,
};

/// The steps the call runs: structure, sentences and words, the cut
/// costs, the model's own tokens and the chunker.
pub(crate) const STEPS: [&str; 6] = [
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
];

/// The step that embeds every chunk, run unless the request turns
/// `return_embeddings` off.
pub(crate) const VECTORS_STEP: &str = "turbo:chunk-vectors";

/// The typed layers the answer is read from.
const CHUNKS: &str = "turbo:chunks";
const VECTORS: &str = "turbo:embeddings<turbo:chunks>";

/// The request's `offsets`, by the names it takes.
const OFFSETS: [(&str, OffsetMode); 3] =
    [("utf8", OffsetMode::Utf8), ("utf16", OffsetMode::Utf16), ("code_point", OffsetMode::CodePoint)];

/// What a client sent. Any field but these is refused by name.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ChunksRequest {
    pub(crate) model: String,
    pub(crate) text: String,
    /// The call's `chunk_budget`; 0 when not given, the model's default.
    pub(crate) max_tokens: u32,
    pub(crate) target_tokens: u32,
    pub(crate) offsets: OffsetMode,
    pub(crate) embeddings: bool,
    /// `return_text`: the call's `typed_result.chunk_text` (#3692).
    pub(crate) chunk_text: bool,
}

fn field(name: &str, takes: &str, e: Bad) -> Bad {
    Bad(format!("field `{name}` takes {takes} ({})", e.0))
}

fn tokens(r: &mut Reader<'_>, name: &str) -> Read<u32> {
    let takes = "a whole number of tokens";
    let n = r.integer().map_err(|e| field(name, takes, e))?;
    u32::try_from(n).map_err(|_| Bad(format!("field `{name}` takes {takes}, not {n}")))
}

/// Reads a request body.
pub(crate) fn parse(body: &[u8]) -> Read<ChunksRequest> {
    let (mut model, mut text) = (None, None);
    let (mut max_tokens, mut target_tokens, mut offsets, mut embeddings) = (0, 0, OffsetMode::Utf8, true);
    let mut chunk_text = false;
    let mut r = Reader::new(body)?;
    r.object(|r, name| {
        match name {
            "model" => model = Some(r.string().map_err(|e| field(name, "a string", e))?),
            "text" => text = Some(r.string().map_err(|e| field(name, "a string", e))?),
            "max_tokens" | "target_tokens" | "offsets" | "return_embeddings" | "return_text" if r.null() => {}
            "max_tokens" => max_tokens = tokens(r, name)?,
            "target_tokens" => target_tokens = tokens(r, name)?,
            "offsets" => {
                let takes = "\"utf8\", \"utf16\" or \"code_point\"";
                let given = r.string().map_err(|e| field(name, takes, e))?;
                offsets = OFFSETS
                    .iter()
                    .find(|(n, _)| *n == given)
                    .map(|(_, mode)| *mode)
                    .ok_or_else(|| Bad(format!("offsets `{given}` is not {takes}")))?;
            }
            "return_embeddings" => embeddings = r.boolean().map_err(|e| field(name, "true or false", e))?,
            "return_text" => chunk_text = r.boolean().map_err(|e| field(name, "true or false", e))?,
            other => {
                return Err(Bad(format!(
                    "field `{other}` is not one this route takes: \
                     model, text, max_tokens, target_tokens, offsets, return_embeddings, return_text"
                )));
            }
        }
        Ok(())
    })?;
    r.end()?;
    let required = |name: &str| Bad(format!("field `{name}` is required"));
    let model = model.ok_or_else(|| required("model"))?;
    if model.trim().is_empty() {
        return Err(Bad("field `model` must not be blank".into()));
    }
    Ok(ChunksRequest {
        model,
        text: text.ok_or_else(|| required("text"))?,
        max_tokens,
        target_tokens,
        offsets,
        embeddings,
        chunk_text,
    })
}

impl ChunksRequest {
    /// The AnalyzeDocumentProgressive request this is: `text` over the
    /// chunking steps with `model`, a `chunk_budget` when the request
    /// gave one, and the typed projection of the source view in the
    /// request's offsets, with each chunk's text when asked for.
    pub(crate) fn into_grpc(self) -> AnalyzePipelineRequest {
        let mut steps: Vec<String> = STEPS.iter().map(|s| (*s).to_owned()).collect();
        if self.embeddings {
            steps.push(VECTORS_STEP.to_owned());
        }
        let (max_tokens, target_tokens) = (self.max_tokens, self.target_tokens);
        AnalyzePipelineRequest {
            text: self.text,
            offsets: self.offsets as i32,
            steps,
            model: self.model,
            chunk_budget: (max_tokens != 0 || target_tokens != 0).then_some(ChunkBudget {
                max_tokens,
                target_tokens,
                size_weight: 0,
            }),
            typed_result: Some(TypedResultOptions {
                view: 0,
                offsets: self.offsets as i32,
                chunk_text: self.chunk_text,
            }),
            ..Default::default()
        }
    }
}

fn odd(what: impl std::fmt::Display) -> Refusal {
    Refusal::internal(format!("the AnalyzeDocumentProgressive answer is not one this route can write: {what}"))
}

/// The default instance of layer `id`, which must be there and OK.
fn layer<'a>(layers: &'a [TypedLayer], id: &str) -> Result<&'a TypedLayer, Refusal> {
    let layer = layers
        .iter()
        .find(|l| l.id == id && l.instance.is_empty())
        .ok_or_else(|| odd(format_args!("it has no {id} layer")))?;
    if layer.status != LayerWireStatus::Ok as i32 {
        return Err(odd(format_args!("its {id} layer has status {}", layer.status)));
    }
    Ok(layer)
}

/// What the answer carries beside the call's own chunks.
pub(crate) struct Shape {
    /// The served name the request gave.
    pub(crate) model: String,
    pub(crate) offsets: OffsetMode,
    /// Whether the request asked for each chunk's vector.
    pub(crate) embeddings: bool,
    /// Whether the request asked for each chunk's text.
    pub(crate) text: bool,
}

/// The answer: the rows of the call's chunk layer in the layer's own
/// order (a parent before the chunks cut from it), each with its span,
/// its level and parent, its token count and, when asked for, its text
/// and its vector.
pub(crate) fn render(complete: &DocumentGraphResponse, shape: &Shape) -> Result<String, Refusal> {
    let typed = complete.typed.as_ref().ok_or_else(|| odd("it has no typed projection"))?;
    if typed.offsets != shape.offsets as i32 || typed.view != 0 {
        return Err(odd("its projection is not the one asked for"));
    }
    let chunks = &layer(&typed.layers, CHUNKS)?.annotations;
    let vectors = match shape.embeddings {
        true => Some(&layer(&typed.layers, VECTORS)?.annotations),
        false => None,
    };
    if vectors.is_some_and(|v| v.len() != chunks.len()) {
        return Err(odd(format_args!("{} chunks and {} vectors", chunks.len(), vectors.map_or(0, Vec::len))));
    }
    let offsets = OFFSETS.iter().find(|(_, mode)| *mode == shape.offsets).map_or("", |(name, _)| name);
    let mut out = String::from("{\"object\":\"list\",\"model\":");
    json::string(&mut out, &shape.model);
    out.push_str(&format!(",\"offsets\":\"{offsets}\",\"data\":["));
    for (index, annotation) in chunks.iter().enumerate() {
        let (Some(Value::Chunk(chunk)), [span]) = (&annotation.value, &annotation.spans[..]) else {
            return Err(odd(format_args!("chunk {index} is not one span of the text")));
        };
        if index > 0 {
            out.push(',');
        }
        let parent = chunk.parent_index.map_or("null".to_owned(), |p| p.to_string());
        out.push_str(&format!(
            "{{\"object\":\"chunk\",\"index\":{index},\"start\":{},\"end\":{},\"level\":{},\"parent\":{parent},\
             \"tokens\":{},\"over_budget\":{}",
            span.start, span.end, chunk.level, chunk.model_tokens, chunk.over_budget
        ));
        if shape.text {
            // The call fills the text of every chunk it was asked to;
            // only an empty span has none.
            if chunk.text.is_empty() && span.start != span.end {
                return Err(odd(format_args!("chunk {index} has no text")));
            }
            out.push_str(",\"text\":");
            json::string(&mut out, &chunk.text);
        }
        if let Some(vectors) = vectors {
            let Some(Value::Vector(vector)) = &vectors[index].value else {
                return Err(odd(format_args!("chunk {index} has no vector entry")));
            };
            if vector.target_index as usize != index || (!vector.empty && vector.values.len() != vector.dim as usize) {
                return Err(odd(format_args!("the vector of chunk {index} is not its own")));
            }
            out.push_str(",\"embedding\":");
            if vector.empty {
                // A chunk with no token of the model's has no vector.
                out.push_str("null");
            } else {
                out.push('[');
                for (k, value) in vector.values.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    if !json::float(&mut out, *value) {
                        return Err(odd(format_args!(
                            "the vector of chunk {index} holds a value JSON has no number for"
                        )));
                    }
                }
                out.push(']');
            }
        }
        out.push('}');
    }
    out.push_str("]}");
    Ok(out)
}

#[cfg(test)]
#[path = "chunks_tests.rs"]
mod tests;
