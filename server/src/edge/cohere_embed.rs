//! `POST /v2/embed` in the Cohere v2 spelling, as the ModelInfer call(s)
//! it makes (docs/http-json.md). Vectors and quantized codes come directly
//! from ModelInfer; no quantization math lives in the HTTP layer.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::embeddings::{check_matrix_shape, odd, read_int_param, tensor, write_float_row};
use super::error::Refusal;
use super::json::{self, Bad, Read, Reader};
use crate::kserve::{int, string};
use crate::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// The request's `input_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputType {
    SearchDocument,
    SearchQuery,
    Classification,
    Clustering,
}

impl InputType {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::SearchDocument => "search_document",
            Self::SearchQuery => "search_query",
            Self::Classification => "classification",
            Self::Clustering => "clustering",
        }
    }

    pub(crate) fn prompt_role(self) -> &'static str {
        match self {
            Self::SearchQuery => "PROMPT_QUERY",
            Self::SearchDocument => "PROMPT_DOCUMENT",
            Self::Classification | Self::Clustering => "PROMPT_NONE",
        }
    }
}

/// One requested entry of `embedding_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmbeddingType {
    Float,
    Int8,
    Uint8,
    Binary,
    UBinary,
    Base64,
}

impl EmbeddingType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int8 => "int8",
            Self::Uint8 => "uint8",
            Self::Binary => "binary",
            Self::UBinary => "ubinary",
            Self::Base64 => "base64",
        }
    }

    pub(crate) fn quant_mode(self) -> QuantMode {
        match self {
            Self::Float | Self::Base64 => QuantMode::Float,
            Self::Int8 | Self::Uint8 => QuantMode::Int8,
            Self::Binary | Self::UBinary => QuantMode::UBinary,
        }
    }
}

/// Which ModelInfer quantization pass produces a group of embedding types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuantMode {
    /// `QUANTIZE_NONE`: FP32 output (serves `float` and `base64`).
    Float,
    /// `QUANTIZE_INT8` with `[-1.0, 1.0]` ranges: INT8 output (serves `int8` and `uint8`).
    Int8,
    /// `QUANTIZE_UBINARY`: packed sign bits (serves `ubinary` and `binary`).
    UBinary,
}

/// The request's `truncate` policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Truncate {
    None,
    Start,
    End,
}

impl Truncate {
    fn as_param(self) -> &'static str {
        match self {
            Self::None => "TRUNCATE_NONE",
            Self::Start => "TRUNCATE_LEFT",
            Self::End => "TRUNCATE_RIGHT",
        }
    }
}

/// What a client sent to `POST /v2/embed`. Any unknown field is refused by name.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CohereEmbedRequest {
    pub(crate) model: String,
    pub(crate) texts: Vec<String>,
    pub(crate) input_type: Option<InputType>,
    pub(crate) embedding_types: Vec<EmbeddingType>,
    pub(crate) truncate: Option<Truncate>,
    pub(crate) output_dimension: Option<i64>,
}

/// Reads a Cohere v2 embed request body.
pub(crate) fn parse(body: &[u8]) -> Read<CohereEmbedRequest> {
    let mut model = None;
    let mut texts = None;
    let mut input_type = None;
    let mut embedding_types = None;
    let mut truncate = None;
    let mut output_dimension = None;
    let mut r = Reader::new(body)?;
    r.object(|r, name| {
        match name {
            "model" => model = Some(r.string().map_err(|e| field("model", "a string", e))?),
            "texts" => texts = Some(read_texts(r)?),
            "input_type" if r.null() => {}
            "input_type" => input_type = Some(read_input_type(r)?),
            "embedding_types" if r.null() => {}
            "embedding_types" => embedding_types = Some(read_embedding_types(r)?),
            "truncate" if r.null() => {}
            "truncate" => truncate = Some(read_truncate(r)?),
            "output_dimension" if r.null() => {}
            "output_dimension" => {
                output_dimension = Some(r.integer().map_err(|e| field("output_dimension", "an integer", e))?);
            }
            other => {
                return Err(Bad(format!(
                    "field `{other}` is not one this route takes: \
                     model, texts, input_type, embedding_types, truncate, output_dimension"
                )));
            }
        }
        Ok(())
    })?;
    r.end()?;
    let model = model.ok_or_else(|| Bad("field `model` is required".into()))?;
    let texts = texts.ok_or_else(|| Bad("field `texts` is required".into()))?;
    let embedding_types = embedding_types.unwrap_or_else(|| vec![EmbeddingType::Float]);
    Ok(CohereEmbedRequest { model, texts, input_type, embedding_types, truncate, output_dimension })
}

fn field(name: &str, takes: &str, e: Bad) -> Bad {
    Bad(format!("field `{name}` takes {takes} ({})", e.0))
}

fn read_texts(r: &mut Reader<'_>) -> Read<Vec<String>> {
    let mut out = Vec::new();
    r.array(|r| r.string().map(|s| out.push(s))).map_err(|e| field("texts", "an array of strings", e))?;
    if out.is_empty() {
        return Err(Bad("field `texts` is an empty array".into()));
    }
    Ok(out)
}

fn read_input_type(r: &mut Reader<'_>) -> Read<InputType> {
    let s = r.string().map_err(|e| {
        field("input_type", "\"search_document\", \"search_query\", \"classification\" or \"clustering\"", e)
    })?;
    match s.as_str() {
        "search_document" => Ok(InputType::SearchDocument),
        "search_query" => Ok(InputType::SearchQuery),
        "classification" => Ok(InputType::Classification),
        "clustering" => Ok(InputType::Clustering),
        other => Err(Bad(format!(
            "input_type `{other}` is not \"search_document\", \"search_query\", \"classification\" or \"clustering\""
        ))),
    }
}

fn read_embedding_types(r: &mut Reader<'_>) -> Read<Vec<EmbeddingType>> {
    let mut out = Vec::new();
    r.array(|r| {
        let s = r.string()?;
        let kind = match s.as_str() {
            "float" => EmbeddingType::Float,
            "int8" => EmbeddingType::Int8,
            "uint8" => EmbeddingType::Uint8,
            "binary" => EmbeddingType::Binary,
            "ubinary" => EmbeddingType::UBinary,
            "base64" => EmbeddingType::Base64,
            other => {
                return Err(Bad(format!(
                    "embedding_types entry `{other}` is not \"float\", \"int8\", \"uint8\", \"binary\", \"ubinary\" or \"base64\""
                )));
            }
        };
        if !out.contains(&kind) {
            out.push(kind);
        }
        Ok(())
    })
    .map_err(|e| field("embedding_types", "an array of embedding type names", e))?;
    if out.is_empty() {
        return Err(Bad("field `embedding_types` is an empty array".into()));
    }
    Ok(out)
}

fn read_truncate(r: &mut Reader<'_>) -> Read<Truncate> {
    let s = r.string().map_err(|e| field("truncate", "\"NONE\", \"START\" or \"END\"", e))?;
    match s.as_str() {
        "NONE" => Ok(Truncate::None),
        "START" => Ok(Truncate::Start),
        "END" => Ok(Truncate::End),
        other => Err(Bad(format!("truncate `{other}` is not \"NONE\", \"START\" or \"END\""))),
    }
}

impl CohereEmbedRequest {
    /// Distinct ModelInfer quantization passes needed to satisfy `embedding_types`,
    /// in first-seen order.
    pub(crate) fn quant_modes(&self) -> Vec<QuantMode> {
        let mut modes = Vec::with_capacity(3);
        for &et in &self.embedding_types {
            let m = et.quant_mode();
            if !modes.contains(&m) {
                modes.push(m);
            }
        }
        modes
    }

    /// Builds the ModelInfer request for one quantization pass.
    ///
    /// For `QuantMode::Int8`, attaches `[-1.0, 1.0]` per-dimension ranges
    /// (`[2, width]`) only when `int8_width` was validated against the
    /// bundle's declared `widths`, leaving invalid or unknown requests to
    /// ModelInfer's own refusal with no untrusted allocation.
    pub(crate) fn to_infer(&self, mode: QuantMode, int8_width: Option<u32>) -> ModelInferRequest {
        let shape = [self.texts.len()];
        let bytes_contents = self.texts.iter().map(|s| s.as_bytes().to_vec()).collect();
        let mut inputs =
            vec![tensor("texts", "BYTES", &shape, InferTensorContents { bytes_contents, ..Default::default() })];
        let mut parameters = HashMap::new();
        if let Some(role) = self.input_type {
            let role = role.prompt_role();
            if role != "PROMPT_NONE" {
                parameters.insert("prompt_role".into(), string(role));
            }
        }
        if let Some(t) = self.truncate {
            parameters.insert("truncate".into(), string(t.as_param()));
        }
        if let Some(dim) = self.output_dimension {
            parameters.insert("output_dim".into(), int(dim));
        }
        match mode {
            QuantMode::Float => {}
            QuantMode::Int8 => {
                parameters.insert("quantization".into(), string("QUANTIZE_INT8"));
                if let Some(width) = int8_width.map(|w| w as usize).filter(|&w| w > 0)
                    && let Some(len) = width.checked_mul(2)
                {
                    let mut ranges = Vec::with_capacity(len);
                    ranges.resize(width, -1.0f32);
                    ranges.resize(len, 1.0f32);
                    inputs.push(tensor(
                        "int8_ranges",
                        "FP32",
                        &[2, width],
                        InferTensorContents { fp32_contents: ranges, ..Default::default() },
                    ));
                }
            }
            QuantMode::UBinary => {
                parameters.insert("quantization".into(), string("QUANTIZE_UBINARY"));
            }
        }
        ModelInferRequest {
            model_name: self.model.clone(),
            model_version: String::new(),
            id: String::new(),
            parameters,
            inputs,
            outputs: Vec::new(),
            raw_input_contents: Vec::new(),
        }
    }
}

/// Resolves the `int8_ranges` width strictly from the bundle's declared
/// `widths` so untrusted `output_dimension` values never size an allocation.
pub(crate) fn int8_width(output_dimension: Option<i64>, widths: &[u32]) -> Option<u32> {
    match output_dimension {
        None | Some(0) => widths.first().copied(),
        Some(d) => u32::try_from(d).ok().filter(|w| widths.contains(w)),
    }
}

/// Checks whether the requested `input_type` has a declared prefix on `roles`
/// (from Capabilities); returns a warning string when ignored.
pub(crate) fn input_type_warning(input_type: Option<InputType>, roles: &[String]) -> Option<String> {
    let it = input_type?;
    let role = it.prompt_role();
    if role != "PROMPT_NONE" && roles.iter().any(|r| r == role) {
        return None;
    }
    let detail = match it {
        InputType::SearchQuery => "model has no query prefix",
        InputType::SearchDocument => "model has no document prefix",
        InputType::Classification | InputType::Clustering => "model has no prefix for this input_type",
    };
    Some(format!("input_type `{}` ignored: {detail}", it.as_str()))
}

/// Owned output extracted from one ModelInferResponse so the response's
/// zero-copy session hold can be dropped before any subsequent pass.
pub(crate) struct PassOutput {
    pub(crate) mode: QuantMode,
    pub(crate) datatype: String,
    pub(crate) shape: Vec<i64>,
    pub(crate) data: Vec<u8>,
    pub(crate) input_tokens: i64,
    pub(crate) truncated_rows: i64,
}

/// Copies the output tensor and metadata out of `resp` so `resp` (and its
/// held session slot) can be released immediately.
pub(crate) fn extract_pass(mode: QuantMode, resp: &ModelInferResponse) -> Result<PassOutput, Refusal> {
    let (Some(output), Some(data)) = (resp.outputs.first(), resp.raw_output_contents.first()) else {
        return Err(odd("it has no output"));
    };
    if output.name != "vectors" {
        return Err(odd(format_args!("its output is {} {}, not vectors", output.datatype, output.name)));
    }
    Ok(PassOutput {
        mode,
        datatype: output.datatype.clone(),
        shape: output.shape.clone(),
        data: data.to_vec(),
        input_tokens: read_int_param(resp, "input_tokens")?,
        truncated_rows: read_int_param(resp, "truncated_rows")?,
    })
}

fn output_bytes<'a>(
    pass: &'a PassOutput,
    want_dtype: &str,
    elem_bytes: usize,
) -> Result<(usize, usize, &'a [u8]), Refusal> {
    if pass.datatype != want_dtype {
        return Err(odd(format_args!("its output is {} vectors, not {want_dtype} vectors", pass.datatype)));
    }
    let (batch, cols) = check_matrix_shape(&pass.shape, pass.data.len(), elem_bytes)?;
    Ok((batch, cols, &pass.data))
}

/// Renders the Cohere v2 embed response from one or more ModelInfer passes.
pub(crate) fn render(
    req: &CohereEmbedRequest,
    answers: &[PassOutput],
    warning: Option<&str>,
) -> Result<String, Refusal> {
    let first = answers.first().ok_or_else(|| odd("no ModelInfer answer"))?;
    let tokens = first.input_tokens;
    let truncated_rows = first.truncated_rows;
    let find =
        |mode: QuantMode| answers.iter().find(|p| p.mode == mode).ok_or_else(|| odd("missing quantization answer"));

    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let mut out = String::with_capacity(256 + req.texts.len() * 128);
    let _ = write!(out, "{{\"id\":\"embed-{id}\",\"embeddings\":{{");
    for (idx, &et) in req.embedding_types.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{}\":[", et.as_str());
        let pass = find(et.quant_mode())?;
        write_embedding_rows(&mut out, et, pass)?;
        out.push(']');
    }
    out.push_str("},\"texts\":[");
    for (i, text) in req.texts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json::string(&mut out, text);
    }
    let _ = write!(
        out,
        "],\"meta\":{{\"api_version\":{{\"version\":\"2\"}},\"billed_units\":{{\"input_tokens\":{tokens}}},\
         \"truncated_rows\":{truncated_rows}"
    );
    if let Some(w) = warning {
        out.push_str(",\"warnings\":[");
        json::string(&mut out, w);
        out.push(']');
    }
    out.push_str("}}");
    Ok(out)
}

fn write_embedding_rows(out: &mut String, et: EmbeddingType, pass: &PassOutput) -> Result<(), Refusal> {
    match et {
        EmbeddingType::Float => {
            let (_, dim, data) = output_bytes(pass, "FP32", 4)?;
            for (r, row) in data.chunks_exact(dim * 4).enumerate() {
                if r > 0 {
                    out.push(',');
                }
                write_float_row(out, row, r, "embedding_types [\"base64\"]")?;
            }
        }
        EmbeddingType::Base64 => {
            let (_, dim, data) = output_bytes(pass, "FP32", 4)?;
            for (r, row) in data.chunks_exact(dim * 4).enumerate() {
                if r > 0 {
                    out.push(',');
                }
                out.push('"');
                json::base64(out, row);
                out.push('"');
            }
        }
        EmbeddingType::Int8 => {
            let (_, dim, data) = output_bytes(pass, "INT8", 1)?;
            write_byte_rows(out, data, dim, |out, b| {
                let _ = write!(out, "{}", b as i8);
            });
        }
        EmbeddingType::Uint8 => {
            // core/src/quantize.rs stores (q - 128) as i8; flipping bit 7 recovers q in 0..=255.
            let (_, dim, data) = output_bytes(pass, "INT8", 1)?;
            write_byte_rows(out, data, dim, |out, b| {
                let _ = write!(out, "{}", b ^ 0x80);
            });
        }
        EmbeddingType::UBinary => {
            let (_, cols, data) = output_bytes(pass, "UINT8", 1)?;
            write_byte_rows(out, data, cols, |out, b| {
                let _ = write!(out, "{b}");
            });
        }
        EmbeddingType::Binary => {
            // sentence-transformers / Cohere define binary as ubinary - 128;
            // flipping bit 7 maps unsigned 0..=255 to signed -128..=127.
            let (_, cols, data) = output_bytes(pass, "UINT8", 1)?;
            write_byte_rows(out, data, cols, |out, b| {
                let _ = write!(out, "{}", (b ^ 0x80) as i8);
            });
        }
    }
    Ok(())
}

fn write_byte_rows(out: &mut String, data: &[u8], cols: usize, mut write_elem: impl FnMut(&mut String, u8)) {
    for (r, row) in data.chunks_exact(cols).enumerate() {
        if r > 0 {
            out.push(',');
        }
        out.push('[');
        for (k, &b) in row.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            write_elem(out, b);
        }
        out.push(']');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_fields_and_defaults() {
        let r = parse(br#"{"model":"m","texts":["a","b"]}"#).unwrap();
        assert_eq!(
            r,
            CohereEmbedRequest {
                model: "m".into(),
                texts: vec!["a".into(), "b".into()],
                input_type: None,
                embedding_types: vec![EmbeddingType::Float],
                truncate: None,
                output_dimension: None,
            }
        );
        let r = parse(
            br#"{"model":"m","texts":["x"],"input_type":"search_query","embedding_types":["float","int8","uint8","binary","ubinary","base64","float"],"truncate":"START","output_dimension":64}"#,
        )
        .unwrap();
        assert_eq!(r.input_type, Some(InputType::SearchQuery));
        assert_eq!(
            r.embedding_types,
            [
                EmbeddingType::Float,
                EmbeddingType::Int8,
                EmbeddingType::Uint8,
                EmbeddingType::Binary,
                EmbeddingType::UBinary,
                EmbeddingType::Base64,
            ]
        );
        assert_eq!(r.truncate, Some(Truncate::Start));
        assert_eq!(r.output_dimension, Some(64));
        assert_eq!(r.quant_modes(), [QuantMode::Float, QuantMode::Int8, QuantMode::UBinary]);
    }

    #[test]
    fn refuses_invalid_requests_by_name() {
        for (body, says) in [
            (r#"{"texts":["a"]}"#, "`model` is required"),
            (r#"{"model":"m"}"#, "`texts` is required"),
            (r#"{"model":"m","texts":[]}"#, "empty array"),
            (r#"{"model":"m","texts":"a"}"#, "`texts` takes an array of strings"),
            (r#"{"model":"m","texts":["a"],"input_type":"other"}"#, "input_type `other`"),
            (r#"{"model":"m","texts":["a"],"embedding_types":[]}"#, "empty array"),
            (r#"{"model":"m","texts":["a"],"embedding_types":["fp16"]}"#, "entry `fp16`"),
            (r#"{"model":"m","texts":["a"],"truncate":"MIDDLE"}"#, "truncate `MIDDLE`"),
            (r#"{"model":"m","texts":["a"],"output_dimension":"8"}"#, "`output_dimension` takes an integer"),
            (r#"{"model":"m","texts":["a"],"extra":1}"#, "field `extra` is not one this route takes"),
        ] {
            let err = parse(body.as_bytes()).expect_err(body);
            assert!(err.0.contains(says), "{body}: {}", err.0);
        }
    }

    #[test]
    fn warns_only_when_input_type_has_no_matching_prefix() {
        let query_only = vec!["PROMPT_QUERY".to_string()];
        assert_eq!(input_type_warning(None, &query_only), None);
        assert_eq!(input_type_warning(Some(InputType::SearchQuery), &query_only), None);
        assert!(input_type_warning(Some(InputType::SearchDocument), &query_only).unwrap().contains("ignored"));
        assert!(input_type_warning(Some(InputType::Classification), &query_only).unwrap().contains("ignored"));
        assert!(input_type_warning(Some(InputType::SearchQuery), &["PROMPT_NONE".into()]).is_some());
    }

    #[test]
    fn int8_width_accepts_only_declared_bundle_widths() {
        let widths = [768, 256, 64];
        assert_eq!(int8_width(None, &widths), Some(768));
        assert_eq!(int8_width(Some(0), &widths), Some(768));
        assert_eq!(int8_width(Some(768), &widths), Some(768));
        assert_eq!(int8_width(Some(256), &widths), Some(256));
        assert_eq!(int8_width(Some(64), &widths), Some(64));
        for invalid in [-1, 128, 769, 10_000_000_000, i64::MAX, i64::MIN] {
            assert_eq!(int8_width(Some(invalid), &widths), None, "{invalid}");
        }
        assert_eq!(int8_width(None, &[]), None);
        assert_eq!(int8_width(Some(0), &[]), None);
        assert_eq!(int8_width(Some(64), &[]), None);

        let r =
            parse(br#"{"model":"m","texts":["x"],"embedding_types":["int8"],"output_dimension":9223372036854775807}"#)
                .unwrap();
        let unvalidated = r.to_infer(QuantMode::Int8, None);
        assert_eq!(unvalidated.inputs.len(), 1);
        assert_eq!(unvalidated.inputs[0].name, "texts");
        let validated = r.to_infer(QuantMode::Int8, Some(64));
        assert_eq!(validated.inputs.len(), 2);
        assert_eq!(validated.inputs[1].name, "int8_ranges");
        assert_eq!(validated.inputs[1].shape, [2, 64]);
    }
}
