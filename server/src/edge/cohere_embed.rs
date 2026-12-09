//! `POST /v2/embed` in the Cohere v2 spelling, as the ModelInfer call(s)
//! it makes (docs/http-json.md). Vectors and quantized codes come directly
//! from ModelInfer; no quantization math lives in the HTTP layer.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use super::error::Refusal;
use super::json::{self, Bad, Read, Reader};
use crate::proto::infer_parameter::ParameterChoice;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{InferParameter, InferTensorContents, ModelInferRequest, ModelInferResponse};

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

fn str_param(s: &str) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::StringParam(s.into())) }
}

fn int_param(v: i64) -> InferParameter {
    InferParameter { parameter_choice: Some(ParameterChoice::Int64Param(v)) }
}

fn tensor(name: &str, datatype: &str, shape: &[usize], contents: InferTensorContents) -> InferInputTensor {
    InferInputTensor {
        name: name.into(),
        datatype: datatype.into(),
        shape: shape.iter().map(|e| *e as i64).collect(),
        parameters: HashMap::new(),
        contents: Some(contents),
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
    /// For `QuantMode::Int8`, supplies unit-sphere `[-1.0, 1.0]` per-dimension
    /// ranges (`[2, width]`) so `core/src/quantize.rs` computes the int8 codes
    /// directly inside the engine.
    pub(crate) fn to_infer(&self, mode: QuantMode, int8_width: Option<usize>) -> ModelInferRequest {
        let shape = [self.texts.len()];
        let bytes_contents = self.texts.iter().map(|s| s.as_bytes().to_vec()).collect();
        let mut inputs =
            vec![tensor("texts", "BYTES", &shape, InferTensorContents { bytes_contents, ..Default::default() })];
        let mut parameters = HashMap::new();
        if let Some(role) = self.input_type {
            let role = role.prompt_role();
            if role != "PROMPT_NONE" {
                parameters.insert("prompt_role".into(), str_param(role));
            }
        }
        if let Some(t) = self.truncate {
            parameters.insert("truncate".into(), str_param(t.as_param()));
        }
        if let Some(dim) = self.output_dimension {
            parameters.insert("output_dim".into(), int_param(dim));
        }
        match mode {
            QuantMode::Float => {}
            QuantMode::Int8 => {
                parameters.insert("quantization".into(), str_param("QUANTIZE_INT8"));
                if let Some(width) = int8_width
                    && width > 0
                {
                    let mut ranges = Vec::with_capacity(2 * width);
                    ranges.resize(width, -1.0f32);
                    ranges.resize(2 * width, 1.0f32);
                    inputs.push(tensor(
                        "int8_ranges",
                        "FP32",
                        &[2, width],
                        InferTensorContents { fp32_contents: ranges, ..Default::default() },
                    ));
                }
            }
            QuantMode::UBinary => {
                parameters.insert("quantization".into(), str_param("QUANTIZE_UBINARY"));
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

/// Checks whether the requested `input_type` has a declared prefix on `roles`
/// (from Capabilities); returns a warning string when ignored.
pub(crate) fn input_type_warning(input_type: Option<InputType>, roles: Option<&[String]>) -> Option<String> {
    let it = input_type?;
    let role = it.prompt_role();
    let has_role = role != "PROMPT_NONE" && roles.is_some_and(|rs| rs.iter().any(|r| r == role));
    if has_role {
        return None;
    }
    let detail = match it {
        InputType::SearchQuery => "model has no query prefix",
        InputType::SearchDocument => "model has no document prefix",
        InputType::Classification | InputType::Clustering => "model has no prefix for this input_type",
    };
    Some(format!("input_type `{}` ignored: {detail}", it.as_str()))
}

fn odd(what: impl std::fmt::Display) -> Refusal {
    Refusal::internal(format!("the ModelInfer answer is not one this route can write: {what}"))
}

fn read_int_param(resp: &ModelInferResponse, name: &str) -> Result<i64, Refusal> {
    match resp.parameters.get(name).and_then(|p| p.parameter_choice.as_ref()) {
        Some(ParameterChoice::Int64Param(n)) => Ok(*n),
        _ => Err(odd(format_args!("it has no {name}"))),
    }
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
    let [batch, cols] = pass.shape[..] else {
        return Err(odd(format_args!("its shape is {:?}", pass.shape)));
    };
    let (batch, cols) = (batch as usize, cols as usize);
    if cols == 0 || batch.checked_mul(cols).and_then(|n| n.checked_mul(elem_bytes)) != Some(pass.data.len()) {
        return Err(odd(format_args!("{} bytes for shape [{batch}, {cols}]", pass.data.len())));
    }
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
                out.push('[');
                for (k, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    if !json::float(out, f32::from_le_bytes(*bytes)) {
                        return Err(odd(format_args!(
                            "row {r} holds a value JSON has no number for; ask for embedding_types [\"base64\"]"
                        )));
                    }
                }
                out.push(']');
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
            write_signed_rows(out, data, dim);
        }
        EmbeddingType::Uint8 => {
            // core/src/quantize.rs stores (q - 128) as i8; flipping bit 7 recovers q in 0..=255.
            let (_, dim, data) = output_bytes(pass, "INT8", 1)?;
            for (r, row) in data.chunks_exact(dim).enumerate() {
                if r > 0 {
                    out.push(',');
                }
                out.push('[');
                for (k, &b) in row.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{}", b ^ 0x80);
                }
                out.push(']');
            }
        }
        EmbeddingType::UBinary => {
            let (_, cols, data) = output_bytes(pass, "UINT8", 1)?;
            for (r, row) in data.chunks_exact(cols).enumerate() {
                if r > 0 {
                    out.push(',');
                }
                out.push('[');
                for (k, &b) in row.iter().enumerate() {
                    if k > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{b}");
                }
                out.push(']');
            }
        }
        EmbeddingType::Binary => {
            let (_, cols, data) = output_bytes(pass, "UINT8", 1)?;
            write_signed_rows(out, data, cols);
        }
    }
    Ok(())
}

fn write_signed_rows(out: &mut String, data: &[u8], cols: usize) {
    for (r, row) in data.chunks_exact(cols).enumerate() {
        if r > 0 {
            out.push(',');
        }
        out.push('[');
        for (k, &b) in row.iter().enumerate() {
            if k > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", b as i8);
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
        assert_eq!(input_type_warning(None, Some(&query_only)), None);
        assert_eq!(input_type_warning(Some(InputType::SearchQuery), Some(&query_only)), None);
        assert!(input_type_warning(Some(InputType::SearchDocument), Some(&query_only)).unwrap().contains("ignored"));
        assert!(input_type_warning(Some(InputType::Classification), Some(&query_only)).unwrap().contains("ignored"));
        assert!(input_type_warning(Some(InputType::SearchQuery), Some(&["PROMPT_NONE".into()])).is_some());
    }
}
