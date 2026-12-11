//! `POST /v1/embeddings` in the OpenAI spelling, as the ModelInfer call
//! it makes: the request read into a `ModelInferRequest`, and the
//! `ModelInferResponse` written as the answer (docs/http-json.md). The
//! vectors are the call's bytes, untouched; nothing is computed here.

use std::collections::HashMap;

use super::error::Refusal;
use super::json::{self, Bad, Read, Reader};
use crate::kserve;
use crate::proto::infer_parameter::ParameterChoice;
use crate::proto::model_infer_request::InferInputTensor;
use crate::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};

/// The request's `input`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Input {
    /// One string, or an array of strings: ModelInfer's `texts`.
    Texts(Vec<String>),
    /// One array of token ids, or an array of them: ModelInfer's `ids`
    /// and `mask`.
    Tokens(Vec<Vec<i32>>),
}

/// The request's `encoding_format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encoding {
    /// Each vector an array of JSON numbers.
    Float,
    /// Each vector its little-endian float32 bytes in base64.
    Base64,
}

/// What a client sent: the fields of an OpenAI embeddings request the
/// edge takes. Any other field is refused by name.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct EmbeddingsRequest {
    pub(crate) model: String,
    pub(crate) input: Input,
    pub(crate) encoding: Encoding,
    /// ModelInfer's `output_dim`, as given.
    pub(crate) dimensions: Option<i64>,
}

/// Reads a request body.
pub(crate) fn parse(body: &[u8]) -> Read<EmbeddingsRequest> {
    let (mut model, mut input, mut encoding, mut dimensions) = (None, None, Encoding::Float, None);
    let mut r = Reader::new(body)?;
    r.object(|r, name| {
        match name {
            "model" => model = Some(r.string().map_err(|e| field("model", "a string", e))?),
            "input" => input = Some(read_input(r)?),
            "encoding_format" if r.null() => {}
            "encoding_format" => {
                encoding = match r.string().map_err(|e| field(name, "\"float\" or \"base64\"", e))?.as_str() {
                    "float" => Encoding::Float,
                    "base64" => Encoding::Base64,
                    other => return Err(Bad(format!("encoding_format `{other}` is not \"float\" or \"base64\""))),
                }
            }
            "dimensions" if r.null() => {}
            "dimensions" => dimensions = Some(r.integer().map_err(|e| field(name, "an integer", e))?),
            // An end-user tag, which OpenAI clients send and nothing here reads.
            "user" if r.null() => {}
            "user" => drop(r.string().map_err(|e| field(name, "a string", e))?),
            other => {
                return Err(Bad(format!(
                    "field `{other}` is not one this route takes: model, input, encoding_format, dimensions, user"
                )));
            }
        }
        Ok(())
    })?;
    r.end()?;
    let model = model.ok_or_else(|| Bad("field `model` is required".into()))?;
    let input = input.ok_or_else(|| Bad("field `input` is required".into()))?;
    Ok(EmbeddingsRequest { model, input, encoding, dimensions })
}

fn field(name: &str, takes: &str, e: Bad) -> Bad {
    Bad(format!("field `{name}` takes {takes} ({})", e.0))
}

const INPUT_FORMS: &str = "a string, an array of strings, an array of token ids, or an array of arrays of token ids";

fn read_input(r: &mut Reader<'_>) -> Read<Input> {
    let wrong = |e: Bad| field("input", INPUT_FORMS, e);
    if r.peek() == Some(b'"') {
        return Ok(Input::Texts(vec![r.string().map_err(wrong)?]));
    }
    let (mut texts, mut row, mut rows) = (Vec::new(), Vec::new(), Vec::new());
    r.array(|r| match r.peek() {
        Some(b'"') => r.string().map(|s| texts.push(s)),
        Some(b'[') => {
            let mut inner = Vec::new();
            r.array(|r| token(r).map(|t| inner.push(t)))?;
            if inner.is_empty() {
                return Err(Bad(format!("row {} has no token ids", rows.len())));
            }
            rows.push(inner);
            Ok(())
        }
        _ => token(r).map(|t| row.push(t)),
    })
    .map_err(wrong)?;
    match (texts.is_empty(), row.is_empty(), rows.is_empty()) {
        (true, true, true) => Err(Bad("field `input` is an empty array".into())),
        (false, true, true) => Ok(Input::Texts(texts)),
        (true, false, true) => Ok(Input::Tokens(vec![row])),
        (true, true, false) => Ok(Input::Tokens(rows)),
        _ => Err(Bad(format!("field `input` mixes its forms; it takes {INPUT_FORMS}"))),
    }
}

fn token(r: &mut Reader<'_>) -> Read<i32> {
    let id = r.integer()?;
    i32::try_from(id).map_err(|_| Bad(format!("token id {id} is outside an int32")))
}

pub(super) fn tensor(name: &str, datatype: &str, shape: &[usize], contents: InferTensorContents) -> InferInputTensor {
    InferInputTensor {
        name: name.into(),
        datatype: datatype.into(),
        shape: shape.iter().map(|e| *e as i64).collect(),
        parameters: HashMap::new(),
        contents: Some(contents),
    }
}

impl EmbeddingsRequest {
    /// The ModelInfer request this is: `model` its model, the strings its
    /// `texts`, or the token rows its `ids` and `mask` padded on the
    /// right to the longest row, and `dimensions` its `output_dim`.
    pub(crate) fn into_infer(self) -> ModelInferRequest {
        let inputs = match self.input {
            Input::Texts(texts) => {
                let shape = [texts.len()];
                let bytes_contents = texts.into_iter().map(String::into_bytes).collect();
                vec![tensor("texts", "BYTES", &shape, InferTensorContents { bytes_contents, ..Default::default() })]
            }
            Input::Tokens(rows) => {
                let seq = rows.iter().map(Vec::len).max().unwrap_or(0);
                let (mut ids, mut mask) = (Vec::with_capacity(rows.len() * seq), Vec::with_capacity(rows.len() * seq));
                for row in &rows {
                    ids.extend_from_slice(row);
                    ids.resize(ids.len() + seq - row.len(), 0);
                    mask.resize(mask.len() + row.len(), 1);
                    mask.resize(mask.len() + seq - row.len(), 0);
                }
                let shape = [rows.len(), seq];
                let ints = |int_contents| InferTensorContents { int_contents, ..Default::default() };
                vec![tensor("ids", "INT32", &shape, ints(ids)), tensor("mask", "INT32", &shape, ints(mask))]
            }
        };
        let parameters = self.dimensions.map(|d| ("output_dim".to_owned(), kserve::int(d))).into_iter().collect();
        ModelInferRequest {
            model_name: self.model,
            model_version: String::new(),
            id: String::new(),
            parameters,
            inputs,
            outputs: Vec::new(),
            raw_input_contents: Vec::new(),
        }
    }
}

pub(super) fn odd(what: impl std::fmt::Display) -> Refusal {
    Refusal::internal(format!("the ModelInfer answer is not one this route can write: {what}"))
}

pub(super) fn read_int_param(resp: &ModelInferResponse, name: &str) -> Result<i64, Refusal> {
    match resp.parameters.get(name).and_then(|p| p.parameter_choice.as_ref()) {
        Some(ParameterChoice::Int64Param(n)) => Ok(*n),
        _ => Err(odd(format_args!("it has no {name}"))),
    }
}

/// Checks that `shape` is `[batch, cols]` with `cols > 0` and
/// `batch * cols * elem_bytes == data_len`.
pub(super) fn check_matrix_shape(shape: &[i64], data_len: usize, elem_bytes: usize) -> Result<(usize, usize), Refusal> {
    let [batch, cols] = shape[..] else {
        return Err(odd(format_args!("its shape is {shape:?}")));
    };
    let (batch, cols) = (batch as usize, cols as usize);
    if cols == 0 || batch.checked_mul(cols).and_then(|n| n.checked_mul(elem_bytes)) != Some(data_len) {
        return Err(odd(format_args!("{data_len} bytes for shape [{batch}, {cols}]")));
    }
    Ok((batch, cols))
}

/// Writes one row of little-endian float32 bytes as a JSON number array,
/// refusing non-finite values with `base64_hint`.
pub(super) fn write_float_row(out: &mut String, row: &[u8], index: usize, base64_hint: &str) -> Result<(), Refusal> {
    out.push('[');
    for (k, value) in row.as_chunks::<4>().0.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        if !json::float(out, f32::from_le_bytes(*value)) {
            return Err(odd(format_args!("row {index} holds a value JSON has no number for; ask for {base64_hint}")));
        }
    }
    out.push(']');
    Ok(())
}

/// The answer in the OpenAI spelling: the call's rows in order, the
/// model's served name, and its `input_tokens` as the usage.
pub(crate) fn render(resp: &ModelInferResponse, encoding: Encoding) -> Result<String, Refusal> {
    let (Some(output), Some(data)) = (resp.outputs.first(), resp.raw_output_contents.first()) else {
        return Err(odd("it has no output"));
    };
    if output.name != "vectors" || output.datatype != "FP32" {
        return Err(odd(format_args!("its output is {} {}, not FP32 vectors", output.datatype, output.name)));
    }
    let (batch, dim) = check_matrix_shape(&output.shape, data.len(), 4)?;
    let tokens = read_int_param(resp, "input_tokens")?;
    // A float32 is at most 9 significant digits; most are fewer.
    let per_value = if encoding == Encoding::Float { 12 } else { 6 };
    let mut out = String::with_capacity(128 + batch * (64 + dim * per_value));
    out.push_str("{\"object\":\"list\",\"data\":[");
    for (index, row) in data.chunks_exact(dim * 4).enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"object\":\"embedding\",\"index\":");
        out.push_str(&index.to_string());
        out.push_str(",\"embedding\":");
        match encoding {
            Encoding::Base64 => {
                out.push('"');
                json::base64(&mut out, row);
                out.push('"');
            }
            Encoding::Float => write_float_row(&mut out, row, index, "encoding_format base64")?,
        }
        out.push('}');
    }
    out.push_str("],\"model\":");
    json::string(&mut out, &resp.model_name);
    out.push_str(&format!(",\"usage\":{{\"prompt_tokens\":{tokens},\"total_tokens\":{tokens}}}}}"));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(t: &[&str]) -> Input {
        Input::Texts(t.iter().map(|s| s.to_string()).collect())
    }

    #[test]
    fn every_input_form_and_field_is_read() {
        let r = parse(br#"{"model":"m","input":"one"}"#).unwrap();
        assert_eq!(
            r,
            EmbeddingsRequest {
                model: "m".into(),
                input: texts(&["one"]),
                encoding: Encoding::Float,
                dimensions: None
            }
        );
        let r = parse(
            br#"{"input":["a","b \u00e9"],"model":"org/m","encoding_format":"base64","dimensions":256,"user":"u"}"#,
        )
        .unwrap();
        assert_eq!(
            r,
            EmbeddingsRequest {
                model: "org/m".into(),
                input: texts(&["a", "b \u{e9}"]),
                encoding: Encoding::Base64,
                dimensions: Some(256)
            }
        );
        let r = parse(br#"{"model":"m","input":[101, 7592, 102],"encoding_format":"float"}"#).unwrap();
        assert_eq!(r.input, Input::Tokens(vec![vec![101, 7592, 102]]));
        let r = parse(br#"{"model":"m","input":[[101,102],[101,7592,2088,102]]}"#).unwrap();
        assert_eq!(r.input, Input::Tokens(vec![vec![101, 102], vec![101, 7592, 2088, 102]]));
        let r = parse(br#"{"model":"m","input":"","encoding_format":null,"dimensions":null,"user":null}"#).unwrap();
        assert_eq!((r.input, r.encoding, r.dimensions), (texts(&[""]), Encoding::Float, None));
    }

    #[test]
    fn a_request_the_route_does_not_take_is_refused_by_name() {
        for (body, says) in [
            (r#"{"input":"a"}"#, "`model` is required"),
            (r#"{"model":"m"}"#, "`input` is required"),
            (r#"{"model":"m","input":[]}"#, "empty array"),
            (r#"{"model":"m","input":[[]]}"#, "row 0 has no token ids"),
            (r#"{"model":"m","input":[[1],[]]}"#, "row 1 has no token ids"),
            (r#"{"model":"m","input":["a",1]}"#, "mixes its forms"),
            (r#"{"model":"m","input":[1,[2]]}"#, "mixes its forms"),
            (r#"{"model":"m","input":["a",[2]]}"#, "mixes its forms"),
            (r#"{"model":"m","input":7}"#, "`input` takes a string, an array"),
            (r#"{"model":"m","input":{"text":"a"}}"#, "`input` takes a string, an array"),
            (r#"{"model":"m","input":[1.5]}"#, "`input` takes a string, an array"),
            (r#"{"model":"m","input":[[[1]]]}"#, "`input` takes a string, an array"),
            (r#"{"model":"m","input":[2147483648]}"#, "token id 2147483648 is outside an int32"),
            (r#"{"model":"m","input":[true]}"#, "`input` takes a string, an array"),
            (r#"{"model":7,"input":"a"}"#, "`model` takes a string"),
            (r#"{"model":null,"input":"a"}"#, "`model` takes a string"),
            (r#"{"model":"m","input":"a","encoding_format":"hex"}"#, "`hex` is not"),
            (r#"{"model":"m","input":"a","encoding_format":1}"#, "`encoding_format` takes"),
            (r#"{"model":"m","input":"a","dimensions":"8"}"#, "`dimensions` takes an integer"),
            (r#"{"model":"m","input":"a","dimensions":8.0}"#, "`dimensions` takes an integer"),
            (r#"{"model":"m","input":"a","user":7}"#, "`user` takes a string"),
            (r#"{"model":"m","input":"a","input_type":"query"}"#, "field `input_type` is not one this route takes"),
            (r#"{"model":"m","input":"a","model":"n"}"#, "`model` is given twice"),
            (r#"{"model":"m","input":"a"} trailing"#, "text after the JSON value"),
            (r#"["model","m"]"#, "expected an object"),
            ("", "expected an object"),
        ] {
            let e = parse(body.as_bytes()).expect_err(body);
            assert!(e.0.contains(says), "{body}: {}", e.0);
        }
    }

    #[test]
    fn texts_become_the_texts_tensor_and_dimensions_the_output_dim() {
        let r = parse(br#"{"model":"m","input":["a","bc"],"dimensions":16}"#).unwrap().into_infer();
        assert_eq!((r.model_name.as_str(), r.model_version.as_str(), r.inputs.len()), ("m", "", 1));
        let t = &r.inputs[0];
        assert_eq!((t.name.as_str(), t.datatype.as_str(), &t.shape[..]), ("texts", "BYTES", &[2][..]));
        assert_eq!(t.contents.as_ref().unwrap().bytes_contents, [b"a".to_vec(), b"bc".to_vec()]);
        let dim = r.parameters.get("output_dim").and_then(|p| p.parameter_choice.clone());
        assert_eq!((r.parameters.len(), dim), (1, Some(ParameterChoice::Int64Param(16))));
        assert!(r.outputs.is_empty() && r.raw_input_contents.is_empty());
        assert!(parse(br#"{"model":"m","input":"a"}"#).unwrap().into_infer().parameters.is_empty());
    }

    #[test]
    fn token_rows_are_padded_on_the_right_under_a_mask() {
        let r = parse(br#"{"model":"m","input":[[5,6,7],[8],[9,10]]}"#).unwrap().into_infer();
        let read = |k: usize| {
            let t = &r.inputs[k];
            (t.name.clone(), t.datatype.clone(), t.shape.clone(), t.contents.as_ref().unwrap().int_contents.clone())
        };
        assert_eq!(read(0), ("ids".into(), "INT32".into(), vec![3, 3], vec![5, 6, 7, 8, 0, 0, 9, 10, 0]));
        assert_eq!(read(1), ("mask".into(), "INT32".into(), vec![3, 3], vec![1, 1, 1, 1, 0, 0, 1, 1, 0]));
        assert_eq!(r.inputs.len(), 2);
    }

    fn answer(dim: i64, values: &[f32]) -> ModelInferResponse {
        use crate::proto::model_infer_response::InferOutputTensor;
        ModelInferResponse {
            model_name: "tiny \"m\"".into(),
            model_version: "1".into(),
            id: String::new(),
            parameters: HashMap::from([("input_tokens".to_owned(), kserve::int(9))]),
            outputs: vec![InferOutputTensor {
                name: "vectors".into(),
                datatype: "FP32".into(),
                shape: vec![values.len() as i64 / dim.max(1), dim],
                parameters: HashMap::new(),
                contents: None,
            }],
            raw_output_contents: vec![values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>().into()],
        }
    }

    #[test]
    fn an_answer_is_written_row_by_row_in_either_encoding() {
        let resp = answer(2, &[0.5, -1.0, 0.1, 3.0]);
        assert_eq!(
            render(&resp, Encoding::Float).unwrap(),
            "{\"object\":\"list\",\"data\":[\
             {\"object\":\"embedding\",\"index\":0,\"embedding\":[0.5,-1]},\
             {\"object\":\"embedding\",\"index\":1,\"embedding\":[0.1,3]}],\
             \"model\":\"tiny \\\"m\\\"\",\"usage\":{\"prompt_tokens\":9,\"total_tokens\":9}}"
        );
        // 0.5 and -1.0 as little-endian float32: 00 00 00 3f 00 00 80 bf.
        let b64 = render(&resp, Encoding::Base64).unwrap();
        assert!(b64.contains("{\"object\":\"embedding\",\"index\":0,\"embedding\":\"AAAAPwAAgL8=\"}"), "{b64}");
        assert!(b64.contains("\"index\":1,\"embedding\":\"zczMPQAAQEA=\"}"), "{b64}");
    }

    #[test]
    fn an_answer_the_route_cannot_write_is_refused_not_guessed() {
        let says = |resp: &ModelInferResponse, encoding| format!("{:?}", render(resp, encoding).unwrap_err());
        let nan = answer(2, &[0.5, f32::NAN]);
        assert!(says(&nan, Encoding::Float).contains("row 0 holds a value JSON has no number for"));
        assert!(render(&nan, Encoding::Base64).unwrap().contains("AAAAPwAAwH8="));
        let mut other = answer(2, &[0.5, 1.0]);
        other.outputs[0].datatype = "INT8".into();
        assert!(says(&other, Encoding::Float).contains("its output is INT8 vectors"));
        let mut short = answer(2, &[0.5, 1.0]);
        short.outputs[0].shape = vec![2, 2];
        assert!(says(&short, Encoding::Float).contains("8 bytes for shape [2, 2]"));
        let mut untold = answer(2, &[0.5, 1.0]);
        untold.parameters.clear();
        assert!(says(&untold, Encoding::Float).contains("no input_tokens"));
        let mut empty = answer(2, &[0.5, 1.0]);
        empty.raw_output_contents.clear();
        assert!(says(&empty, Encoding::Float).contains("no output"));
    }
}
