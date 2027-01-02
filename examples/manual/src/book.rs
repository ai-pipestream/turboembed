//! What the `recall` and `quantize` examples share: the sentences of a
//! sample text, the ranges int8 is calibrated with, and the vectors of
//! many texts in three forms.

use std::error::Error;
use std::time::Duration;

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::{InferInputTensor, InferRequestedOutputTensor};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{AnalyzePipelineRequest, TypedResultOptions};
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse, ModelMetadataRequest};

use crate::{Settings, default_embed_model};

/// The step that splits a text into sentences by rules, with no model.
pub const SPLIT: &str = "turbo-sentdetect:rules";

/// The outputs that one run of the model answers with: the vectors as
/// they are, their int8 codes, and their signs as bits.
pub const FORMS: [&str; 3] = ["vectors", "vectors_int8", "vectors_ubinary"];

/// The most texts that go in one call, when the model takes so many.
pub const MOST_TEXTS: usize = 1000;

/// How often a call is sent while every session of the model is in use,
/// and how long the program waits after the first time.
const TRIES: u32 = 8;
const PAUSE: Duration = Duration::from_millis(250);

/// The largest answer these examples read: 256 MiB. The answer for a
/// whole book can be more than the client's default limit of 4 MiB.
pub const MAX_MESSAGE: usize = 256 << 20;

/// The sentences of `text`, each on one line.
pub async fn sentences(server: &str, text: String) -> Result<Vec<String>, Box<dyn Error>> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        steps: vec![SPLIT.into()],
        typed_result: Some(TypedResultOptions::default()),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?.max_decoding_message_size(MAX_MESSAGE);
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    let typed = complete.and_then(|answer| answer.typed).ok_or("the stream ended without its final answer")?;
    let layer = typed.layers.iter().find(|layer| layer.id == "turbo:sentences").ok_or("the answer has no sentences")?;
    let sentences: Vec<String> = layer
        .annotations
        .iter()
        .filter_map(|annotation| match &annotation.value {
            Some(Value::Sentence(sentence)) => Some(one_line(&sentence.text)),
            _ => None,
        })
        .collect();
    if sentences.is_empty() { Err("the text has no sentence to search".into()) } else { Ok(sentences) }
}

/// A text on one line: every line break in it is a space.
pub fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// At most `most` of `sentences`, evenly spaced from the first one on.
pub fn evenly(sentences: &[String], most: usize) -> Vec<&str> {
    let take = sentences.len().min(most);
    (0..take).map(|i| sentences[i * sentences.len() / take].as_str()).collect()
}

/// The lowest and the highest value of each dimension, over the vectors
/// that int8 is calibrated on.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranges {
    pub low: Vec<f32>,
    pub high: Vec<f32>,
}

impl Ranges {
    pub fn of(vectors: &[Vec<f32>]) -> Ranges {
        let width = vectors.first().map_or(0, Vec::len);
        let mut ranges = Ranges { low: vec![f32::INFINITY; width], high: vec![f32::NEG_INFINITY; width] };
        for vector in vectors {
            for (d, &x) in vector.iter().enumerate() {
                ranges.low[d] = ranges.low[d].min(x);
                ranges.high[d] = ranges.high[d].max(x);
            }
        }
        ranges
    }

    /// How wide one of the 255 steps of dimension `d` is, divided in
    /// `f32` as the server divides.
    pub fn step(&self, d: usize) -> f32 {
        let step = (self.high[d] - self.low[d]) / 255.0;
        if step == 0.0 { 1.0 } else { step }
    }

    /// The value that `code` stands for in dimension `d`: the middle of
    /// its step. 127 is past the last step and stands for the highest
    /// value. A range with one value in it has nothing but that value.
    pub fn value(&self, d: usize, code: i8) -> f64 {
        if code == 127 || self.high[d] == self.low[d] {
            return f64::from(self.high[d]);
        }
        f64::from(self.low[d]) + (f64::from(code) + 128.5) * f64::from(self.step(d))
    }

    /// The values that a row of codes stands for.
    pub fn values(&self, codes: &[i8]) -> Vec<f64> {
        codes.iter().enumerate().map(|(d, &code)| self.value(d, code)).collect()
    }
}

/// The vectors of some texts in three forms, one row for each text.
#[derive(Debug, Default, PartialEq)]
pub struct Forms {
    pub truncated: usize,
    pub float32: Vec<Vec<f32>>,
    pub int8: Vec<Vec<i8>>,
    pub binary: Vec<Vec<u8>>,
}

/// An embedding model and the server that serves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    pub server: String,
    pub name: String,
    /// How many texts go in one call.
    pub per_call: usize,
}

impl Model {
    /// The model that the block names, or the server's default embedding
    /// model. Its metadata says how many texts it takes in one call: the
    /// server refuses a call with more.
    pub async fn of(settings: &Settings) -> Result<Model, Box<dyn Error>> {
        let server = settings.server();
        let name = match settings.one("model") {
            Some(name) => name.to_owned(),
            None => default_embed_model(&server).await?,
        };
        let mut client = GrpcInferenceServiceClient::connect(server.clone()).await?;
        let request = ModelMetadataRequest { name: name.clone(), ..Default::default() };
        let metadata = client.model_metadata(request).await?.into_inner();
        let takes = metadata.properties.get("session_info.max_batch").and_then(|n| n.parse().ok());
        let per_call = takes.filter(|&n| n > 0).unwrap_or(MOST_TEXTS).min(MOST_TEXTS);
        Ok(Model { server, name, per_call })
    }

    /// The vectors of `texts` as they are, in float32.
    pub async fn vectors(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
        let mut out = Vec::with_capacity(texts.len());
        for texts in texts.chunks(self.per_call) {
            let answer = self.infer(vec![texts_input(texts)], &FORMS[..1]).await?;
            out.extend(floats(&answer, texts.len())?);
        }
        Ok(out)
    }

    /// The vectors of `texts` as float32, int8 and binary. The model runs
    /// once for a text, and the server makes both small forms from its
    /// vector: int8 with `ranges`, binary from the signs.
    pub async fn forms(&self, texts: &[&str], ranges: &Ranges) -> Result<Forms, Box<dyn Error>> {
        let mut out = Forms::default();
        for texts in texts.chunks(self.per_call) {
            let answer = self.infer(vec![texts_input(texts), ranges_input(ranges)], &FORMS).await?;
            if let Some(turbo_client::proto::infer_parameter::ParameterChoice::Int64Param(n)) =
                answer.parameters.get("truncated_rows").and_then(|p| p.parameter_choice.as_ref())
            {
                out.truncated += usize::try_from(*n)?;
            }
            out.float32.extend(floats(&answer, texts.len())?);
            let codes = rows(&answer, FORMS[1], "INT8", texts.len())?;
            out.int8.extend(codes.into_iter().map(|row| row.iter().map(|&b| b.cast_signed()).collect::<Vec<i8>>()));
            let bits = rows(&answer, FORMS[2], "UINT8", texts.len())?;
            out.binary.extend(bits.into_iter().map(<[u8]>::to_vec));
        }
        Ok(out)
    }

    /// One call of `ModelInfer` that asks for `outputs` by name. A server
    /// has few sessions of a model and refuses a call while all of them
    /// are in use, so the program waits a little and sends it again.
    async fn infer(
        &self,
        inputs: Vec<InferInputTensor>,
        outputs: &[&str],
    ) -> Result<ModelInferResponse, Box<dyn Error>> {
        let named = |name: &&str| InferRequestedOutputTensor { name: (*name).to_owned(), ..Default::default() };
        let request = ModelInferRequest {
            model_name: self.name.clone(),
            inputs,
            outputs: outputs.iter().map(named).collect(),
            ..Default::default()
        };
        self.send(request).await
    }

    /// Send a prepared inference request with the same busy retry as an ordinary embedding.
    pub async fn send(&self, request: ModelInferRequest) -> Result<ModelInferResponse, Box<dyn Error>> {
        let client = GrpcInferenceServiceClient::connect(self.server.clone()).await?;
        let mut client = client.max_decoding_message_size(MAX_MESSAGE);
        let mut tried = 1;
        loop {
            match client.model_infer(request.clone()).await {
                Err(why) if tried < TRIES && why.message().contains("TURBO_E_BUSY") => {
                    tokio::time::sleep(PAUSE * tried).await;
                    tried += 1;
                }
                answer => return Ok(answer?.into_inner()),
            }
        }
    }
}

/// The input `texts`.
pub fn texts_input(texts: &[&str]) -> InferInputTensor {
    let bytes_contents = texts.iter().map(|text| text.as_bytes().to_vec()).collect();
    InferInputTensor {
        name: "texts".into(),
        datatype: "BYTES".into(),
        shape: vec![texts.len() as i64],
        contents: Some(InferTensorContents { bytes_contents, ..Default::default() }),
        ..Default::default()
    }
}

/// The input `int8_ranges`: every lowest value, then every highest.
fn ranges_input(ranges: &Ranges) -> InferInputTensor {
    let fp32_contents = [ranges.low.as_slice(), ranges.high.as_slice()].concat();
    InferInputTensor {
        name: "int8_ranges".into(),
        datatype: "FP32".into(),
        shape: vec![2, ranges.low.len() as i64],
        contents: Some(InferTensorContents { fp32_contents, ..Default::default() }),
        ..Default::default()
    }
}

/// The rows of the output `vectors`.
pub fn floats(answer: &ModelInferResponse, texts: usize) -> Result<Vec<Vec<f32>>, String> {
    let rows = rows(answer, FORMS[0], "FP32", texts)?;
    Ok(rows.into_iter().map(|row| row.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()).collect())
}

/// The bytes of the output `name`, one row for each text.
fn rows<'a>(answer: &'a ModelInferResponse, name: &str, datatype: &str, texts: usize) -> Result<Vec<&'a [u8]>, String> {
    let at = answer.outputs.iter().position(|output| output.name == name);
    let at = at.ok_or_else(|| format!("the answer has no output `{name}`"))?;
    let output = &answer.outputs[at];
    if output.datatype != datatype {
        return Err(format!("the output `{name}` is {}, and this program reads {datatype}", output.datatype));
    }
    let raw = answer.raw_output_contents.get(at).map_or(&[][..], |raw| raw.as_ref());
    if output.shape.first() != Some(&(texts as i64)) || raw.is_empty() || !raw.len().is_multiple_of(texts) {
        return Err(format!("the output `{name}` has the shape {:?} for {texts} texts", output.shape));
    }
    Ok(raw.chunks_exact(raw.len() / texts).collect())
}

/// The cosine for two directions. Zero is a fallback for a missing
/// direction. Check for that case before reporting a score.
pub fn cosine(a: impl IntoIterator<Item = f64>, b: impl IntoIterator<Item = f64>) -> f64 {
    let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.into_iter().zip(b) {
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 { 0.0 } else { dot / (aa * bb).sqrt() }
}

/// A float32 vector's numbers as the `f64` they are compared in.
pub fn wide(vector: &[f32]) -> impl Iterator<Item = f64> {
    vector.iter().map(|&x| f64::from(x))
}

/// A whole number with a comma between every three digits.
pub fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Rows under their headings. Every column is aligned on the right, but
/// for the column `left`.
pub fn table(headings: &[&str], rows: &[Vec<String>], left: usize) -> String {
    let headings: Vec<String> = headings.iter().map(|h| (*h).to_owned()).collect();
    let lines = || std::iter::once(&headings).chain(rows);
    let widths: Vec<usize> =
        (0..headings.len()).map(|c| lines().map(|row| row[c].chars().count()).max().unwrap_or(0)).collect();
    let mut out = String::new();
    for row in lines() {
        let cell =
            |(c, w): (usize, &usize)| if c == left { format!("{:<w$}", row[c]) } else { format!("{:>w$}", row[c]) };
        let cells: Vec<String> = widths.iter().enumerate().map(cell).collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_takes_sentences_evenly_spaced_through_the_text() {
        let all: Vec<String> = (0..10).map(|i| i.to_string()).collect();
        assert_eq!(evenly(&all, 4), ["0", "2", "5", "7"]);
        assert_eq!(evenly(&all[..3], 100), ["0", "1", "2"]);
        assert!(evenly(&[], 4).is_empty());
    }

    #[test]
    fn a_range_is_the_lowest_and_the_highest_value_of_a_dimension() {
        let ranges = Ranges::of(&[vec![1.0, -2.0], vec![-1.0, 4.0], vec![0.0, 0.0]]);
        assert_eq!(ranges, Ranges { low: vec![-1.0, -2.0], high: vec![1.0, 4.0] });
    }

    /// The code of `x` by the server's rule (`core/src/quantize.rs`).
    fn code(x: f32, ranges: &Ranges, d: usize) -> i8 {
        (((x - ranges.low[d]) / ranges.step(d)).floor().clamp(0.0, 255.0) as i32 - 128) as i8
    }

    #[test]
    fn a_code_stands_for_the_middle_of_its_step_and_past_an_end_for_that_end() {
        let ranges = Ranges { low: vec![-0.5], high: vec![0.25] };
        let half = 0.501 * f64::from(ranges.step(0));
        for i in 0..=100 {
            let x = (-0.5 + 0.0075 * i as f32).min(0.25);
            let back = ranges.value(0, code(x, &ranges, 0));
            assert!((back - f64::from(x)).abs() <= half, "{x} reads back as {back}");
        }
        assert_eq!((code(9.0, &ranges, 0), ranges.value(0, 127)), (127, 0.25));
        assert_eq!(code(-9.0, &ranges, 0), -128);
        assert!((ranges.value(0, -128) + 0.5).abs() <= half);
        let one = Ranges { low: vec![0.25], high: vec![0.25] };
        assert_eq!((one.step(0), one.values(&[-128])), (1.0, vec![0.25]));
    }

    #[test]
    fn a_cosine_is_of_directions_and_zeros_have_none() {
        assert_eq!(cosine([3.0, 4.0], [6.0, 8.0]), 1.0);
        assert_eq!(cosine([1.0, 0.0], [0.0, 2.0]), 0.0);
        assert_eq!(cosine(wide(&[0.0, 0.0]), [1.0, 1.0]), 0.0);
        assert!((cosine([3.0, 4.0], [4.0, 3.0]) - 0.96).abs() < 1e-12);
    }

    #[test]
    fn numbers_are_grouped_by_three_digits() {
        assert_eq!([0, 999, 1000, 44_576, 1_426_432].map(grouped), ["0", "999", "1,000", "44,576", "1,426,432"]);
    }

    #[test]
    fn a_table_is_aligned_on_the_right_but_for_one_column() {
        let rows = [vec!["1.00".to_owned(), "a cat".to_owned()], vec!["0.5".to_owned(), "tarts".to_owned()]];
        assert_eq!(table(&["int8", "query"], &rows, 1), "int8  query\n1.00  a cat\n 0.5  tarts\n");
    }
}
