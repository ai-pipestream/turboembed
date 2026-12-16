//! The run block `embed` as a program: each text through `ModelInfer`
//! on a served embedding model, then the cosine between every pair of
//! vectors.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest};
use turbo_manual_examples::{Answer, Settings, finish, first_served};

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    let server = settings.server();
    let texts = settings.all("text");
    // The model the block names, or the first embedding model served.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => first_served(&server, "TASK_EMBED").await?,
    };

    // One request: the model, and one `texts` tensor with a row per text.
    let request = ModelInferRequest {
        model_name: model.clone(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![texts.len() as i64],
            contents: Some(InferTensorContents {
                bytes_contents: texts.iter().map(|text| text.as_bytes().to_vec()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut client = GrpcInferenceServiceClient::connect(server).await?;
    let answer = client.model_infer(request).await?.into_inner();

    // One output, `vectors`, of shape [texts, width]. Its numbers come as
    // raw little-endian bytes, or as a list of floats.
    let output = answer.outputs.first().ok_or("the answer holds no output")?;
    let width = *output.shape.get(1).ok_or("the output is not a matrix")? as usize;
    let numbers: Vec<f32> = match answer.raw_output_contents.first() {
        Some(raw) if !raw.is_empty() => {
            raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        }
        _ => output.contents.as_ref().map(|contents| contents.fp32_contents.clone()).unwrap_or_default(),
    };
    let vectors: Vec<&[f32]> = numbers.chunks(width.max(1)).collect();

    let many = if vectors.len() == 1 { "vector" } else { "vectors" };
    let mut out = format!("{model}: {} {many} of {width} numbers\n", vectors.len());
    for a in &vectors {
        let row: Vec<String> = vectors.iter().map(|b| format!("{:.3}", cosine(a, b))).collect();
        out.push_str(&row.join("  "));
        out.push('\n');
    }
    Ok(out)
}

/// The cosine of the angle between two vectors: 1 when they point the
/// same way, 0 when they are unrelated.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (length(a) * length(b))
}
