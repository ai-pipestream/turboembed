//! The run block `embed` as a program: each text through `ModelInfer`
//! on a served embedding model, then the cosine between every pair of
//! vectors.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, finish, first_served};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, `model` may not.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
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

    let (width, numbers) = numbers(&answer, texts.len())?;
    let vectors: Vec<&[f32]> = numbers.chunks(width).collect();

    let many = if vectors.len() == 1 { "vector" } else { "vectors" };
    let mut out = format!("{model}: {} {many} of {width} numbers\n", vectors.len());
    for a in &vectors {
        let row: Vec<String> = vectors.iter().map(|b| format!("{:.3}", cosine(a, b))).collect();
        out.push_str(&row.join("  "));
        out.push('\n');
    }
    Ok(out)
}

/// The width of the answer's vectors, and their numbers in one row.
/// The answer has one output, `vectors`, of shape [texts, width]. Its
/// numbers come as raw little-endian bytes, or as a list of floats.
/// This program reads four-byte floats, `FP32`, and refuses another
/// datatype where it would misread it.
pub fn numbers(answer: &ModelInferResponse, texts: usize) -> Result<(usize, Vec<f32>), String> {
    let [output] = answer.outputs.as_slice() else {
        return Err(if answer.outputs.is_empty() {
            "the answer holds no output".to_owned()
        } else {
            format!("the answer holds {} outputs, and this program reads one", answer.outputs.len())
        });
    };
    if output.name != "vectors" {
        return Err(format!("the answer's output is `{}`, and this program reads `vectors`", output.name));
    }
    if output.datatype != "FP32" {
        return Err(format!("the answer's numbers are {}, and this program reads FP32", output.datatype));
    }
    let [rows, width] = output.shape.as_slice() else {
        return Err("the output is not a matrix".to_owned());
    };
    let rows = usize::try_from(*rows).map_err(|_| "invalid vector count")?;
    let width = usize::try_from(*width).map_err(|_| "invalid vector width")?;
    if rows == 0 || rows != texts {
        return Err(format!("expected one vector per text, received {rows} vectors for {texts} texts"));
    }
    if width == 0 {
        return Err("the answer's vectors have no width".to_owned());
    }
    let count = rows.checked_mul(width).ok_or("the output matrix is too large")?;
    let numbers = match answer.raw_output_contents.first() {
        Some(raw) if !raw.is_empty() => {
            let (whole, rest) = raw.as_chunks::<4>();
            if !rest.is_empty() {
                let byte = if rest.len() == 1 { "byte" } else { "bytes" };
                return Err(format!("the answer holds {} {byte} past its last whole float", rest.len()));
            }
            whole.iter().map(|b| f32::from_le_bytes(*b)).collect()
        }
        _ => output.contents.as_ref().map(|contents| contents.fp32_contents.clone()).unwrap_or_default(),
    };
    if numbers.len() != count {
        return Err(format!("the answer holds {} numbers for {rows} vectors of {width}", numbers.len()));
    }
    Ok((width, numbers))
}

/// The cosine of the angle between two vectors: 1 when they point the
/// same way, 0 when they are unrelated. A vector of zeros, which a
/// model may answer for a text with nothing in it to embed, points
/// nowhere: its cosine with any vector is 0, as on the lesson's page.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let length = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (la, lb) = (length(a), length(b));
    if la == 0.0 || lb == 0.0 { 0.0 } else { dot / (la * lb) }
}
