//! The run block `nearest` as a program: the query and every text
//! through `ModelInfer` in one call, every vector scaled to length 1,
//! and the texts ranked by their cosine to the query.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish, require_directions};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, `model` and `query` may not.
pub const SETTINGS: [&str; 3] = ["model", "query", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it. A second `--query` is refused here too.
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let Some(query) = settings.one("query") else {
        return Err("the block has no query: give one --query 'sentence'".into());
    };
    let texts = settings.all("text");
    if texts.is_empty() {
        return Err("the block has no text: give one or more --text 'sentence'".into());
    }
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };

    // One request: the query first, then the texts, one row each.
    let sentences: Vec<&str> = std::iter::once(query).chain(texts.iter().copied()).collect();
    let request = ModelInferRequest {
        model_name: model.clone(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![sentences.len() as i64],
            contents: Some(InferTensorContents {
                bytes_contents: sentences.iter().map(|text| text.as_bytes().to_vec()).collect(),
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut client = GrpcInferenceServiceClient::connect(server).await?;
    let answer = client.model_infer(request).await?.into_inner();

    let (width, numbers) = numbers(&answer, sentences.len())?;
    require_directions(&numbers, width, true)?;
    let vectors: Vec<Vec<f64>> = numbers.chunks(width).map(unit).collect();
    let (query_vector, text_vectors) = vectors.split_first().ok_or("the answer holds no vector")?;

    // Both vectors have length 1, so their dot product is their cosine.
    let cosines: Vec<f64> = text_vectors.iter().map(|v| dot(query_vector, v)).collect();
    let texts_noun = if texts.len() == 1 { "text" } else { "texts" };
    let mut out = format!("{model}: 1 query and {} {texts_noun}, vectors of {width} numbers\n\n", texts.len());
    out.push_str(&table(&texts, &cosines));
    Ok(out)
}

/// The texts nearest first, one row each: the rank, the cosine to the
/// query, the angle in degrees and the text.
pub fn table(texts: &[&str], cosines: &[f64]) -> String {
    let mut out = "rank  cosine  angle  text\n".to_owned();
    for (rank, i) in ranking(cosines).into_iter().enumerate() {
        let cosine = cosines[i];
        out.push_str(&format!("{:>4}  {:>6}  {:>5.1}  {}\n", rank + 1, f3(cosine), degrees(cosine), texts[i]));
    }
    out
}

/// A number to three decimals, as the page prints it: one that rounds
/// to zero prints `0.000`, never `-0.000`.
pub fn f3(x: f64) -> String {
    let text = format!("{x:.3}");
    if text == "-0.000" { "0.000".to_owned() } else { text }
}

/// Scale a nonzero vector to length 1. The program refuses a row
/// of zeros before calling this helper, which would leave it unchanged.
pub fn unit(vector: &[f32]) -> Vec<f64> {
    let length = vector.iter().map(|x| f64::from(*x) * f64::from(*x)).sum::<f64>().sqrt();
    if length == 0.0 {
        return vec![0.0; vector.len()];
    }
    vector.iter().map(|x| f64::from(*x) / length).collect()
}

/// The sum of the products: the dot product.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The angle in degrees whose cosine is `cosine`. Rounding can leave a
/// cosine a hair past 1 or -1, where `acos` has no answer, so it is
/// held to [-1, 1] first.
pub fn degrees(cosine: f64) -> f64 {
    cosine.clamp(-1.0, 1.0).acos().to_degrees()
}

/// The texts' places, nearest first. The sort is stable, so of two
/// texts with the same cosine the earlier one comes first.
pub fn ranking(cosines: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cosines.len()).collect();
    order.sort_by(|&a, &b| cosines[b].partial_cmp(&cosines[a]).unwrap_or(std::cmp::Ordering::Equal));
    order
}

/// The width of the answer's vectors, and their numbers in one row: the
/// query's vector first, then the texts'. The answer has one output,
/// `vectors`, of shape [sentences, width], as four-byte floats (`FP32`),
/// raw little-endian bytes or a list of floats. This is `numbers` from
/// `embed.rs`, which a lesson quotes whole, so it is not shared.
pub fn numbers(answer: &ModelInferResponse, sentences: usize) -> Result<(usize, Vec<f32>), String> {
    let [output] = answer.outputs.as_slice() else {
        return Err(format!("the answer holds {} outputs, and this program reads one", answer.outputs.len()));
    };
    if output.name != "vectors" || output.datatype != "FP32" {
        return Err(format!(
            "the answer's output is `{}` of {}: this program reads `vectors` of FP32",
            output.name, output.datatype
        ));
    }
    let [rows, width] = output.shape.as_slice() else {
        return Err("the output is not a matrix".to_owned());
    };
    let (rows, width) = (usize::try_from(*rows).unwrap_or(0), usize::try_from(*width).unwrap_or(0));
    if rows != sentences {
        return Err(format!("expected one vector per sentence, received {rows} vectors for {sentences} sentences"));
    }
    if width == 0 {
        return Err("the answer's vectors have no width".to_owned());
    }
    let numbers: Vec<f32> = match answer.raw_output_contents.first() {
        Some(raw) if !raw.is_empty() => {
            let (whole, rest) = raw.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(format!("the answer holds {} bytes past its last whole float", rest.len()));
            }
            whole.iter().map(|b| f32::from_le_bytes(*b)).collect()
        }
        _ => output.contents.as_ref().map(|contents| contents.fp32_contents.clone()).unwrap_or_default(),
    };
    if Some(numbers.len()) != rows.checked_mul(width) {
        return Err(format!("the answer holds {} numbers for {rows} vectors of {width}", numbers.len()));
    }
    Ok((width, numbers))
}
