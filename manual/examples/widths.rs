//! Which passage wins when the question has a prompt, the vector is
//! shorter or the pooling changes? Each column comes from ModelInfer.
use std::error::Error;

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::infer_parameter::ParameterChoice::{Int64Param, StringParam};
use turbo_client::proto::model_infer_request::InferRequestedOutputTensor;
use turbo_client::proto::{InferParameter, ModelInferRequest, ModelMetadataRequest};
use turbo_manual_examples::book::{Model, cosine, floats, table, texts_input, wide};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

pub const SETTINGS: [&str; 3] = ["model", "query", "text+"];
pub const MODEL: &str = "snowflake-arctic-embed-m-v1.5";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

/// Only a question gets the query prompt. Ask for unit vectors at the
/// chosen width, even when the model's default would be different.
pub fn request(name: &str, texts: &[&str], prompt: bool, width: usize, mean: bool) -> ModelInferRequest {
    let role = if prompt { "PROMPT_QUERY" } else { "PROMPT_NONE" };
    let pooling = if mean { "POOLING_MEAN" } else { "POOLING_CLS" };
    let options = [
        ("truncate", StringParam("TRUNCATE_NONE".into())),
        ("prompt_role", StringParam(role.into())),
        ("pooling", StringParam(pooling.into())),
        ("output_dim", Int64Param(width as i64)),
        ("normalize", StringParam("NORMALIZE_L2".into())),
    ];
    ModelInferRequest {
        model_name: name.into(),
        parameters: options
            .into_iter()
            .map(|(k, v)| (k.into(), InferParameter { parameter_choice: Some(v) }))
            .collect(),
        inputs: vec![texts_input(texts)],
        outputs: vec![InferRequestedOutputTensor { name: "vectors".into(), ..Default::default() }],
        ..Default::default()
    }
}

async fn vectors(
    model: &Model,
    texts: &[&str],
    prompt: bool,
    width: usize,
    mean: bool,
) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    let answer = model.send(request(&model.name, texts, prompt, width, mean)).await?;
    let rows = floats(&answer, texts.len())?;
    if rows.iter().any(|row| row.len() != width || row.iter().any(|x| !x.is_finite()) || row.iter().all(|x| *x == 0.0))
    {
        return Err("expected a finite, nonzero vector of the requested width for each text".into());
    }
    Ok(rows)
}

/// Competition ranking: equal scores have the same place, before rounding.
pub fn scores(query: &[f32], docs: &[Vec<f32>]) -> Vec<String> {
    let values: Vec<_> = docs.iter().map(|row| cosine(wide(query), wide(row))).collect();
    values
        .iter()
        .map(|s| {
            let rank = 1 + values.iter().filter(|v| *v > s).count();
            format!("{s:.4} (#{rank})")
        })
        .collect()
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let name = settings.one("model").unwrap_or(MODEL);
    let query = settings.one("query").ok_or("give a question with --query")?;
    let docs = settings.all("text");
    if !(2..=6).contains(&docs.len()) || query.trim().is_empty() || docs.iter().any(|t| t.trim().is_empty()) {
        return Err("give a question and two to six nonempty passages".into());
    }
    let server = settings.server();
    let mut client = GrpcInferenceServiceClient::connect(server.clone()).await?;
    let meta =
        client.model_metadata(ModelMetadataRequest { name: name.into(), ..Default::default() }).await?.into_inner();
    let property = |k: &str| meta.properties.get(k).map(String::as_str).unwrap_or_default();
    let prefix = property("model_info.prefix_query");
    let batch = property("session_info.max_batch").parse().unwrap_or(0);
    if property("model_info.dim") != "768"
        || !property("model_info.output_dims").split(',').any(|x| x == "256")
        || prefix.is_empty()
    {
        return Err("load an embedding model with a query prompt and widths 768 and 256".into());
    }
    let model = Model { server, name: name.into(), per_call: batch };
    if docs.len() + 1 > batch {
        return Err(format!("this run needs a session batch of at least {}", docs.len() + 1).into());
    }

    let mut all = vec![query];
    all.extend_from_slice(&docs);
    let plain = vectors(&model, &all, false, 768, false).await?;
    let prompted = vectors(&model, &[query], true, 768, false).await?;
    let short = vectors(&model, &docs, false, 256, false).await?;
    let question = vectors(&model, &[query], true, 256, false).await?;
    let mean = vectors(&model, &docs, false, 768, true).await?;
    let pooled = vectors(&model, &[query], true, 768, true).await?;
    let columns = [
        scores(&plain[0], &plain[1..]),
        scores(&prompted[0], &plain[1..]),
        scores(&question[0], &short),
        scores(&pooled[0], &mean),
    ];
    let rows: Vec<_> = docs
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let mut row = vec![cell(text)];
            row.extend(columns.iter().map(|c| c[i].clone()));
            row
        })
        .collect();
    let matrix = table(&["Passage", "Plain 768", "Prompt 768", "Prompt 256", "Mean 768"], &rows, 0);
    Ok(format!("Question: {}\nWith the prompt: {}{}\n\n{matrix}", cell(query), cell(prefix), cell(query)))
}
