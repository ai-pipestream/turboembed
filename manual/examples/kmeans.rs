//! The run block `kmeans` as a program: every text through `ModelInfer`
//! in one call, then spherical k-means over the vectors with the
//! library's own trainer, `train_voronoi_centroids`, and each text listed
//! under the cluster whose centroid is nearest to it.

use turbo_analysis::ModelRef;
use turbo_analysis_embed::{VoronoiCentroids, VoronoiOptions, train_voronoi_centroids};
use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, the others may not.
pub const SETTINGS: [&str; 5] = ["k", "model", "restarts", "seed", "text+"];

/// The temperature of the softmax a caller may take over a text's cosines
/// to the trained centroids. The trainer stores it with them and this
/// program prints no probabilities, so it changes nothing here.
pub const TEMPERATURE: f64 = 0.1;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let k = whole(settings, "k", 3, "k is how many clusters, 1 or more")?;
    if k == 0 {
        return Err("--k `0` asks for no clusters: k is how many clusters, 1 or more".into());
    }
    let k = usize::try_from(k).map_err(|_| format!("--k `{k}` is more clusters than this machine can count"))?;
    let seed = whole(settings, "seed", 1, "the seed is a whole number, 0 or more")?;
    let restarts = whole(settings, "restarts", 50, "restarts is how many seeds to compare, 0 for none")?;
    let texts = settings.all("text");
    if texts.is_empty() {
        return Err("the block has no text: give one or more --text 'sentence'".into());
    }
    if texts.len() < k {
        return Err(format!(
            "{} cannot fill {}: give at least as many texts as clusters, or a smaller --k",
            count(texts.len(), "text"),
            count(k, "cluster")
        )
        .into());
    }
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };

    // One request: the texts, one row each.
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

    // The library trains the centroids. It normalizes each row itself. It
    // names the clusters `cell_0`, `cell_1` and so on, after the Voronoi
    // cell around each centroid.
    let trained = train(&model, width, &numbers, k, seed)?;
    let names = trained.label_centroids().tags().labels();
    // Each text's cluster is the one `route_top_probes` puts first: the
    // centroid nearest by cosine, the first one on a tie.
    let mut rows: Vec<(usize, f64, &str)> = Vec::with_capacity(texts.len());
    for (vector, text) in numbers.chunks(width).zip(&texts) {
        let (cluster, cosine) = trained.route_top_probes(vector, 1)?[0];
        rows.push((cluster as usize, f64::from(cosine), text));
    }
    // By cluster in the clusters' order, and in the order given within one.
    rows.sort_by_key(|(cluster, _, _)| *cluster);
    let rows: Vec<(&str, f64, &str)> =
        rows.iter().map(|(cluster, cosine, text)| (&*names[*cluster], *cosine, *text)).collect();

    let mut out = format!(
        "{model}: {}, vectors of {width} numbers, {} from seed {seed}\n\n",
        count(texts.len(), "text"),
        count(k, "cluster"),
    );
    out.push_str(&table(&rows));
    out.push('\n');
    out.push_str(&clusters_line(trained.cluster_counts(), trained.mean_cosine()));
    if restarts > 0 {
        let mut means = Vec::new();
        for seed in 1..=restarts {
            means.push(train(&model, width, &numbers, k, seed)?.mean_cosine());
        }
        out.push_str(&seeds_line(&means));
    }
    Ok(out)
}

/// The library's spherical k-means over the rows of `numbers`, `k` clusters
/// from `seed`, with the trainer's own 25 iterations at most.
pub fn train(model: &str, width: usize, numbers: &[f32], k: usize, seed: u64) -> Result<VoronoiCentroids, String> {
    let model = ModelRef { id: model.to_owned(), revision: String::new(), sha256: String::new() };
    let options = VoronoiOptions {
        num_centroids: k,
        max_iters: 0,
        seed,
        tag_set_name: "cells".to_owned(),
        temperature: TEMPERATURE,
    };
    train_voronoi_centroids(model, width, numbers, &options)
}

/// The whole number a setting holds, or `default` when it is left out. A
/// value that is not one is refused with what the setting is for.
pub fn whole(settings: &Settings, key: &str, default: u64, what: &str) -> Result<u64, String> {
    match settings.one(key) {
        None => Ok(default),
        Some(value) => value.trim().parse().map_err(|_| format!("--{key} `{value}` is not a whole number: {what}")),
    }
}

/// One row per text: its cluster, its cosine with that cluster's centroid
/// and the text. A column is as wide as its heading or its widest value, so the
/// columns line up.
pub fn table(rows: &[(&str, f64, &str)]) -> String {
    let cosines: Vec<String> = rows.iter().map(|(_, cosine, _)| format!("{cosine:.3}")).collect();
    let w = rows.iter().map(|(cluster, _, _)| cluster.chars().count()).fold("cluster".len(), usize::max);
    let c = cosines.iter().map(String::len).fold("cosine".len(), usize::max);
    let mut out = format!("{:<w$}  {:>c$}  text\n", "cluster", "cosine");
    for ((cluster, _, text), cosine) in rows.iter().zip(&cosines) {
        out.push_str(&format!("{cluster:<w$}  {cosine:>c$}  {text}\n"));
    }
    out
}

/// How many texts each cluster has, from the trainer, and the mean cosine
/// of the texts with their own clusters' centroids.
pub fn clusters_line(counts: &[u64], mean: f64) -> String {
    let start = match counts {
        [one] => format!("1 cluster of {}", count(*one as usize, "text")),
        [first @ .., last] => {
            let first: Vec<String> = first.iter().map(u64::to_string).collect();
            format!("clusters of {} and {last} texts", first.join(", "))
        }
        [] => "no clusters".to_owned(),
    };
    format!("{start}, mean cosine {mean:.3}\n")
}

/// The seeds 1 to `means.len()` compared: the largest mean cosine, the
/// first seed that reaches it and how many do. A seed reaches it when its
/// mean cosine is within 1e-9 of it, so seeds that find the same
/// clusters from different starts count together.
pub fn seeds_line(means: &[f64]) -> String {
    let best = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let reach = |mean: &f64| (best - mean).abs() <= 1e-9;
    let first = means.iter().position(reach).map_or(0, |i| i + 1);
    let reached = means.iter().filter(|mean| reach(mean)).count();
    format!(
        "seeds 1 to {}: the best mean cosine is {best:.3}, first at seed {first}, reached by {}\n",
        means.len(),
        count(reached, "seed")
    )
}

/// `1 text`, `2 texts`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}

/// The width of the answer's vectors, and their numbers in one row. The
/// answer has one output, `vectors`, of shape [texts, width], as
/// four-byte floats (`FP32`), raw little-endian bytes or a list of
/// floats. This is `numbers` from `centroids.rs`, with the texts alone,
/// so this program can be copied without it.
pub fn numbers(answer: &ModelInferResponse, texts: usize) -> Result<(usize, Vec<f32>), String> {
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
    if rows != texts {
        return Err(format!("expected one vector per text, received {rows} vectors for {texts} texts"));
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
