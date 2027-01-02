//! The run block `centroids` as a program: every example and every text
//! through `ModelInfer` in one call, each label's example vectors
//! averaged into a centroid, and each text given the label of its
//! nearest centroid.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `example+`
/// and `text+` may repeat, `model` may not.
pub const SETTINGS: [&str; 3] = ["example+", "model", "text+"];

/// How sharply the probabilities favour the nearest label: each cosine is
/// divided by this before the softmax. The library has no default: a
/// caller picks one. The page's block opens at the same 0.1.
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
    let examples = settings.all("example").into_iter().map(example).collect::<Result<Vec<_>, _>>()?;
    if examples.is_empty() {
        return Err("the block has no example: give one or more --example 'label: sentence'".into());
    }
    let texts = settings.all("text");
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };

    // One request: the examples' sentences, then the texts, one row each.
    let sentences: Vec<&str> = examples.iter().map(|(_, sentence)| *sentence).chain(texts.iter().copied()).collect();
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

    let (width, numbers) = numbers(&answer, examples.len(), texts.len())?;
    // Keep the directions in f64 like the browser. Rounding a normalized
    // row back to f32 can break a tie before we compare the two scores.
    let mut numbers: Vec<f64> = numbers.into_iter().map(f64::from).collect();
    directions(&mut numbers, width, examples.len())?;
    let vectors: Vec<&[f64]> = numbers.chunks(width).collect();
    let (example_vectors, text_vectors) = vectors.split_at(examples.len());

    // The labels in the order each first appears, and each one's centroid:
    // the average of its examples' vectors, normalized to length 1.
    let mut labels: Vec<&str> = Vec::new();
    for (label, _) in &examples {
        if !labels.contains(label) {
            labels.push(label);
        }
    }
    let (mut counts, mut lengths, mut centroids) = (Vec::new(), Vec::new(), Vec::new());
    for label in &labels {
        let own: Vec<&[f64]> =
            examples.iter().zip(example_vectors).filter(|((l, _), _)| l == label).map(|(_, v)| *v).collect();
        let (length, normalized) = centroid(label, &own)?;
        counts.push(own.len());
        lengths.push(length);
        centroids.push(normalized);
    }

    let mut out = format!(
        "{model}: {} under {}, {}, vectors of {width} numbers\n\n",
        count(examples.len(), "example"),
        count(labels.len(), "label"),
        count(texts.len(), "text"),
    );
    out.push_str(&label_table(&labels, &counts, &lengths));
    if !texts.is_empty() {
        // Each text's cosine with each centroid: the text vectors have
        // length 1, and so do the centroids, so a dot product is a cosine.
        let rows: Vec<(&str, Vec<f64>)> = texts
            .iter()
            .zip(text_vectors)
            .map(|(text, v)| (*text, centroids.iter().map(|c| dot(v, c)).collect()))
            .collect();
        out.push('\n');
        out.push_str(&text_table(&labels, &rows));
    }
    Ok(out)
}

/// Give each input equal weight, even when the model does not normalize.
/// Refuse a missing direction before it can affect an average or a label.
pub fn directions(numbers: &mut [f64], width: usize, examples: usize) -> Result<(), String> {
    if width == 0 {
        return Err("the model returned no dimensions".into());
    }
    for (i, row) in numbers.chunks_mut(width).enumerate() {
        let norm = row.iter().map(|&x| x.powi(2)).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            let which =
                if i < examples { format!("example {}", i + 1) } else { format!("new sentence {}", i + 1 - examples) };
            return Err(format!("the vector for {which} has no direction. Edit that text or try another model."));
        }
        for x in row {
            *x /= norm;
        }
    }
    Ok(())
}

/// An example line, `label: sentence`, as its label and its sentence.
/// It splits at the first colon, so a sentence may hold colons of its own.
pub fn example(line: &str) -> Result<(&str, &str), String> {
    let form = "an example is `label: sentence`";
    let (label, sentence) = line.split_once(':').ok_or_else(|| format!("`{line}` has no colon: {form}"))?;
    let (label, sentence) = (label.trim(), sentence.trim());
    if label.is_empty() {
        return Err(format!("`{line}` has no label before its colon: {form}"));
    }
    if sentence.is_empty() {
        return Err(format!("`{line}` has no sentence after its colon: {form}"));
    }
    Ok((label, sentence))
}

/// The average of some vectors: in each dimension, the sum of the numbers
/// divided by how many vectors there are.
pub fn mean(vectors: &[&[f64]]) -> Vec<f64> {
    let mut sums = vec![0.0f64; vectors.first().map_or(0, |v| v.len())];
    for vector in vectors {
        for (sum, x) in sums.iter_mut().zip(vector.iter()) {
            *sum += *x;
        }
    }
    sums.iter().map(|sum| sum / vectors.len() as f64).collect()
}

/// A label's centroid: the average of its examples' vectors, normalized to
/// length 1, and the length the average had before. Examples a model
/// answers with zeros average to zeros, which point nowhere and cannot
/// be normalized: that label is refused by name.
pub fn centroid(label: &str, vectors: &[&[f64]]) -> Result<(f64, Vec<f64>), String> {
    let average = mean(vectors);
    let length = length(&average);
    if !length.is_finite() {
        return Err(format!("the vectors of `{label}`'s examples hold a number that is not finite"));
    }
    if length == 0.0 {
        return Err(format!(
            "the examples of `{label}` average to a vector of length 0: give `{label}` a sentence the model has words for"
        ));
    }
    Ok((length, average.iter().map(|x| x / length).collect()))
}

/// The length of a vector: the square root of the sum of its squares.
pub fn length(vector: &[f64]) -> f64 {
    vector.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The dot product of a text's vector with a centroid: the sum of the
/// products of their numbers. With both of length 1 it is their cosine.
pub fn dot(vector: &[f64], centroid: &[f64]) -> f64 {
    vector.iter().zip(centroid).map(|(x, c)| *x * c).sum()
}

/// The nearest label, and its probability by the softmax of `cosines`
/// divided by [`TEMPERATURE`]. The largest cosine is taken away from each
/// first, which leaves the probabilities as they are and keeps `exp` from
/// overflowing. On a tie the first label wins.
pub fn winner(cosines: &[f64]) -> (usize, f64) {
    let mut best = 0;
    for (i, cosine) in cosines.iter().enumerate() {
        if *cosine > cosines[best] {
            best = i;
        }
    }
    let total: f64 = cosines.iter().map(|c| ((c - cosines[best]) / TEMPERATURE).exp()).sum();
    // The winner's own term is exp(0), which is 1.
    (best, 1.0 / total)
}

/// The labels with how many examples each has and the length of its
/// average before it was normalized, one row each.
pub fn label_table(labels: &[&str], counts: &[usize], lengths: &[f64]) -> String {
    let w = labels.iter().map(|label| label.chars().count()).fold("label".len(), usize::max);
    let mut out = format!("{:<w$}  examples  length\n", "label");
    for ((label, count), length) in labels.iter().zip(counts).zip(lengths) {
        out.push_str(&format!("{label:<w$}  {count:>8}  {length:>6.3}\n"));
    }
    out
}

/// One row per text: its cosine with each label's centroid, the
/// winner's probability, the winner and the text. A column is as wide as its
/// label or its widest number, so the columns line up.
pub fn text_table(labels: &[&str], rows: &[(&str, Vec<f64>)]) -> String {
    let cells: Vec<Vec<String>> = rows.iter().map(|(_, c)| c.iter().map(|x| format!("{x:.3}")).collect()).collect();
    let widths: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(i, label)| cells.iter().map(|row| row[i].len()).fold(label.chars().count(), usize::max))
        .collect();
    let w = labels.iter().map(|label| label.chars().count()).fold("label".len(), usize::max);
    let mut out = String::new();
    for (label, width) in labels.iter().zip(&widths) {
        out.push_str(&format!("{label:>width$}  "));
    }
    out.push_str(&format!("probability  {:<w$}  text\n", "label"));
    for ((text, cosines), row) in rows.iter().zip(&cells) {
        for (cell, width) in row.iter().zip(&widths) {
            out.push_str(&format!("{cell:>width$}  "));
        }
        let (best, probability) = winner(cosines);
        out.push_str(&format!("{probability:>11.3}  {:<w$}  {text}\n", labels[best]));
    }
    if rows.iter().any(|(_, scores)| {
        let best = winner(scores).0;
        scores.iter().filter(|score| **score == scores[best]).count() > 1
    }) {
        out.push_str("An exact tie goes to the first of the tied labels in the examples.\n");
    }
    out
}

/// `1 text`, `2 texts`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}

/// The width of the answer's vectors, and their numbers in one row: the
/// examples' vectors first, then the texts'. The answer has one output,
/// `vectors`, of shape [sentences, width], as four-byte floats (`FP32`),
/// raw little-endian bytes or a list of floats. This is `numbers` from
/// `embed.rs`, which a lesson quotes whole, so it is not shared.
pub fn numbers(answer: &ModelInferResponse, examples: usize, texts: usize) -> Result<(usize, Vec<f32>), String> {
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
    if rows != examples + texts {
        return Err(format!(
            "expected one vector per sentence, received {rows} vectors for {examples} examples and {texts} texts"
        ));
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
