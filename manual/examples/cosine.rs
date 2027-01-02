//! The run block `cosine` as a program: two texts through `ModelInfer`
//! in one call, both vectors scaled to length 1, and their cosine added
//! up dimension by dimension, with the parts of that sum kept.

use turbo_client::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_client::proto::model_infer_request::InferInputTensor;
use turbo_client::proto::{InferTensorContents, ModelInferRequest, ModelInferResponse};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish, require_directions};

/// The block's settings, as `manual/blocks.md` lists them: `text+` is
/// given twice, `model` once at most.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

/// How many groups of dimensions the sum is shown in.
pub const GROUPS: usize = 8;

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
    if texts.len() != 2 {
        let given = if texts.len() == 1 { "1 was given".to_owned() } else { format!("{} were given", texts.len()) };
        return Err(format!("the block takes exactly two --text, and {given}").into());
    }
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };

    // One request: the two texts, one row each.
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
    require_directions(&numbers, width, false)?;
    let (a, b) = numbers.split_at(width);
    let sum = sum(&unit(a), &unit(b));
    Ok(format!("{model}: 2 vectors of {width} numbers\n\n{}", report(&sum)))
}

/// The sum in its parts: the groups of dimensions with what each adds
/// and the total so far, the products by sign, how many of the largest reach
/// half the cosine (left out when the cosine is 0 or less), and the
/// cosine with its angle.
pub fn report(sum: &Sum) -> String {
    let width = sum.products.len();
    let mut out = String::new();
    // The first column holds the widest dimension number twice, or its name.
    let w = width.to_string().len();
    let p = (2 * w + 1).max("dimensions".len());
    out.push_str(&format!("{:>p$}    adds   total\n", "dimensions"));
    for group in &sum.groups {
        let dimensions = format!("{:>w$}-{:>w$}", group.from, group.to);
        out.push_str(&format!("{dimensions:>p$}  {:>6}  {:>6}\n", f3(group.sum), f3(group.total)));
    }
    out.push('\n');
    let (count, add) = sum.positive;
    let verb = if count == 1 { "adds" } else { "add" };
    out.push_str(&format!("{} positive and {verb} {}\n", products(count), f3(add)));
    let (count, add) = sum.negative;
    let verb = if count == 1 { "adds" } else { "add" };
    out.push_str(&format!("{} negative and {verb} {}\n", products(count), f3(add)));
    match sum.half {
        0 => {}
        1 => out.push_str("the largest product alone reaches half of the cosine\n"),
        n => out.push_str(&format!("the {n} largest products add up to half of the cosine\n")),
    }
    out.push_str(&format!("cosine {}, an angle of {:.1} degrees\n", f3(sum.cosine), degrees(sum.cosine)));
    out
}

/// A number to three decimals, as the page prints it: one that rounds
/// to zero prints `0.000`, never `-0.000`.
pub fn f3(x: f64) -> String {
    let text = format!("{x:.3}");
    if text == "-0.000" { "0.000".to_owned() } else { text }
}

/// `1 product is`, `2 products are`.
fn products(count: usize) -> String {
    if count == 1 { "1 product is".to_owned() } else { format!("{count} products are") }
}

/// One group of dimensions: `from` and `to` count from 1 and both belong
/// to it, `sum` is what its products add, `total` the sum up to its end.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub from: usize,
    pub to: usize,
    pub sum: f64,
    pub total: f64,
}

/// A cosine as one sum, with its parts kept.
#[derive(Debug, Clone, PartialEq)]
pub struct Sum {
    /// The two numbers in each dimension multiplied.
    pub products: Vec<f64>,
    /// The products added in order of dimension.
    pub cosine: f64,
    /// How many products are above 0, and what they add.
    pub positive: (usize, f64),
    /// How many products are below 0, and what they add.
    pub negative: (usize, f64),
    pub groups: Vec<Group>,
    /// How many of the largest products it takes for their sum to first
    /// reach half the cosine; 0 when the cosine is 0 or less.
    pub half: usize,
}

/// The sum of the products of `a` and `b` in its parts.
/// Both have length 1, so the sum is their cosine.
pub fn sum(a: &[f64], b: &[f64]) -> Sum {
    let products: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
    let (mut cosine, mut positive, mut negative) = (0.0, (0, 0.0), (0, 0.0));
    for &p in &products {
        cosine += p;
        if p > 0.0 {
            positive = (positive.0 + 1, positive.1 + p);
        } else if p < 0.0 {
            negative = (negative.0 + 1, negative.1 + p);
        }
    }
    let groups = groups(&products, GROUPS);
    let half = half(&products, cosine);
    Sum { products, cosine, positive, negative, groups, half }
}

/// The dimensions in `count` groups of equal size, the last taking the
/// rest when the width does not divide by `count`, and one group per
/// dimension when there are fewer than that.
pub fn groups(products: &[f64], count: usize) -> Vec<Group> {
    let width = products.len();
    let n = count.min(width).max(1);
    let size = width / n;
    let mut out = Vec::with_capacity(n);
    let mut total = 0.0;
    for g in 0..n {
        if width == 0 {
            break;
        }
        let from = g * size;
        let to = if g == n - 1 { width } else { from + size };
        let sum: f64 = products[from..to].iter().sum();
        total += sum;
        out.push(Group { from: from + 1, to, sum, total });
    }
    out
}

/// How many of the largest products, added largest first (equal ones in
/// order of dimension), first reach half the cosine. 0 when the cosine is 0
/// or less, where there is no half to reach.
pub fn half(products: &[f64], cosine: f64) -> usize {
    // A cosine that is not a number has no half either.
    if cosine.is_nan() || cosine <= 0.0 {
        return 0;
    }
    let mut order: Vec<usize> = (0..products.len()).collect();
    order.sort_by(|&i, &j| products[j].partial_cmp(&products[i]).unwrap_or(std::cmp::Ordering::Equal));
    let mut added = 0.0;
    for (k, &dimension) in order.iter().enumerate() {
        added += products[dimension];
        if added >= cosine / 2.0 {
            return k + 1;
        }
    }
    order.len()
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

/// The angle in degrees whose cosine is `cosine`, held to [-1, 1] first
/// where rounding leaves it a hair past either end.
pub fn degrees(cosine: f64) -> f64 {
    cosine.clamp(-1.0, 1.0).acos().to_degrees()
}

/// The width of the answer's vectors, and their numbers in one row. The
/// answer has one output, `vectors`, of shape [texts, width], as
/// four-byte floats (`FP32`), raw little-endian bytes or a list of
/// floats. This is `numbers` from `embed.rs`, which a lesson quotes
/// whole, so it is not shared.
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
