//! The run block `recall` as a program: a sample text split into its
//! sentences, the vector of every sentence as float32, int8 and binary,
//! and for each query how many of the ten sentences that the float32
//! vectors find are also found with int8, with binary, and with binary
//! and rescoring.

use turbo_manual_examples::book::{Forms, Model, Ranges, cosine, evenly, grouped, sentences, table, wide};
use turbo_manual_examples::samples::sample;
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them: `query+` may
/// repeat, the others may not.
pub const SETTINGS: [&str; 5] = ["calibrate", "candidates", "model", "query+", "sample"];

/// How many sentences a search answers with.
pub const NEAREST: usize = 10;

/// How many sentences int8 is calibrated on when the block does not say.
pub const CALIBRATE: u32 = 100;

/// How many candidates binary takes for rescoring when the block does not say.
pub const CANDIDATES: u32 = 40;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let queries = settings.all("query");
    if queries.is_empty() {
        return Err("the block has no query: give one or more --query 'text'".into());
    }
    let calibrate = settings.whole("calibrate", "how many sentences int8 is calibrated on")?.unwrap_or(CALIBRATE);
    let candidates = settings.whole("candidates", "how many sentences are rescored")?.unwrap_or(CANDIDATES);
    let (file, text) = sample(settings)?;
    let model = Model::of(settings).await?;

    let sentences = sentences(&model.server, text).await?;
    // The ranges come first: int8 needs them.
    let sample = evenly(&sentences, calibrate as usize);
    let ranges = Ranges::of(&model.vectors(&sample).await?);
    // Then the book and the queries, each in three forms.
    let texts: Vec<&str> = sentences.iter().map(String::as_str).collect();
    let index = model.forms(&texts, &ranges).await?;
    let asked = model.forms(&queries, &ranges).await?;

    for (kind, forms) in [("query", &asked), ("sentence", &index)] {
        for (i, row) in forms.float32.iter().enumerate() {
            if row.iter().all(|v| *v == 0.) || ranges.values(&forms.int8[i]).iter().all(|v| *v == 0.) {
                return Err(format!(
                    "{kind} {} has a zero vector. Its cosine is undefined. Change the text or model and run again.",
                    i + 1
                )
                .into());
            }
        }
    }
    let candidates = (candidates as usize).min(texts.len());
    let mut note = String::new();
    if index.truncated + asked.truncated > 0 {
        note.push_str("Some sentences or queries were cut to the model's token limit. The search compares only the parts that fit.\n");
    }
    if texts.len() <= NEAREST {
        note.push_str("The whole text fits in the result list. Recall does not measure the order.\n");
    }
    if sample.len() == 1 {
        note.push_str("One calibration sentence gives every int8 dimension a constant value.\n");
    }
    let found: Vec<Found> = (0..queries.len()).map(|q| search(&index, &asked, q, &ranges, candidates)).collect();
    let width = index.float32[0].len();
    Ok(format!(
        "{file}: {} sentences, vectors of {width} dimensions from {}\n\n{}\n\
         {note}recall@{}, with int8 calibrated on {} and {} for rescoring\n\n{}",
        grouped(texts.len()),
        model.name,
        sizes(&index),
        NEAREST.min(texts.len()),
        turbo_manual_examples::lines::count(sample.len(), "sentence"),
        turbo_manual_examples::lines::count(candidates, "candidate"),
        report(&queries, &found),
    ))
}

/// How many of the `wanted` sentences, those that float32 answers with,
/// the other searches find.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Found {
    pub wanted: usize,
    pub int8: usize,
    pub binary: usize,
    pub rescored: usize,
}

/// Searches the index for query `q` in every form.
pub fn search(index: &Forms, asked: &Forms, q: usize, ranges: &Ranges, candidates: usize) -> Found {
    let cosines: Vec<f64> = index.float32.iter().map(|v| cosine(wide(v), wide(&asked.float32[q]))).collect();
    let mut right = nearest(&cosines);
    right.truncate(NEAREST);
    // Codes are not compared as they are: 3 in one dimension is another
    // value than 3 in the next. The values they stand for are.
    let query = ranges.values(&asked.int8[q]);
    let int8: Vec<f64> = index.int8.iter().map(|codes| cosine(ranges.values(codes), query.iter().copied())).collect();
    // The nearest bits are those with the fewest differences.
    let bits: Vec<f64> = index.binary.iter().map(|b| -f64::from(hamming(b, &asked.binary[q]))).collect();
    let by_bits = nearest(&bits);
    let count = |order: &[usize]| order.iter().take(NEAREST).filter(|text| right.contains(text)).count();
    Found {
        wanted: right.len(),
        int8: count(&nearest(&int8)),
        binary: count(&by_bits),
        rescored: count(&rescored(&by_bits, candidates, &cosines)),
    }
}

/// The texts from the highest score to the lowest. Texts with the same
/// score stay in their order.
pub fn nearest(scores: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order
}

/// The first `candidates` of `order`, sorted again by a better score.
pub fn rescored(order: &[usize], candidates: usize, scores: &[f64]) -> Vec<usize> {
    let mut candidates = order[..candidates.min(order.len())].to_vec();
    candidates.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    candidates
}

/// In how many dimensions two rows of bits differ.
pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// What each form takes, for one vector and for all of them.
pub fn sizes(index: &Forms) -> String {
    let row = |form: &str, bytes: usize| vec![form.to_owned(), grouped(bytes), grouped(bytes * index.float32.len())];
    let rows = [
        row("float32", size_of_val(index.float32[0].as_slice())),
        row("int8", size_of_val(index.int8[0].as_slice())),
        row("binary", size_of_val(index.binary[0].as_slice())),
    ];
    table(&["", "bytes a vector", "bytes in all"], &rows, 0)
}

/// Recall with two decimals: the share of the `wanted` sentences that are
/// found. Half a hundredth is rounded up.
pub fn recall(found: usize, wanted: usize) -> String {
    format!("{:.2}", (100.0 * found as f64 / wanted as f64).round() / 100.0)
}

/// The recall of every query, and the average when there are several.
pub fn report(queries: &[&str], found: &[Found]) -> String {
    let row = |of: &[Found], name: &str| {
        let sum = |count: fn(&Found) -> usize| of.iter().map(count).sum::<usize>();
        let wanted = sum(|f| f.wanted);
        let shares = [sum(|f| f.int8), sum(|f| f.binary), sum(|f| f.rescored)].map(|n| recall(n, wanted));
        shares.into_iter().chain([turbo_manual_examples::lines::cell(name)]).collect::<Vec<String>>()
    };
    let mut rows: Vec<Vec<String>> = found.chunks(1).zip(queries).map(|(one, query)| row(one, query)).collect();
    if found.len() > 1 {
        rows.push(row(found, "average"));
    }
    table(&["int8", "binary", "rescored", "query"], &rows, 3)
}
