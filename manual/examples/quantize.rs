//! The run block `quantize` as a program: the vector of one text as
//! float32, int8 and binary from one call, with int8 calibrated on
//! sentences of a sample text. It prints the first dimensions, then
//! those whose value is outside its range, and the cosine between the
//! vector and its int8 codes read back.

use turbo_manual_examples::book::{Model, Ranges, cosine, evenly, sentences, table, wide};
use turbo_manual_examples::samples::sample;
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 4] = ["calibrate", "model", "sample", "text"];

/// How many sentences int8 is calibrated on when the block does not say.
pub const CALIBRATE: u32 = 100;

/// How many dimensions the first table has: their bits are one byte.
pub const FIRST: usize = 8;

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let text = settings.one("text").ok_or("the block has no text: give --text 'text'")?;
    let calibrate = settings.whole("calibrate", "how many sentences int8 is calibrated on")?.unwrap_or(CALIBRATE);
    let (file, book) = sample(settings)?;
    let model = Model::of(settings).await?;

    let sentences = sentences(&model.server, book).await?;
    let sample = evenly(&sentences, calibrate as usize);
    let ranges = Ranges::of(&model.vectors(&sample).await?);
    // One call, one run of the model, three forms of the same vector.
    let forms = model.forms(&[text], &ranges).await?;
    let (vector, codes, bits) = (&forms.float32[0], &forms.int8[0], &forms.binary[0]);
    let text = turbo_manual_examples::lines::cell(text);
    let note = if forms.truncated > 0 { "The model cut the text to its token limit.\n" } else { "" };
    Ok(format!(
        "{note}\"{text}\": {} dimensions from {}\nint8 calibrated on {} of {file}\n\n{}",
        vector.len(),
        model.name,
        turbo_manual_examples::lines::count(sample.len(), "sentence"),
        report(vector, codes, bits, &ranges),
    ))
}

/// The first dimensions, those outside their range, and the cosine.
pub fn report(vector: &[f32], codes: &[i8], bits: &[u8], ranges: &Ranges) -> String {
    let first: Vec<usize> = (0..vector.len().min(FIRST)).collect();
    let outside: Vec<usize> =
        (0..vector.len()).filter(|&d| vector[d] < ranges.low[d] || vector[d] > ranges.high[d]).collect();
    let mut out = dimensions(&first, vector, codes, bits, ranges);
    match outside.len() {
        0 => out.push_str("\nevery value is inside its range\n"),
        n => {
            let are = if n == 1 { "is outside its" } else { "are outside their" };
            out.push_str(&format!("\n{n} of the {} values {are} range\n\n", vector.len()));
            out.push_str(&dimensions(&outside, vector, codes, bits, ranges));
        }
    }
    let values = ranges.values(codes);
    if vector.iter().all(|x| *x == 0.) || values.iter().all(|x| *x == 0.) {
        out.push_str("\nThe cosine is undefined because one or both vectors are zero.\n");
    } else {
        let back = cosine(wide(vector), values);
        out.push_str(&format!("\ncosine with the int8 codes read back: {back:.4}\n"));
    }
    out
}

/// One row for each dimension in `at`, numbered from 1.
fn dimensions(at: &[usize], vector: &[f32], codes: &[i8], bits: &[u8], ranges: &Ranges) -> String {
    let row = |&d: &usize| {
        vec![
            (d + 1).to_string(),
            f4(f64::from(vector[d])),
            f4(f64::from(ranges.low[d])),
            f4(f64::from(ranges.high[d])),
            codes[d].to_string(),
            f4(ranges.value(d, codes[d])),
            bit(bits, d).to_string(),
        ]
    };
    let headings = ["dimension", "float32", "lowest", "highest", "int8", "reads back", "bit"];
    table(&headings, &at.iter().map(row).collect::<Vec<_>>(), headings.len())
}

/// The bit of dimension `d`: the first dimension is the top bit of the
/// first byte.
pub fn bit(bits: &[u8], d: usize) -> u8 {
    bits[d / 8] >> (7 - d % 8) & 1
}

/// A number to four decimals, as the page prints it: one that rounds to
/// zero prints `0.0000`, never `-0.0000`.
pub fn f4(x: f64) -> String {
    let text = format!("{x:.4}");
    if text == "-0.0000" { "0.0000".to_owned() } else { text }
}
