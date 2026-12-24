//! The run block `pairs` as a program: pairs of words through
//! `AnalyzeDocumentProgressive` with normalization steps, all the words
//! in one call. It prints for each pair the first view, the text as
//! sent or the text after a step, in which the two words are the same
//! bytes.

use turbo_analysis::{DocumentGraph, ViewRecord};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{AnalyzePipelineRequest, DocumentGraphResponse, OffsetMode, TypedResultOptions};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["pair+", "step+"];

/// The step every step of this block is, or is named under.
pub const STEP: &str = "turbo:normalize";

/// What stands between the words of the call. No normalization step
/// changes it, and `pairs_of` refuses a word that has a bar.
pub const APART: &str = " | ";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let pairs = pairs_of(settings)?;
    let steps = steps_of(settings)?;
    let words: Vec<&str> = pairs.iter().flatten().map(String::as_str).collect();
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: words.join(APART),
        steps: steps.clone(),
        typed_result: Some(TypedResultOptions {
            view: steps.len() as u32,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = analyzed(&settings.server(), request).await?;
    let views = DocumentGraph::from_bytes(&answer.graph)?.views;
    Ok(printed(&pairs, &steps, &views)?)
}

/// The final answer of `AnalyzeDocumentProgressive` for `request`.
pub async fn analyzed(
    server: &str,
    request: AnalyzePipelineRequest,
) -> Result<DocumentGraphResponse, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    Ok(complete.ok_or("the stream ended without its final answer")?)
}

/// The two words of each `pair` line: the line is split at its one `|`,
/// and each side is trimmed and then has its escapes read. A word stays
/// on one line and has no bar, not even an escaped one, nor U+FF5C, which
/// `nfkc` turns into one.
pub fn pairs_of(settings: &Settings) -> Result<Vec<[String; 2]>, String> {
    let lines = settings.all("pair");
    if lines.is_empty() {
        return Err("the block has no pair: give one or more --pair 'word | word'".into());
    }
    let pair = |line: &&str| {
        let refused = || format!("--pair `{line}` is not two words with one | between them, each on one line");
        let (one, two) = line.split_once('|').ok_or_else(refused)?;
        let words = [one, two].map(|word| unescaped(word.trim()));
        let good = |word: &String| !word.is_empty() && !word.contains(['\n', '\r', '|', '\u{ff5c}']);
        if two.contains('|') || !words.iter().all(good) {
            return Err(refused());
        }
        Ok(words)
    };
    lines.iter().map(pair).collect()
}

/// The normalization steps of the block's `step` lines, in order.
pub fn steps_of(settings: &Settings) -> Result<Vec<String>, String> {
    let steps = settings.all("step");
    if steps.is_empty() {
        return Err(format!("the block has no step: give one or more --step {STEP}"));
    }
    let named = |step: &str| step.strip_prefix(STEP).is_some_and(|rest| rest.is_empty() || rest.starts_with(':'));
    if let Some(other) = steps.iter().find(|step| !named(step)) {
        return Err(format!("--step `{other}` is not a normalization step: this block takes {STEP} and {STEP}:NAME"));
    }
    Ok(steps.into_iter().map(str::to_owned).collect())
}

/// A line as the text it stands for: `\u{AD}`, one to six hex digits in
/// braces, is the character U+00AD. A number that is no character (a
/// surrogate, or past U+10FFFF) is left as written, and so is anything
/// else.
pub fn unescaped(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find("\\u{") {
        out.push_str(&rest[..at]);
        let after = &rest[at + 3..];
        let hex = after.find('}').map(|close| &after[..close]);
        let point = hex
            .filter(|h| (1..=6).contains(&h.len()) && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|h| u32::from_str_radix(h, 16).ok())
            .and_then(char::from_u32);
        match (hex, point) {
            (Some(hex), Some(c)) => {
                out.push(c);
                rest = &after[hex.len() + 1..];
            }
            _ => {
                out.push_str("\\u{");
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The words of each view. When a step leaves nothing of a word and
/// another one tidies the spaces up, the words around it can't be told
/// apart any more, so a view with another number of words is refused.
pub fn words_of<'a>(views: &'a [ViewRecord], steps: &[String], sent: usize) -> Result<Vec<Vec<&'a str>>, String> {
    if views.len() != steps.len() + 1 {
        return Err("the answer's views are not one for each step".into());
    }
    let mut all = Vec::with_capacity(views.len());
    for (v, view) in views.iter().enumerate() {
        let after = if v == 0 { "the text as sent" } else { steps[v - 1].as_str() };
        let text = view.text.as_deref().ok_or_else(|| format!("the answer has no text for {after}"))?;
        let words: Vec<&str> = text.split(APART).collect();
        if words.len() != sent {
            let n = words.len();
            let came = if n == 1 { "1 word came back".to_owned() } else { format!("{n} words came back") };
            return Err(format!(
                "a step left nothing of a word, so the pairs can't be told apart after {after}: \
                 {sent} words were sent, and {came}"
            ));
        }
        all.push(words);
    }
    Ok(all)
}

/// The program's printout.
fn printed(pairs: &[[String; 2]], steps: &[String], views: &[ViewRecord]) -> Result<String, String> {
    let words = words_of(views, steps, 2 * pairs.len())?;
    let same = |view: &[&str], p: usize| view[2 * p] == view[2 * p + 1];
    let last = &words[words.len() - 1];
    let equal = (0..pairs.len()).filter(|&p| same(last, p)).count();
    let mut out = match (pairs.len(), equal) {
        (1, 0) => "the pair is not equal after the last step\n\n".to_owned(),
        (1, _) => "the pair is equal after the last step\n\n".to_owned(),
        (n, equal) => {
            let are = if equal == 1 { "is" } else { "are" };
            format!("{equal} of the {n} pairs {are} equal after the last step\n\n")
        }
    };
    let mut rows = vec![["bytes", "equal since", "pair"].map(str::to_owned)];
    for (p, [one, two]) in pairs.iter().enumerate() {
        let since = match words.iter().position(|view| same(view, p)) {
            None => "never",
            Some(0) => "as sent",
            Some(v) => steps[v - 1].rsplit(':').next().unwrap_or_default(),
        };
        rows.push([format!("{} and {}", one.len(), two.len()), since.to_owned(), format!("{one} | {two}")]);
    }
    let widths: [usize; 2] = std::array::from_fn(|c| rows.iter().map(|r| r[c].len()).max().unwrap_or(0));
    for [bytes, since, pair] in &rows {
        out.push_str(&format!("{bytes:>w0$}  {since:<w1$}  {pair}\n", w0 = widths[0], w1 = widths[1]));
    }
    Ok(out)
}
