//! The run block `offsets` as a program: the text through
//! `AnalyzeDocumentProgressive` with the step that finds the words,
//! three times, the words' places asked for once in UTF-8 bytes, once in
//! UTF-16 units and once in code points. It prints every word with its
//! place in all three, the unit the block asks for marked with `*`.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{AnalyzePipelineRequest, OffsetMode, TypedDocumentResult, TypedResultOptions};
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["offsets", "text+"];

/// The step that finds the words. It needs no model.
pub const WORDS: &str = "turbo-tokenize:uax29-untyped";

/// The three units, in the order the table shows them: the setting's
/// value, the column's heading and the server's name for it.
pub const UNITS: [(&str, &str, OffsetMode); 3] = [
    ("utf8", "bytes", OffsetMode::Utf8),
    ("utf16", "UTF-16", OffsetMode::Utf16),
    ("code-point", "code points", OffsetMode::CodePoint),
];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let asked = unit_of(settings)?;
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    // The same call in each unit: only the unit of the answer's places differs.
    let mut columns: Vec<Vec<(u32, u32)>> = Vec::with_capacity(UNITS.len());
    let mut words: Vec<String> = Vec::new();
    for (k, (_, heading, mode)) in UNITS.iter().enumerate() {
        let request = AnalyzePipelineRequest {
            doc_id: "lesson".into(),
            text: text.clone(),
            steps: vec![WORDS.into()],
            typed_result: Some(TypedResultOptions { view: 0, offsets: *mode as i32, ..Default::default() }),
            ..Default::default()
        };
        let mut stream = client.analyze_document_progressive(request).await?.into_inner();
        let mut complete = None;
        while let Some(event) = stream.message().await? {
            if let Some(Event::Complete(answer)) = event.event {
                complete = Some(answer);
            }
        }
        let answer = complete.ok_or("the stream ended without its final answer")?;
        let typed = answer.typed.as_ref().ok_or("the answer has no typed projection")?;
        let spans = spans(typed)?;
        let read: Vec<String> = spans.iter().map(|&s| slice(&typed.raw_text, *mode, s)).collect::<Result<_, _>>()?;
        if k == 0 {
            words = read;
        } else if read != words {
            return Err(format!("the answer in bytes and the answer in {heading} do not hold the same words").into());
        }
        columns.push(spans);
    }

    let mut out = format!(
        "{} in {}, {}, {}\n",
        count(words.len(), "word", "words"),
        count(text.len(), "byte", "bytes"),
        count(text.encode_utf16().count(), "UTF-16 unit", "UTF-16 units"),
        count(text.chars().count(), "code point", "code points"),
    );
    if words.is_empty() {
        return Ok(out);
    }
    out.push('\n');
    let headings: Vec<String> = UNITS
        .iter()
        .enumerate()
        .map(|(k, (_, heading, _))| if k == asked { format!("{heading} *") } else { (*heading).to_owned() })
        .chain(["word".to_owned()])
        .collect();
    let rows: Vec<Vec<String>> = (0..words.len())
        .map(|i| {
            let mut row: Vec<String> = columns.iter().map(|c| format!("{}..{}", c[i].0, c[i].1)).collect();
            row.push(words[i].clone());
            row
        })
        .collect();
    out.push_str(&table(&headings, &rows));
    Ok(out)
}

/// The text the block's `text` lines stand for: each line with its
/// escapes read, the lines joined by line breaks.
pub fn text_of(settings: &Settings) -> Result<String, String> {
    let lines = settings.all("text");
    if lines.is_empty() {
        return Err("the block has no text: give one or more --text 'line'".into());
    }
    Ok(lines.iter().map(|line| unescaped(line)).collect::<Vec<_>>().join("\n"))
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

/// Which of `UNITS` the block asks for: `offsets`, or `utf16` when it is
/// left out.
pub fn unit_of(settings: &Settings) -> Result<usize, String> {
    let value = settings.one("offsets").unwrap_or("utf16");
    UNITS.iter().position(|(name, _, _)| *name == value).ok_or_else(|| {
        format!("--offsets `{value}` is not utf16, utf8 or code-point: it is the unit the words' places are counted in")
    })
}

/// Each word's place, from its first span's start to its last's end.
fn spans(typed: &TypedDocumentResult) -> Result<Vec<(u32, u32)>, String> {
    let all: Vec<_> = typed.layers.iter().filter(|l| l.id == "turbo:tokens").collect();
    let layer = all.iter().find(|l| l.instance.is_empty()).or(all.first());
    let layer = layer.ok_or("the answer has no turbo:tokens layer")?;
    let mut out = Vec::with_capacity(layer.annotations.len());
    for a in &layer.annotations {
        match (a.spans.first(), a.spans.last()) {
            (Some(first), Some(last)) => out.push((first.start, last.end)),
            _ => return Err("a word has no span".into()),
        }
    }
    Ok(out)
}

/// What units `[start, end)` of `text` hold, counted in `mode`.
pub fn slice(text: &str, mode: OffsetMode, (start, end): (u32, u32)) -> Result<String, String> {
    let (s, e) = (start as usize, end as usize);
    let held = match mode {
        OffsetMode::Utf8 => text.get(s..e).map(str::to_owned),
        OffsetMode::Utf16 => {
            let units: Vec<u16> = text.encode_utf16().collect();
            units.get(s..e).and_then(|u| String::from_utf16(u).ok())
        }
        OffsetMode::CodePoint => {
            (e >= s && e <= text.chars().count()).then(|| text.chars().skip(s).take(e - s).collect())
        }
    };
    held.ok_or_else(|| format!("{start}..{end} is not a place in the text counted in {}", mode.as_str_name()))
}

/// Columns of places right-aligned, at least eight wide, two spaces
/// apart, then the word, unpadded.
pub fn table(headings: &[String], rows: &[Vec<String>]) -> String {
    let n = headings.len();
    let widths: Vec<usize> = (0..n - 1)
        .map(|c| rows.iter().map(|r| r[c].chars().count()).fold(headings[c].chars().count().max(8), usize::max))
        .collect();
    let line = |cells: Vec<&str>| {
        let mut parts: Vec<String> =
            cells[..n - 1].iter().zip(&widths).map(|(cell, w)| format!("{cell:>w$}")).collect();
        parts.push(cells[n - 1].to_owned());
        format!("{}\n", parts.join("  "))
    };
    let mut out = line(headings.iter().map(String::as_str).collect());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// `1 word`, `14 words`.
fn count(n: usize, one: &str, many: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{n} {many}") }
}
