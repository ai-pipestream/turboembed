//! The run block `tokens` as a program: one text through
//! `AnalyzeDocumentProgressive` with three steps, the sentences, the
//! words and the subwords a model reads, all three as spans in UTF-8
//! bytes. It prints how many of each there are, a table of the
//! sentences with the words and subwords in each, and a table of the
//! words with the subwords the server gives to each.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, OffsetMode, TypedAnnotation, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, `model` may not.
pub const SETTINGS: [&str; 2] = ["model", "text+"];

/// The three steps: the sentences and the words need no model, the
/// subwords are the model's own.
pub const STEPS: [&str; 3] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:subwords"];

/// One word: its bytes and the sentence the server puts it in, from 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Word {
    pub start: u32,
    pub end: u32,
    pub sentence: Option<u32>,
}

/// One subword: its bytes, its id in the model's vocabulary and the
/// word the server gives it to, from 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Subword {
    pub start: u32,
    pub end: u32,
    pub id: i32,
    pub word: Option<u32>,
}

/// The three layers of the answer, in text order, and the text their
/// places are in.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Cut {
    pub text: String,
    pub sentences: Vec<(u32, u32)>,
    pub words: Vec<Word>,
    pub subwords: Vec<Subword>,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let server = settings.server();
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(model) => model.to_owned(),
        None => default_embed_model(&server).await?,
    };
    let cut = analyzed(&server, &model, &text).await?;
    if cut.text != text {
        return Err("the answer's text is not the text that was sent".into());
    }
    Ok(printout(&model, &cut)?)
}

/// The one call, read to its final answer, and the three layers of it.
pub async fn analyzed(server: &str, model: &str, text: &str) -> Result<Cut, Box<dyn std::error::Error>> {
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.to_owned(),
        steps: STEPS.map(str::to_owned).to_vec(),
        model: model.to_owned(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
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
    Ok(cut_of(typed)?)
}

/// The sentences, words and subwords of a typed answer.
pub fn cut_of(typed: &TypedDocumentResult) -> Result<Cut, String> {
    let mut cut = Cut { text: typed.raw_text.clone(), ..Default::default() };
    for a in layer(typed, "turbo:sentences") {
        cut.sentences.push(span(a, "sentence")?);
    }
    for a in layer(typed, "turbo:tokens") {
        let (start, end) = span(a, "word")?;
        let sentence = match &a.value {
            Some(Value::Token(token)) => token.sentence_index,
            _ => None,
        };
        cut.words.push(Word { start, end, sentence });
    }
    for a in layer(typed, "turbo:subwords") {
        let (start, end) = span(a, "subword")?;
        let Some(Value::Subword(subword)) = &a.value else {
            return Err(format!("the subword at {start}..{end} has no id"));
        };
        cut.subwords.push(Subword { start, end, id: subword.vocab_id, word: subword.token_index });
    }
    Ok(cut)
}

/// The annotations of the layer `id`: its default instance, or the
/// first; none when the answer has no such layer.
fn layer<'t>(typed: &'t TypedDocumentResult, id: &str) -> &'t [TypedAnnotation] {
    let all: Vec<_> = typed.layers.iter().filter(|l| l.id == id).collect();
    let found = all.iter().find(|l| l.instance.is_empty()).or(all.first());
    found.map_or(&[], |l| l.annotations.as_slice())
}

/// An annotation's place, from its first span's start to its last's end.
fn span(a: &TypedAnnotation, what: &str) -> Result<(u32, u32), String> {
    match (a.spans.first(), a.spans.last()) {
        (Some(first), Some(last)) => Ok((first.start, last.end)),
        _ => Err(format!("a {what} has no span")),
    }
}

/// Two places overlap when each starts before the other ends.
pub fn overlap((s1, e1): (u32, u32), (s2, e2): (u32, u32)) -> bool {
    s1 < e2 && s2 < e1
}

/// What the program prints for `cut`, made with the tokenizer of `model`.
pub fn printout(model: &str, cut: &Cut) -> Result<String, String> {
    let read = |start: u32, end: u32| {
        cut.text.get(start as usize..end as usize).ok_or_else(|| format!("{start}..{end} is not a place in the text"))
    };
    let mut out = format!(
        "{}, {} and {} in {}, with the tokenizer of {model}\n\n",
        count(cut.sentences.len(), "sentence", "sentences"),
        count(cut.words.len(), "word", "words"),
        count(cut.subwords.len(), "subword", "subwords"),
        count(cut.text.len(), "byte", "bytes"),
    );
    // Words and subwords by overlap with each sentence's bytes.
    let sentences: Vec<Vec<String>> = (cut.sentences.iter().enumerate())
        .map(|(i, &(start, end))| {
            let words = cut.words.iter().filter(|w| overlap((w.start, w.end), (start, end))).count();
            let subwords = cut.subwords.iter().filter(|p| overlap((p.start, p.end), (start, end))).count();
            vec![(i + 1).to_string(), format!("{start}..{end}"), words.to_string(), subwords.to_string()]
        })
        .collect();
    out.push_str(&table(&["sentence", "bytes", "words", "subwords"], &sentences, &[]));
    out.push('\n');
    // The subwords the server gives to each word, after any subword that
    // reaches into it but is given to another word, in round brackets.
    let mut words: Vec<Vec<String>> = Vec::with_capacity(cut.words.len());
    for (i, w) in cut.words.iter().enumerate() {
        let mut subwords = Vec::new();
        let into = |p: &&Subword| p.word != Some(i as u32) && overlap((p.start, p.end), (w.start, w.end));
        for p in cut.subwords.iter().filter(into) {
            subwords.push(format!("({} {})", read(p.start, p.end)?, p.id));
        }
        for p in cut.subwords.iter().filter(|p| p.word == Some(i as u32)) {
            subwords.push(format!("{} {}", read(p.start, p.end)?, p.id));
        }
        words.push(vec![
            (i + 1).to_string(),
            w.sentence.map_or("-".to_owned(), |s| (s + 1).to_string()),
            format!("{}..{}", w.start, w.end),
            read(w.start, w.end)?.to_owned(),
            if subwords.is_empty() { "none".to_owned() } else { subwords.join(", ") },
        ]);
    }
    out.push_str(&table(&["word", "sentence", "bytes", "text", "subwords"], &words, &[3, 4]));
    let mut loose = Vec::new();
    for p in cut.subwords.iter().filter(|p| p.word.is_none()) {
        loose.push(format!("{} {} at {}..{}", read(p.start, p.end)?, p.id, p.start, p.end));
    }
    if !loose.is_empty() {
        out.push_str(&format!("\nsubwords the server gave to no word: {}\n", loose.join(", ")));
    }
    Ok(out)
}

/// A heading and rows, each column as wide as its widest value counted
/// in cells, two spaces apart. A column in `left` is aligned left
/// and padded, unless it is the last; every other column is aligned
/// right. Each line ends with a line break and no space before it.
pub fn table(headings: &[&str], rows: &[Vec<String>], left: &[usize]) -> String {
    let n = headings.len();
    let widths: Vec<usize> =
        (0..n).map(|c| rows.iter().map(|r| cells(&r[c])).fold(cells(headings[c]), usize::max)).collect();
    let line = |row: &[&str]| {
        let parts: Vec<String> = (row.iter().zip(&widths).enumerate())
            .map(|(c, (cell, &w))| {
                let pad = " ".repeat(w - cells(cell));
                match (left.contains(&c), c + 1 == n) {
                    (true, true) => (*cell).to_owned(),
                    (true, false) => format!("{cell}{pad}"),
                    (false, _) => format!("{pad}{cell}"),
                }
            })
            .collect();
        format!("{}\n", parts.join("  "))
    };
    let mut out = line(headings);
    for row in rows {
        out.push_str(&line(&row.iter().map(String::as_str).collect::<Vec<_>>()));
    }
    out
}

/// How many cells of a terminal a text takes: a wide character (kana,
/// kanji, hangul, full-width forms and the wide emoji, the ranges the
/// page's picture draws two cells wide) takes two, a combining mark
/// none, any other character one.
pub fn cells(text: &str) -> usize {
    const WIDE: [(u32, u32); 14] = [
        (0x1100, 0x115F),
        (0x2E80, 0x303E),
        (0x3041, 0x33FF),
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xA000, 0xA4CF),
        (0xAC00, 0xD7A3),
        (0xF900, 0xFAFF),
        (0xFE30, 0xFE4F),
        (0xFF00, 0xFF60),
        (0xFFE0, 0xFFE6),
        (0x1F300, 0x1F64F),
        (0x1F900, 0x1F9FF),
        (0x20000, 0x3FFFD),
    ];
    // The combining marks of the Latin, Cyrillic, Hebrew and Arabic
    // blocks and of the symbols: the page draws every mark in no cell.
    const MARKS: [(u32, u32); 5] =
        [(0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x064B, 0x065F), (0x20D0, 0x20FF)];
    let within = |c: u32, ranges: &[(u32, u32)]| ranges.iter().any(|&(a, b)| (a..=b).contains(&c));
    text.chars()
        .map(|c| match c as u32 {
            c if within(c, &WIDE) => 2,
            c if within(c, &MARKS) => 0,
            _ => 1,
        })
        .sum()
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
/// braces, is the character U+00AD, as on the page. A number that is no
/// character is left as written, and so is anything else.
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

/// `1 subword`, `51 subwords`.
fn count(n: usize, one: &str, many: &str) -> String {
    if n == 1 { format!("1 {one}") } else { format!("{n} {many}") }
}
