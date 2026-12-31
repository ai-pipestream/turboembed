//! The run block `values` as a program: the text through
//! `AnalyzeDocumentProgressive` with the six steps that find numbers,
//! amounts of money, quantities, dates, the document date and times. It
//! prints a summary line and one row for each mention: a stretch of
//! text that overlapping annotations share, with the values each step
//! found in it, one column for each kind of value.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, DocumentGraphResponse, OffsetMode, TypedAnnotation, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 1] = ["text+"];

/// The six steps the block runs, in the order it sends them. None of
/// them needs a model.
pub const STEPS: [&str; 6] = [
    "turbo-numeric:numbers",
    "turbo-numeric:money",
    "turbo-numeric:quantities",
    "turbo-numeric:temporal",
    "turbo-numeric:document-date",
    "turbo-grammar:times",
];

/// The layer the document date is written to. It has no column.
pub const DOCUMENT_DATE: &str = "turbo:document-date";

/// The five kinds of value: the layer each is read from, and the
/// table's column for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Number,
    Money,
    Quantity,
    Date,
    Time,
}

impl Kind {
    pub const ALL: [Kind; 5] = [Kind::Number, Kind::Money, Kind::Quantity, Kind::Date, Kind::Time];

    /// The layer the step writes.
    pub fn layer(self) -> &'static str {
        match self {
            Kind::Number => "turbo:numbers",
            Kind::Money => "turbo:money",
            Kind::Quantity => "turbo:quantities",
            Kind::Date => "turbo:temporal",
            Kind::Time => "turbo:times",
        }
    }

    /// The table's column heading.
    pub fn column(self) -> &'static str {
        match self {
            Kind::Number => "number",
            Kind::Money => "money",
            Kind::Quantity => "quantity",
            Kind::Date => "date",
            Kind::Time => "time",
        }
    }

    /// How the summary line counts annotations of this kind.
    pub fn counted(self, n: usize) -> String {
        let (one, many) = match self {
            Kind::Number => ("number", "numbers"),
            Kind::Money => ("amount of money", "amounts of money"),
            Kind::Quantity => ("quantity", "quantities"),
            Kind::Date => ("date", "dates"),
            Kind::Time => ("time", "times"),
        };
        format!("{n} {}", if n == 1 { one } else { many })
    }
}

/// One annotation of the five layers: its kind, its bytes in the text
/// sent and its value as text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Annotation {
    pub kind: Kind,
    pub start: u32,
    pub end: u32,
    pub value: String,
}

/// A stretch of text that overlapping annotations share, and those
/// annotations in text order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mention {
    pub start: u32,
    pub end: u32,
    pub annotations: Vec<Annotation>,
}

/// What the program reads from the answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Doc {
    pub text: String,
    pub annotations: Vec<Annotation>,
    pub date: Option<String>,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        steps: STEPS.map(str::to_owned).to_vec(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let answer = analyzed(&settings.server(), request).await?;
    Ok(Doc::read(&answer)?.printed())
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

/// The annotations of layer `id`: its default instance, or the first.
/// A step that found nothing may send no layer at all.
fn layer<'a>(typed: &'a TypedDocumentResult, id: &str) -> &'a [TypedAnnotation] {
    let all: Vec<_> = typed.layers.iter().filter(|l| l.id == id).collect();
    all.iter().find(|l| l.instance.is_empty()).or(all.first()).map_or(&[], |l| &l.annotations)
}

/// The value of an annotation as the table writes it, or why it is not
/// one of `kind`.
pub fn value_of(kind: Kind, value: Option<&Value>) -> Result<String, String> {
    Ok(match (kind, value) {
        (Kind::Number, Some(Value::Number(n))) => n.plain_value.clone(),
        (Kind::Money, Some(Value::Money(m))) => format!("{} {}", m.plain_amount, m.currency),
        (Kind::Quantity, Some(Value::Quantity(q))) => format!("{} {}", q.plain_value, q.unit),
        (Kind::Date, Some(Value::Temporal(t))) => t.iso.clone(),
        (Kind::Time, Some(Value::Time(t))) if t.timex.is_empty() => "no value".into(),
        (Kind::Time, Some(Value::Time(t))) => t.timex.clone(),
        _ => return Err(format!("an annotation of {} holds another kind of value", kind.layer())),
    })
}

impl Doc {
    pub fn read(answer: &DocumentGraphResponse) -> Result<Doc, String> {
        let typed = answer.typed.as_ref().ok_or("the answer has no typed projection")?;
        let mut annotations = Vec::new();
        for kind in Kind::ALL {
            for a in layer(typed, kind.layer()) {
                // An annotation of several spans runs from its first span's start to its last span's end.
                let (Some(first), Some(last)) = (a.spans.first(), a.spans.last()) else {
                    return Err(format!("an annotation of {} has no span", kind.layer()));
                };
                let value = value_of(kind, a.value.as_ref())?;
                annotations.push(Annotation { kind, start: first.start, end: last.end, value });
            }
        }
        let date = match layer(typed, DOCUMENT_DATE).first().and_then(|a| a.value.as_ref()) {
            None => None,
            Some(Value::DocumentDate(d)) => Some(d.iso.clone()),
            Some(_) => return Err(format!("the annotation of {DOCUMENT_DATE} holds another kind of value")),
        };
        Ok(Doc { text: answer.source_text.clone(), annotations, date })
    }

    /// How many annotations of `kind` there are.
    pub fn count(&self, kind: Kind) -> usize {
        self.annotations.iter().filter(|a| a.kind == kind).count()
    }

    /// The summary line, with its line break.
    pub fn summary(&self) -> String {
        let counts: Vec<String> = Kind::ALL.iter().map(|&k| k.counted(self.count(k))).collect();
        let date = match &self.date {
            Some(iso) => format!("The document date is {iso}."),
            None => "No document date was selected.".into(),
        };
        format!(
            "{} in {}: {}. {date}\n",
            plural(mentions(&self.annotations).len(), "mention"),
            plural(self.text.len(), "byte"),
            listed(&counts)
        )
    }

    /// The program's printout: the summary line, and the mentions table
    /// when there is a mention.
    pub fn printed(&self) -> String {
        let mut out = self.summary();
        let found = mentions(&self.annotations);
        if found.is_empty() {
            return out;
        }
        let mut heading = vec!["#".to_owned(), "bytes".to_owned(), "as written".to_owned()];
        heading.extend(Kind::ALL.iter().map(|k| k.column().to_owned()));
        let rows: Vec<Vec<String>> = found
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let written = self.text.get(m.start as usize..m.end as usize).unwrap_or_default();
                let mut row = vec![(i + 1).to_string(), format!("{}..{}", m.start, m.end), cell(written)];
                row.extend(Kind::ALL.iter().map(|&k| m.cell(k)));
                row
            })
            .collect();
        out.push('\n');
        out.push_str(&table(&heading, &rows));
        out
    }
}

impl Mention {
    /// The values of the annotations of `kind`, in text order, joined by
    /// `, `; empty when there is none.
    pub fn cell(&self, kind: Kind) -> String {
        let values: Vec<&str> = self.annotations.iter().filter(|a| a.kind == kind).map(|a| a.value.as_str()).collect();
        values.join(", ")
    }
}

/// The mentions of `annotations`: sorted by start, the longer first, an
/// annotation that starts before the current mention ends joins it, and
/// any other opens the next.
pub fn mentions(annotations: &[Annotation]) -> Vec<Mention> {
    let mut sorted = annotations.to_vec();
    sorted.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)).then(a.kind.cmp(&b.kind)));
    let mut out: Vec<Mention> = Vec::new();
    for a in sorted {
        match out.last_mut() {
            Some(m) if a.start < m.end => {
                m.end = m.end.max(a.end);
                m.annotations.push(a);
            }
            _ => out.push(Mention { start: a.start, end: a.end, annotations: vec![a] }),
        }
    }
    out
}

/// Rows under their headings: the first column right-aligned and at
/// least two wide, the others left-aligned, each as wide as its widest
/// cell in characters, two spaces apart, no line ending in a space.
pub fn table(heading: &[String], rows: &[Vec<String>]) -> String {
    let widths: Vec<usize> = (0..heading.len())
        .map(|c| {
            let least = if c == 0 { 2 } else { heading[c].chars().count() };
            rows.iter().map(|r| r[c].chars().count()).fold(least, usize::max)
        })
        .collect();
    let mut out = String::new();
    for row in std::iter::once(heading).chain(rows.iter().map(Vec::as_slice)) {
        let mut line = String::new();
        for (c, cell) in row.iter().enumerate() {
            let pad = " ".repeat(widths[c] - cell.chars().count());
            if c == 0 {
                line.push_str(&format!("{pad}{cell}"));
            } else {
                line.push_str(&format!("  {cell}{pad}"));
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// `a`, `a and b`, `a, b and c`.
pub fn listed(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// `1 byte`, `2 bytes`: a count and its noun, plural when it is not 1.
fn plural(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
