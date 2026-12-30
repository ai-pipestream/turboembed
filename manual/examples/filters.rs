//! The run block `filters` as a program: the query through
//! `AnalyzeQuery`, with the day given as today when there is one. It
//! prints a summary line with the free text, which is what is left for
//! a search engine to match as words, and one row for each filter the
//! server made from a value in the query.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::query_structured_filter_proto::Payload;
use turbo_client::proto::result::{AnalyzeQueryRequest, AnalyzeQueryResponse, QueryStructuredFilterProto};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 2] = ["query", "today"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let request = request_of(settings)?;
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let answer = client.analyze_query(request).await?.into_inner();
    Ok(printed(&answer))
}

/// The request the block sends: the query, and `reference_date_iso`
/// only when `today` is given and not empty.
pub fn request_of(settings: &Settings) -> Result<AnalyzeQueryRequest, String> {
    let query = settings.one("query").ok_or("the block has no query: give --query 'text'")?;
    let today = settings.one("today").map(str::trim).unwrap_or_default();
    Ok(AnalyzeQueryRequest { query: query.to_owned(), reference_date_iso: today.to_owned(), ..Default::default() })
}

/// A filter's row: `#`, `bytes`, `as written`, `comparison`, `kind`,
/// `value`, `from` and `until`.
pub fn row(n: usize, f: &QueryStructuredFilterProto) -> Vec<String> {
    let (kind, value, from, until) = match &f.payload {
        Some(Payload::Money(m)) => ("money".to_owned(), format!("{} {}", m.decimal_text, m.currency), None, None),
        Some(Payload::Quantity(q)) => {
            ("quantity".to_owned(), format!("{} {}", q.written_decimal_text, q.written_unit), None, None)
        }
        Some(Payload::Temporal(t)) => {
            (t.kind.clone(), t.value_text.clone(), t.start_epoch_seconds, t.end_epoch_seconds)
        }
        Some(Payload::Place(p)) if p.country_code.is_empty() => {
            ("place".to_owned(), p.canonical_name.clone(), None, None)
        }
        Some(Payload::Place(p)) => {
            ("place".to_owned(), format!("{} ({})", p.canonical_name, p.country_code), None, None)
        }
        Some(Payload::Glossary(g)) => ("glossary".to_owned(), g.term.clone(), None, None),
        Some(Payload::Entity(e)) => {
            ("entity".to_owned(), e.canonical_name.clone().unwrap_or_else(|| e.entity_type.clone()), None, None)
        }
        None => ("unknown".to_owned(), String::new(), None, None),
    };
    let seconds = |s: Option<i64>| s.map(|s| s.to_string()).unwrap_or_default();
    vec![
        n.to_string(),
        format!("{}..{}", f.span_start, f.span_end),
        cell(&f.surface),
        f.comparison.clone(),
        kind,
        value,
        seconds(from),
        seconds(until),
    ]
}

/// The summary line, with its line break.
pub fn summary(answer: &AnalyzeQueryResponse) -> String {
    let filters = match answer.filters.len() {
        0 => "No filter.".to_owned(),
        1 => "1 filter.".to_owned(),
        n => format!("{n} filters."),
    };
    let free = if answer.free_text.is_empty() {
        "No free text.".to_owned()
    } else {
        format!("Free text: {}", cell(&answer.free_text))
    };
    format!("{filters} {free}\n")
}

/// The program's printout: the summary line, and the filters table when
/// there is a filter.
pub fn printed(answer: &AnalyzeQueryResponse) -> String {
    let mut out = summary(answer);
    if answer.filters.is_empty() {
        return out;
    }
    let heading = ["#", "bytes", "as written", "comparison", "kind", "value", "from", "until"].map(str::to_owned);
    let rows: Vec<Vec<String>> = answer.filters.iter().enumerate().map(|(i, f)| row(i + 1, f)).collect();
    out.push('\n');
    out.push_str(&table(&heading, &rows));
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
