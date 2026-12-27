//! The run block `normalize` as a program: the text and every query
//! through `AnalyzeDocumentProgressive` with the same normalization
//! steps. Each step makes a copy of the text, a view, from the one
//! before. It prints how many queries each view has, and where each
//! query of the last view is, there and in the text as sent. The walk
//! back is the library's own (`Alignment` in `turbo-analysis`).

use turbo_analysis::{Alignment, DocumentGraph, Span, ViewRecord};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{AnalyzePipelineRequest, DocumentGraphResponse, OffsetMode, TypedResultOptions};
use turbo_manual_examples::{Answer, Settings, finish};
use turbo_unicode::{GeneralCategory, category::general_category};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 4] = ["normalize-query", "query+", "step+", "text+"];

/// The step every step of this block is, or is named under.
pub const STEP: &str = "turbo:normalize";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = text_of(settings)?;
    let queries = queries_of(settings)?;
    let steps = steps_of(settings)?;
    let too = match settings.one("normalize-query") {
        None | Some("yes") => true,
        Some("no") => false,
        Some(other) => {
            let why = "yes puts each query through the steps, no looks for it as typed";
            return Err(format!("--normalize-query `{other}` is not yes or no: {why}").into());
        }
    };
    let server = settings.server();
    let views = normalized(&server, &text, &steps).await?;
    // For each query, what is looked for in each view.
    let mut sought = Vec::with_capacity(queries.len());
    for query in &queries {
        sought.push(if too {
            let own = normalized(&server, query, &steps).await?;
            own.into_iter().map(|view| view.text.unwrap_or_default()).collect()
        } else {
            vec![query.clone(); views.len()]
        });
    }
    Ok(printed(&steps, &views, &queries, &sought)?)
}

/// The views of `text`: the text as sent, then one view for each step,
/// each with its edits to the view before it. The text and every query
/// go through this one function, so they get the same steps.
pub async fn normalized(
    server: &str,
    text: &str,
    steps: &[String],
) -> Result<Vec<ViewRecord>, Box<dyn std::error::Error>> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.into(),
        steps: steps.to_vec(),
        // Each step makes one view, so this asks for the last one.
        typed_result: Some(TypedResultOptions {
            view: steps.len() as u32,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = analyzed(server, request).await?;
    let graph = DocumentGraph::from_bytes(&answer.graph)?;
    Ok(in_order(graph.views, steps.len())?)
}

/// The views when there is one for each step, each made from the one
/// before it.
fn in_order(views: Vec<ViewRecord>, steps: usize) -> Result<Vec<ViewRecord>, String> {
    let chain = views.len() == steps + 1
        && views.iter().all(|view| view.text.is_some())
        && views.windows(2).all(|two| two[1].parent.as_ref() == Some(&two[0].instance));
    if chain { Ok(views) } else { Err("the answer has not one view for each step, each made from the last".into()) }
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

/// The queries of the block's `query` lines, each with its escapes read.
pub fn queries_of(settings: &Settings) -> Result<Vec<String>, String> {
    let lines = settings.all("query");
    if lines.is_empty() {
        return Err("the block has no query: give one or more --query 'words'".into());
    }
    Ok(lines.iter().map(|line| unescaped(line)).collect())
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

/// Every place `text` has the bytes of `query`, left to right, none
/// overlapping another. A query the steps left nothing of has none.
pub fn places(text: &str, query: &str) -> Vec<Span> {
    if query.is_empty() {
        return Vec::new();
    }
    text.match_indices(query).map(|(at, found)| Span::new(at as u32, (at + found.len()) as u32)).collect()
}

/// Keep the query on one line and show whitespace that a table can hide.
fn query_label(query: &str) -> String {
    let mut label = String::new();
    let mut chars = query.chars().peekable();
    let mut after_space = false;
    while let Some(c) = chars.next() {
        let plain = c == ' ' && !label.is_empty() && !after_space && !matches!(chars.peek(), None | Some(' '));
        if !plain && (c.is_whitespace() || c.is_control() || c == '\\' || general_category(c) == GeneralCategory::Cf) {
            label.push_str(&format!("\\u{{{:X}}}", c as u32));
        } else {
            label.push(c);
        }
        after_space = c == ' ';
    }
    label
}

/// The program's printout. `sought[q][v]` is what query `q` is in view `v`.
fn printed(
    steps: &[String],
    views: &[ViewRecord],
    queries: &[String],
    sought: &[Vec<String>],
) -> Result<String, String> {
    let text = |v: usize| views[v].text.as_deref().unwrap_or_default();
    let edits: usize = views.iter().map(|view| view.edits.len()).sum();
    let mut out = format!(
        "{} sent, {} made with {}\n\n",
        count(text(0).len(), "byte"),
        count(steps.len(), "view"),
        count(edits, "edit")
    );
    let mut rows = vec![["bytes", "edits", "found", "view"].map(str::to_owned)];
    for (v, view) in views.iter().enumerate() {
        let found = (0..queries.len()).filter(|&q| !places(text(v), &sought[q][v]).is_empty()).count();
        let (made, name) = match v {
            0 => (String::new(), "as sent"),
            _ => (view.edits.len().to_string(), steps[v - 1].rsplit(':').next().unwrap_or_default()),
        };
        let found = format!("{found} of {}", queries.len());
        rows.push([text(v).len().to_string(), made, found, name.to_owned()]);
    }
    out.push_str(&table(&rows, [true, true, false, false]));
    // The alignment of each view to the one before it.
    let alignments: Vec<Alignment> =
        views[1..].iter().map(|view| Alignment::from_edits(view.edits.clone())).collect::<Result<_, _>>()?;
    let last = views.len() - 1;
    let mut rows = vec![["last view", "text sent", "query"].map(str::to_owned)];
    for (query, forms) in queries.iter().zip(sought) {
        let found = places(text(last), &forms[last]);
        if found.is_empty() {
            rows.push(["not found".to_owned(), String::new(), query_label(query)]);
        }
        for span in found {
            let sent = alignments.iter().rev().fold(span, |s, alignment| alignment.span_to_parent(s));
            rows.push([range(span), range(sent), query_label(query)]);
        }
    }
    out.push('\n');
    out.push_str(&table(&rows, [true, true, false]));
    Ok(out)
}

/// `5..7`, as a table writes a span.
fn range(span: Span) -> String {
    format!("{}..{}", span.start, span.end)
}

/// Rows, the headings first, in columns two spaces apart, each as wide
/// as its widest cell and right-aligned where `right` says so. The last
/// column is not padded.
fn table<const N: usize>(rows: &[[String; N]], right: [bool; N]) -> String {
    let widths: [usize; N] = std::array::from_fn(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0));
    let mut out = String::new();
    for row in rows {
        for (c, cell) in row.iter().enumerate() {
            let pad = " ".repeat(widths[c] - cell.chars().count());
            let gap = if c == 0 { "" } else { "  " };
            match (right[c], c + 1 == N) {
                (true, _) => out.push_str(&format!("{gap}{pad}{cell}")),
                (false, false) => out.push_str(&format!("{gap}{cell}{pad}")),
                (false, true) => out.push_str(&format!("{gap}{cell}")),
            }
        }
        out.push('\n');
    }
    out
}

/// `1 byte`, `2 bytes`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
