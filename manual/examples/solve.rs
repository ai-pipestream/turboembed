//! The run block `solve` as a program: the text through
//! `AnalyzeDocumentProgressive`, as `cuts` sends it, then the table the
//! optimizer fills, one entry per sentence, from the last sentence back.
//! Each entry is the lowest cost of splitting the text from that sentence
//! on, worked out once from the boundary costs and token counts in
//! the answer. The chunks read off the table are held to the server's.

use turbo_chunker::{Budget, Lengths, penalty};
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, DocumentGraphResponse, TypedAnnotation, TypedDocumentResult,
    TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, the others may not.
pub const SETTINGS: [&str; 3] = ["max-tokens", "model", "text+"];

/// The budget when the block gives none: at most this many tokens a chunk.
pub const MAX_TOKENS: u32 = 64;

/// The pipeline both chunking blocks run.
pub const PROFILE: &str = "default-v1";

/// The pipeline's own size weight.
pub const SIZE_WEIGHT: u32 = 1000;

/// Past this many ways to split the text, the count is not printed.
pub const MANY: u128 = 1_000_000_000_000;

/// Why there is no table for a text with top-level sections.
pub const SECTIONS: &str =
    "this text has more than one section, and the server splits each one separately: there is no single table to print";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let paragraphs = settings.all("text");
    if paragraphs.is_empty() {
        return Err("the block has no text: give one or more --text 'paragraph'".into());
    }
    let max = max_tokens(settings)?;
    // The model the block names, or the server's default embedding model.
    let model = match settings.one("model") {
        Some(name) => name.to_owned(),
        None => default_embed_model(&server).await?,
    };

    // The call `cuts` makes: the text split to the budget, with the typed
    // projection of the answer.
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: paragraphs.join("\n\n"),
        profile: PROFILE.into(),
        model: model.clone(),
        typed_result: Some(TypedResultOptions::default()),
        chunk_budget: Some(ChunkBudget { max_tokens: max, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete: Option<DocumentGraphResponse> = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    let answer = complete.ok_or("the stream ended without its final answer")?;
    let doc = Doc::read(answer.typed.as_ref().ok_or("the answer has no typed projection")?)?;
    if doc.parents > 1 {
        return Err(SECTIONS.into());
    }

    let budget = Budget { max, target: (max / 2).max(1), size_weight: SIZE_WEIGHT, overhead: doc.overhead() };
    let table = fill(&doc.boundary, &doc.lengths, budget);
    // The chunks read off the table, from the first sentence on, must be
    // the server's: the same sentences at the same costs.
    let walked = walk(&table);
    let server_chunks: Vec<(usize, usize, i64)> = doc.chunks.iter().map(|&(s, e, cost, _)| (s, e, cost)).collect();
    if walked != server_chunks {
        return Err("the chunks read off the table are not the server's".into());
    }

    let n = doc.boundary.len();
    let tokens: u32 = (0..n).map(|i| doc.lengths.run(i, i + 1)).sum();
    let limit = if doc.chunks.iter().any(|c| c.3 > max) {
        format!("budget {max} (long sentences stay whole)")
    } else {
        format!("at most {max} a chunk")
    };
    let mut out = format!(
        "{model}: {}, {}, {limit}, target {}\n\n",
        count(n, "sentence"),
        count(tokens as usize, "token"),
        budget.target,
    );
    out.push_str(&print(&table, n));
    let total = table.first().map_or(0, |e| e.total);
    let splits: Vec<String> =
        walked.iter().map(|&(_, end, _)| end).filter(|&end| end < n).map(|e| e.to_string()).collect();
    if splits.is_empty() {
        out.push_str(&format!("\none chunk for the whole text: total {total}\n"));
    } else {
        out.push_str(&format!("\nsplit after {}: total {total}\n", splits.join(", ")));
    }
    let candidates: usize = table.iter().map(|e| e.candidates).sum();
    let ways = table.first().map_or(1, |e| e.ways);
    let ways = if ways > MANY { "more than a million million".to_owned() } else { ways.to_string() };
    let ways = if ways == "1" { "1 way".to_owned() } else { format!("{ways} ways") };
    out.push_str(&format!("{}, {ways} to split the text\n", count(candidates, "candidate chunk")));
    Ok(out)
}

/// The budget the block asks for: `max-tokens`, a whole number of at
/// least 1, or 64 when it is left out.
pub fn max_tokens(settings: &Settings) -> Result<u32, String> {
    let Some(value) = settings.one("max-tokens") else { return Ok(MAX_TOKENS) };
    match value.trim().parse::<u32>() {
        Ok(n) if n >= 1 => Ok(n),
        _ => Err(format!(
            "--max-tokens `{value}` is not a whole number of at least 1: it is the most tokens a chunk holds"
        )),
    }
}

/// One entry of the table: the lowest cost of splitting the text from one
/// sentence on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// How many chunks can start at this sentence: the sentence alone
    /// always, longer ones only within the budget.
    pub candidates: usize,
    /// Where the best of them ends: sentences `[from, end)`, counted from 0.
    pub end: usize,
    /// The cost of the boundary it ends at, and its size penalty.
    pub boundary: i128,
    pub penalty: i128,
    /// The entry where it ends, and the three together.
    pub rest: i128,
    pub total: i128,
    /// How many ways there are to split the text from here within the
    /// budget, saturating.
    pub ways: u128,
}

/// The table, entry i for sentence i, filled from the last sentence
/// back. This is the recurrence in `turbo_chunker::segment` without
/// a chunk term. Keep the first minimum and count even the losing plans.
pub fn fill(boundary: &[i32], lengths: &Lengths, b: Budget) -> Vec<Entry> {
    let n = boundary.len();
    let mut table: Vec<Entry> = Vec::with_capacity(n);
    for i in (0..n).rev() {
        let mut candidates = 0;
        let mut ways = 0u128;
        let mut best = None;
        for end in i + 1..=n {
            let tokens = u64::from(lengths.run(i, end)) + u64::from(b.overhead);
            if end > i + 1 && tokens > u64::from(b.max) {
                break;
            }
            // Entries are pushed last first. The empty suffix has one plan.
            let (boundary, rest, count) = if end == n {
                (0, 0, 1)
            } else {
                let suffix = &table[n - 1 - end];
                (i128::from(boundary[end - 1]), suffix.total, suffix.ways)
            };
            candidates += 1;
            ways = ways.saturating_add(count);
            let penalty = penalty(tokens, b);
            let total = (boundary + penalty).saturating_add(rest);
            if best.as_ref().is_none_or(|old: &Entry| total < old.total) {
                best = Some(Entry { candidates, end, boundary, penalty, rest, total, ways });
            }
        }
        let entry = best.expect("a single sentence is always a candidate");
        table.push(Entry { candidates, ways, ..entry });
    }
    table.reverse();
    table
}

/// The chunks read off the table from the first sentence: sentences
/// `[start, end)` and each chunk's cost, boundary and penalty together.
pub fn walk(table: &[Entry]) -> Vec<(usize, usize, i64)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < table.len() {
        let e = &table[i];
        out.push((i, e.end, i64::try_from(e.boundary + e.penalty).unwrap_or(i64::MAX)));
        i = e.end;
    }
    out
}

/// The table as the block prints it, last sentence first.
pub fn print(table: &[Entry], n: usize) -> String {
    let rows: Vec<Vec<String>> = table
        .iter()
        .enumerate()
        .rev()
        .map(|(i, e)| {
            let end = if e.end == n { "the end".to_owned() } else { format!("after {}", e.end) };
            [(i + 1).to_string(), e.candidates.to_string(), end]
                .into_iter()
                .chain([e.boundary, e.penalty, e.rest, e.total].map(|x| x.to_string()))
                .collect()
        })
        .collect();
    table_of(&["from", "candidates", "best end", "boundary", "penalty", "rest", "total"], &rows)
}

/// What the chunker read and wrote: the subwords counted as the chunker
/// counts them, the cost of the boundary after each sentence and the
/// chunks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Doc {
    pub lengths: Lengths,
    /// The cost of the boundary after sentence i.
    pub boundary: Vec<i32>,
    /// The chunks as sentences `[start, end)`, their cost and size, without
    /// the rows that stand for a whole section.
    pub chunks: Vec<(usize, usize, i64, u32)>,
    /// How many rows stand for a whole section.
    pub parents: usize,
}

impl Doc {
    /// Reads the layers `turbo:sentences`, `turbo:subwords`,
    /// `turbo:boundaries` and `turbo:chunks` of a typed answer. Tokens
    /// are counted as `Lengths::new` counts them: for each sentence, the
    /// subwords that end by the time it starts and those that start
    /// before it ends.
    pub fn read(typed: &TypedDocumentResult) -> Result<Doc, String> {
        let sentences: Vec<(u32, u32)> = layer(typed, "turbo:sentences")?.iter().map(span).collect::<Result<_, _>>()?;
        let subwords: Vec<(u32, u32)> = layer(typed, "turbo:subwords")?.iter().map(span).collect::<Result<_, _>>()?;
        let mut boundary = Vec::new();
        for a in layer(typed, "turbo:boundaries")? {
            let Some(Value::Boundary(b)) = &a.value else { return Err("a boundary row holds something else".into()) };
            boundary.push(b.cost);
        }
        if boundary.len() != sentences.len() {
            return Err(format!("{} sentences and {} boundary costs", sentences.len(), boundary.len()));
        }
        let mut doc = Doc { boundary, ..Doc::default() };
        for &(start, end) in &sentences {
            doc.lengths.start.push(subwords.partition_point(|&(_, e)| e <= start) as u32);
            doc.lengths.end.push(subwords.partition_point(|&(s, _)| s < end) as u32);
        }
        for a in layer(typed, "turbo:chunks")? {
            let Some(Value::Chunk(c)) = &a.value else { return Err("a chunk row holds something else".into()) };
            if c.level > 0 {
                doc.parents += 1;
                continue;
            }
            let (start, end) = (c.sentence_start as usize, c.sentence_end as usize);
            if start >= end || end > sentences.len() {
                return Err(format!("a chunk holds sentences {start} to {end} of {}", sentences.len()));
            }
            doc.chunks.push((start, end, c.cost, c.model_tokens));
        }
        Ok(doc)
    }

    /// What every chunk has besides its sentences' tokens, from the
    /// server's first chunk: 0 when there is none.
    pub fn overhead(&self) -> u32 {
        self.chunks.first().map_or(0, |&(s, e, _, tokens)| tokens.saturating_sub(self.lengths.run(s, e)))
    }
}

/// The annotations of layer `id`: its default instance, or the first.
fn layer<'a>(typed: &'a TypedDocumentResult, id: &str) -> Result<&'a [TypedAnnotation], String> {
    let all: Vec<_> = typed.layers.iter().filter(|l| l.id == id).collect();
    let layer = all.iter().find(|l| l.instance.is_empty()).or(all.first());
    Ok(&layer.ok_or_else(|| format!("the answer has no {id} layer"))?.annotations)
}

/// Where an annotation lies: from its first span's start to its last's end.
fn span(a: &TypedAnnotation) -> Result<(u32, u32), String> {
    match (a.spans.first(), a.spans.last()) {
        (Some(first), Some(last)) => Ok((first.start, last.end)),
        _ => Err("an annotation has no span".into()),
    }
}

/// Columns right-aligned, two spaces apart, each as wide as its heading,
/// its widest value or four places, whichever is widest.
pub fn table_of(headings: &[&str], rows: &[Vec<String>]) -> String {
    let widths: Vec<usize> = (0..headings.len())
        .map(|c| rows.iter().map(|r| r[c].len()).fold(headings[c].len().max(4), usize::max))
        .collect();
    let line = |cells: Vec<&str>| {
        let padded: Vec<String> = cells.iter().zip(&widths).map(|(cell, w)| format!("{cell:>w$}")).collect();
        format!("{}\n", padded.join("  "))
    };
    let mut out = line(headings.to_vec());
    for row in rows {
        out.push_str(&line(row.iter().map(String::as_str).collect()));
    }
    out
}

/// `1 sentence`, `2 sentences`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
