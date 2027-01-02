//! The run block `cuts` as a program: the text through
//! `AnalyzeDocumentProgressive`, which splits it with a budget of
//! `max-tokens` tokens, then the answer's graph through `ProjectChunks`,
//! which also gives the chunks that greedy chunking makes of the same
//! text. It prints both, chunk by chunk: the cost of the boundary the
//! chunk ends at, its size penalty and the two together.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, BudgetSpec, ChunkBudget, ChunkPlanProto, DocumentGraphResponse, ProjectChunksRequest,
    TypedAnnotation, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, the others may not.
pub const SETTINGS: [&str; 3] = ["max-tokens", "model", "text+"];

/// The budget when the block gives none: at most this many tokens a chunk.
pub const MAX_TOKENS: u32 = 64;

/// The pipeline both chunking blocks run: sentences, subwords, the cost
/// of every boundary between two sentences, and the chunks.
pub const PROFILE: &str = "default-v1";

/// The size penalty of a chunk that is a whole target away from the
/// target: the pipeline's own size weight.
pub const SIZE_WEIGHT: u32 = 1000;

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

    // The first call: the text split to the budget, with the typed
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

    let target = (max / 2).max(1);
    let limit = if doc.chunks.iter().any(|c| c.over) {
        format!("budget {max} (long sentences stay whole)")
    } else {
        format!("at most {max} a chunk")
    };
    let mut out = format!(
        "{model}: {}, {}, {limit}, target {target}\n\n",
        count(doc.starts.len(), "sentence"),
        count(doc.tokens() as usize, "token"),
    );
    // The server splits a text with top-level sections one section at a
    // time: its chunks are listed with their costs whole.
    if doc.parents > 1 {
        out.push_str("the server's chunks\n");
        let rows: Vec<Vec<String>> = doc.chunks.iter().enumerate().map(|(i, c)| c.costed(i)).collect();
        out.push_str(&table(&["chunk", "sentences", "tokens", "cost"], &rows));
        out.push_str(&format!("total {}\n\n", doc.chunks.iter().map(|c| c.cost).sum::<i64>()));
        out.push_str("greedy chunking is not shown for a text with sections\n");
        return Ok(out);
    }

    // The second call: the same graph, and the chunks that greedy chunking
    // (`fill_and_cut`) makes at the same budget. The overhead is what each
    // chunk has besides its sentences' tokens: the model's special tokens.
    let overhead = doc.overhead();
    let budget = BudgetSpec {
        name: "lesson".into(),
        max_tokens: max,
        target_tokens: target,
        size_weight: SIZE_WEIGHT,
        overhead,
        fill_and_cut: true,
    };
    let request = ProjectChunksRequest {
        graph: answer.graph.to_vec(),
        include_strategy_matrix: true,
        strategy_budgets: vec![budget],
        ..Default::default()
    };
    let projected = client.project_chunks(request).await?.into_inner();
    let matrix = projected.strategy_matrix.ok_or("the answer has no strategy matrix")?;
    let entry = matrix.strategies.iter().find(|s| s.name == "lesson").ok_or("the answer has no plan at this budget")?;
    let plan = entry.fill_and_cut.as_ref().ok_or("the answer has no fill_and_cut plan")?;
    let greedy = doc.plan(plan, max)?;

    out.push_str("greedy chunking\n");
    out.push_str(&doc.costs(&greedy));
    out.push_str("\noptimal chunking (the server's chunks)\n");
    out.push_str(&doc.costs(&doc.chunks));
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

/// One chunk: sentences `[start, end)`, counted from 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub end: usize,
    /// Its size in the model's tokens, the overhead included.
    pub tokens: u32,
    /// The cost of the boundary it ends at and its size penalty.
    pub cost: i64,
    pub over: bool,
}

impl Chunk {
    /// Its sentences as a reader counts them: `1-4`, or `5` for one.
    pub fn sentences(&self) -> String {
        if self.end == self.start + 1 {
            format!("{}", self.start + 1)
        } else {
            format!("{}-{}", self.start + 1, self.end)
        }
    }

    /// Its row with the cost whole: number, sentences, tokens, cost.
    fn costed(&self, i: usize) -> Vec<String> {
        let over = if self.over { " over" } else { "" };
        vec![(i + 1).to_string(), self.sentences(), self.tokens.to_string(), format!("{}{over}", self.cost)]
    }
}

/// What the chunker read and wrote: where each sentence starts, the
/// subwords counted as the chunker counts them, the cost of the boundary
/// after each sentence and the chunks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Doc {
    /// Each sentence's first offset.
    pub starts: Vec<u32>,
    /// The subwords that end by the time sentence i starts.
    pub before: Vec<u32>,
    /// The subwords that start before sentence i ends.
    pub until: Vec<u32>,
    /// The cost of the boundary after sentence i.
    pub boundary: Vec<i32>,
    /// The chunks, without the rows that stand for a whole section.
    pub chunks: Vec<Chunk>,
    /// How many rows stand for a whole section.
    pub parents: usize,
}

impl Doc {
    /// Reads the layers `turbo:sentences`, `turbo:subwords`,
    /// `turbo:boundaries` and `turbo:chunks` of a typed answer. Tokens
    /// are counted as `Lengths::new` in `analysis/chunker` counts them.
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
            doc.starts.push(start);
            doc.before.push(subwords.partition_point(|&(_, e)| e <= start) as u32);
            doc.until.push(subwords.partition_point(|&(s, _)| s < end) as u32);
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
            doc.chunks.push(Chunk { start, end, tokens: c.model_tokens, cost: c.cost, over: c.over_budget });
        }
        Ok(doc)
    }

    /// The tokens of sentences `[i, j)`, without the overhead.
    pub fn run(&self, i: usize, j: usize) -> u32 {
        self.until[j - 1].saturating_sub(self.before[i])
    }

    /// The tokens of every sentence, each counted alone.
    pub fn tokens(&self) -> u32 {
        (0..self.starts.len()).map(|i| self.run(i, i + 1)).sum()
    }

    /// What every chunk has besides its sentences' tokens, from the
    /// server's first chunk: 0 when there is none.
    pub fn overhead(&self) -> u32 {
        self.chunks.first().map_or(0, |c| c.tokens.saturating_sub(self.run(c.start, c.end)))
    }

    /// The cost of the boundary at the end of a chunk of sentences up to
    /// `end`: 0 at the end of the text.
    pub fn closing(&self, end: usize) -> i64 {
        if end < self.starts.len() { i64::from(self.boundary[end - 1]) } else { 0 }
    }

    /// A plan from `ProjectChunks` as chunks: each start offset is the
    /// start of a sentence.
    pub fn plan(&self, plan: &ChunkPlanProto, max: u32) -> Result<Vec<Chunk>, String> {
        let n = plan.cut_starts.len();
        if plan.chunk_tokens.len() != n || plan.chunk_costs.len() != n {
            return Err("the columns of the fill_and_cut plan differ in length".into());
        }
        let mut firsts = Vec::with_capacity(n + 1);
        for offset in &plan.cut_starts {
            let i = self.starts.iter().position(|s| s == offset);
            firsts
                .push(i.ok_or_else(|| format!("the fill_and_cut plan splits at {offset}, where no sentence starts"))?);
        }
        firsts.push(self.starts.len());
        let mut chunks = Vec::with_capacity(n);
        for (k, pair) in firsts.windows(2).enumerate() {
            if pair[0] >= pair[1] {
                return Err("the chunks of the fill_and_cut plan are not in text order".into());
            }
            let tokens = plan.chunk_tokens[k];
            chunks.push(Chunk { start: pair[0], end: pair[1], tokens, cost: plan.chunk_costs[k], over: tokens > max });
        }
        Ok(chunks)
    }

    /// The table of some chunks, each cost split into the boundary cost and
    /// the size penalty, and their total.
    pub fn costs(&self, chunks: &[Chunk]) -> String {
        let rows: Vec<Vec<String>> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let boundary = self.closing(c.end);
                let mut row = c.costed(i);
                let cost = row.pop().unwrap_or_default();
                row.extend([boundary.to_string(), (c.cost - boundary).to_string(), cost]);
                row
            })
            .collect();
        let mut out = table(&["chunk", "sentences", "tokens", "boundary", "penalty", "cost"], &rows);
        out.push_str(&format!("total {}\n", chunks.iter().map(|c| c.cost).sum::<i64>()));
        out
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
/// its widest value or four places, whichever is widest. A cost marked
/// ` over` is as wide as its number: the mark hangs past the column.
pub fn table(headings: &[&str], rows: &[Vec<String>]) -> String {
    let bare = |cell: &str| cell.strip_suffix(" over").unwrap_or(cell).len();
    let widths: Vec<usize> = (0..headings.len())
        .map(|c| rows.iter().map(|r| bare(&r[c])).fold(headings[c].len().max(4), usize::max))
        .collect();
    let line = |cells: Vec<&str>| {
        let padded: Vec<String> = cells
            .iter()
            .zip(&widths)
            .map(|(cell, w)| format!("{}{cell}", " ".repeat(w.saturating_sub(bare(cell)))))
            .collect();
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
