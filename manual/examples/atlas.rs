//! Compare the chunks of a document at each level of the projection.
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{AnalyzePipelineRequest, ChunkBudget, PairwiseCosinesSpec, ProjectChunksRequest};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

pub const SETTINGS: [&str; 3] = ["max-tokens", "model", "text+"];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

/// The pair at row i, column j, with the diagonal omitted on the wire.
pub fn score(upper: &[f32], n: usize, i: usize, j: usize) -> f32 {
    if i == j {
        return 1.;
    }
    let (a, b) = (i.min(j), i.max(j));
    upper[a * (2 * n - a - 1) / 2 + b - a - 1]
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = settings.all("text").join("\n\n");
    if text.trim().is_empty() {
        return Err("give a document with --text".into());
    }
    let max = settings.whole("max-tokens", "the chunk budget")?.unwrap_or(32);
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.clone(),
        profile: "default-v1".into(),
        model: settings.one("model").ok_or("give an embedding --model")?.into(),
        chunk_budget: Some(ChunkBudget { max_tokens: max, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut graph = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            graph = Some(answer.graph);
        }
    }
    let graph = graph.ok_or("no final graph")?;
    let mut out = String::new();
    let mut last = 0;
    let mut level = 0;
    while level <= last {
        let reply = client
            .project_chunks(ProjectChunksRequest {
                graph: graph.to_vec(),
                pca_dims: 2,
                max_stack_segments: 256,
                pairwise: Some(PairwiseCosinesSpec { level, max_items: 64 }),
                ..Default::default()
            })
            .await?
            .into_inner();
        let projection = reply.projection.ok_or("no map")?;
        if level == 0 {
            last = projection.points.iter().map(|c| c.level).max().ok_or("no chunks to place")?;
            if last > 0 && projection.points.iter().filter(|p| p.level == last).count() == 1 {
                last -= 1;
            }
        }
        let chunks: Vec<_> = projection.points.iter().filter(|c| c.level == level).collect();
        let n = chunks.len();
        let pairs = reply.pairwise.ok_or("no cosines")?;
        if !(2..=64).contains(&n)
            || chunks.iter().any(|p| p.empty)
            || !chunks.iter().map(|p| p.item).eq(pairs.items)
            || pairs.cosines.len() != n * (n - 1) / 2
            || pairs.cosines.iter().any(|v| !v.is_finite())
        {
            return Err("use two to 64 chunks with a nonzero vector for each".into());
        }
        if reply.document_term_stack.is_none_or(|s| s.segments.is_empty()) {
            return Err("use words the term river can count".into());
        }
        out.push_str(&format!("Level {level}, {n} chunks\n"));
        for (i, p) in chunks.iter().enumerate() {
            let span = text.get(p.start as usize..p.end as usize).ok_or("invalid chunk offsets")?;
            let stack = reply.chunk_term_stacks.iter().find(|s| s.unit == p.item).ok_or("missing term stack")?;
            if stack.other_term_count != 0 {
                return Err("use at most 256 distinct terms per chunk".into());
            }
            let terms =
                stack.segments.iter().take(6).map(|t| format!("{} {}", cell(&t.term), t.frequency)).collect::<Vec<_>>();
            out.push_str(&format!("{:2}  ({:.3}, {:.3})  {}  {}\n", i + 1, p.x, p.y, terms.join(", "), cell(span)));
        }
        out.push_str("Cosines in reading order\n");
        for i in 0..n {
            for j in 0..n {
                out.push_str(&format!("{:7.3}", score(&pairs.cosines, n, i, j)));
            }
            out.push('\n');
        }
        level += 1;
    }
    Ok(out)
}
