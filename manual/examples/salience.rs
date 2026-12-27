//! Read YAKE scores in the passage and compare them with model vocabulary weights.
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, LayerWireStatus, OffsetMode, ProjectChunksRequest, TypedResultOptions,
};
use turbo_manual_examples::{
    Answer, Settings, finish,
    lines::{cell, text_of},
};

pub const SETTINGS: [&str; 3] = ["mode", "model", "text+"];
pub const MODEL: &str = "opensearch-neural-sparse-encoding-v1";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub fn source(text: &str, start: u32, end: u32) -> Result<&str, String> {
    text.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or_else(|| "invalid source span".to_owned())
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let sparse = match settings.one("mode") {
        Some("sparse") => true,
        Some("keywords") | None => false,
        _ => return Err("choose keywords or sparse".into()),
    };
    let text = text_of(settings)?;
    if text.trim().is_empty() || text.chars().count() > 600 {
        return Err("use 1 to 600 characters".into());
    }
    let mut steps =
        vec!["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo-stem:terms", "turbo-keywords:yake"];
    if sparse {
        if settings.one("model").unwrap_or(MODEL) != MODEL {
            return Err(format!("use {MODEL}").into());
        }
        steps.insert(0, "turbo-structure:blocks");
        steps.extend([
            "turbo:structure-boundaries",
            "turbo:subwords",
            "turbo:chunker",
            "turbo:sparse",
            "turbo:level-builder",
            "turbo:chunk-vectors",
        ]);
    } else if settings.one("model").is_some() {
        return Err("the keywords use no model".into());
    }
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.clone(),
        model: if sparse { MODEL.to_owned() } else { String::new() },
        steps: steps.into_iter().map(str::to_owned).collect(),
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        chunk_budget: sparse.then(|| ChunkBudget { max_tokens: 12, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(settings.server()).await?;
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut done = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            done = Some(answer);
        }
    }
    let answer = done.ok_or("no final answer")?;
    let doc = answer.typed.ok_or("no typed document")?;
    let layer = |id: &str| {
        doc.layers
            .iter()
            .find(|l| l.id == id && l.instance.is_empty() && l.status == LayerWireStatus::Ok as i32)
            .ok_or_else(|| format!("missing or incomplete {id}"))
    };
    let mut out = String::from("YAKE, in reading order\n");
    let phrases = &layer("turbo:keywords")?.annotations;
    if phrases.is_empty() {
        out.push_str("No keywords found.\n");
    }
    for a in phrases {
        let Some(Value::Keyword(k)) = &a.value else { return Err("expected keyword".into()) };
        if !k.score.is_finite() {
            return Err("invalid keyword score".into());
        }
        out.push_str(&format!("{:.4}  {}\n", k.score, cell(&k.phrase)));
    }
    if !sparse {
        return Ok(out);
    }
    if layer("turbo:subwords")?.annotations.len() > 510 {
        return Err("use at most 510 pieces".into());
    }
    let rows = &layer("turbo:sparse-terms<turbo:view>")?.annotations;
    let [row] = rows.as_slice() else { return Err("expected one document".into()) };
    let Some(Value::SparseTerms(s)) = &row.value else { return Err("expected sparse terms".into()) };
    let mut entries: Vec<_> = s.entries.iter().collect();
    if entries.iter().any(|e| !e.weight.is_finite() || e.weight <= 0.) {
        return Err("invalid term weight".into());
    }
    entries.sort_by(|a, b| b.weight.total_cmp(&a.weight).then(a.term_id.cmp(&b.term_id)));
    let added = entries.iter().filter(|e| e.span.is_none()).count();
    out.push_str(&format!("{} terms, {} added. Highest weights (up to 12)\n", entries.len(), added));
    for e in entries.into_iter().take(12) {
        let word = match (e.span.as_ref(), e.occurrences.first()) {
            (None, None) => "[added]".to_owned(),
            (Some(_), Some(span)) => {
                let first = source(&text, span.start, span.end)?;
                // In the pinned OpenSearch vocabulary, ID 100 groups unknown pieces.
                if e.term_id == 100 { "[UNK]".to_owned() } else { cell(first) }
            }
            _ => return Err("incomplete occurrence data".into()),
        };
        out.push_str(&format!("{}  {:.4}  {}  {}\n", e.term_id, e.weight, word, e.occurrences.len()));
    }
    let projection = client
        .project_chunks(ProjectChunksRequest {
            graph: answer.graph.to_vec(),
            pca_dims: 2,
            max_stack_segments: 256,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        })
        .await?
        .into_inner();
    for (i, p) in projection.projection.ok_or("no projected chunks")?.points.iter().filter(|p| p.level == 0).enumerate()
    {
        let stack = projection
            .chunk_term_stacks
            .iter()
            .find(|s| s.unit == p.item && s.other_term_count == 0)
            .ok_or("incomplete term stack")?;
        let counts = stack.segments.iter().map(|s| format!("{} {}", cell(&s.term), s.frequency)).collect::<Vec<_>>();
        out.push_str(&format!("Chunk {}: {}\n", i + 1, counts.join(", ")));
    }
    Ok(out)
}
