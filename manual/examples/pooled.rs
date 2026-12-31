//! One window for all the chunks, then one input row per chunk.
//! Compare the same pairs using the two sets of vectors, or with a query
//! rank the chunks against it both ways.
use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, CapabilitiesRequest, ChunkBudget, PairwiseCosinesSpec, ProjectChunksRequest,
    TypedResultOptions,
};
use turbo_manual_examples::book::{Model, cosine, table, wide};
use turbo_manual_examples::{Answer, Settings, finish, lines::cell};

pub const SETTINGS: [&str; 4] = ["max-tokens", "model", "query", "text+"];
pub const STEPS: [&str; 7] = [
    "turbo-structure:blocks",
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
    "turbo:chunk-vectors",
];

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

/// Upper triangle of the matrix, in the order ProjectChunks uses.
pub fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let text = settings.all("text").join("\n\n");
    if text.trim().is_empty() {
        return Err("give the text of the document with --text".into());
    }
    let query = settings.one("query").map(str::trim);
    if query == Some("") {
        return Err("give the question with --query".into());
    }
    let max = settings.whole("max-tokens", "the chunk budget")?.unwrap_or(11);
    let name = settings.one("model").ok_or("give --model all-minilm-l6-v2")?;
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text,
        model: name.to_owned(),
        steps: STEPS.map(str::to_owned).into(),
        chunk_budget: Some(ChunkBudget { max_tokens: max, ..Default::default() }),
        typed_result: Some(TypedResultOptions { chunk_text: true, ..Default::default() }),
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
    let answer = done.ok_or("no final graph")?;
    let doc = answer.typed.ok_or("no typed result")?;
    let layer = |id: &str| {
        doc.layers.iter().find(|l| l.id == id && l.instance.is_empty()).ok_or_else(|| format!("no {id} layer"))
    };
    let pieces = layer("turbo:subwords")?.annotations.len();
    let mut items = Vec::new();
    let mut texts = Vec::new();
    for (i, a) in layer("turbo:chunks")?.annotations.iter().enumerate() {
        let Some(Value::Chunk(c)) = &a.value else { return Err("expected a chunk".into()) };
        if c.level != 0 {
            continue;
        }
        if c.over_budget || c.text.is_empty() {
            return Err("shorten the sentences to fit the chunk budget".into());
        }
        items.push(i as u32);
        texts.push(c.text.as_str());
    }
    if !(2..=8).contains(&texts.len()) {
        return Err("use a document that makes two to eight chunks".into());
    }
    let cap = client.capabilities(CapabilitiesRequest::default()).await?.into_inner();
    let b = cap.bundles.iter().find(|b| b.name == name).ok_or("model not served")?;
    // MiniLM adds CLS and SEP. Do not present a multi-window run as one pass.
    if name != "all-minilm-l6-v2" || pieces + 2 > b.context_limit as usize {
        return Err("use all-minilm-l6-v2 and a document that fits in one window".into());
    }
    let projection = client
        .project_chunks(ProjectChunksRequest {
            graph: answer.graph.to_vec(),
            pairwise: Some(PairwiseCosinesSpec::default()),
            query: query.map(str::to_owned),
            ..Default::default()
        })
        .await?
        .into_inner();
    let both = projection.pairwise.ok_or("no pairwise cosines")?;
    if both.items != items
        || both.cosines.len() != pairs(items.len()).count()
        || !both.cosines.iter().all(|v| v.is_finite())
    {
        return Err("each chunk needs a nonzero vector".into());
    }
    let mut inputs = texts.clone();
    inputs.extend(query);
    let mut separate = Model::of(settings).await?.vectors(&inputs).await?;
    if separate.iter().any(|row| row.iter().all(|v| *v == 0.) || row.iter().any(|v| !v.is_finite())) {
        return Err("each chunk needs a finite, nonzero vector".into());
    }
    let mut out = format!("{pieces} pieces in one window\n");
    for (i, text) in texts.iter().enumerate() {
        out.push_str(&format!("{}  {}\n", i + 1, cell(text)));
    }
    if let Some(query) = query {
        let points = projection.projection.ok_or("no projected chunks")?.points;
        let near = projection.query.ok_or("no cosines to the question")?.cosines;
        let asked = separate.pop().ok_or("no vector for the question")?;
        let apart: Vec<_> = separate.iter().map(|row| cosine(wide(&asked), wide(row))).collect();
        let together = items
            .iter()
            .map(|item| points.iter().zip(&near).find(|(p, _)| p.item == *item).map(|(_, c)| f64::from(*c)))
            .collect::<Option<Vec<_>>>()
            .ok_or("no cosine for a chunk")?;
        let placed = |scores: &[f64], i: usize| {
            format!("{:.4} (#{})", scores[i], 1 + scores.iter().filter(|s| **s > scores[i]).count())
        };
        let rows: Vec<_> =
            (0..texts.len()).map(|i| vec![(i + 1).to_string(), placed(&apart, i), placed(&together, i)]).collect();
        out.push_str(&format!("\nQuestion: {}\n", cell(query)));
        out.push_str(&table(&["Chunk", "Apart", "Together"], &rows, 0));
        return Ok(out);
    }
    let rows: Vec<_> = pairs(items.len())
        .zip(both.cosines)
        .map(|((i, j), together)| {
            let alone = cosine(wide(&separate[i]), wide(&separate[j]));
            vec![format!("{} and {}", i + 1, j + 1), format!("{together:.4}"), format!("{alone:.4}")]
        })
        .collect();
    out.push('\n');
    out.push_str(&table(&["Chunks", "Together", "Apart"], &rows, 0));
    Ok(out)
}
