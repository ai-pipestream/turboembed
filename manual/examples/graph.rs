//! The run block `graph` as a program: the text through
//! `AnalyzeDocumentProgressive`, read to its final answer, which holds
//! the document graph twice: as protobuf messages and as bytes. It
//! prints one row for each layer of the graph (the step that wrote it, how
//! many annotations it has and the layers it was made from), and writes the
//! graph's bytes to the file `save` names, for the `roundtrip` and `export`
//! programs to read.

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::{
    AnalyzePipelineRequest, ChunkBudget, DocumentGraphResponse, OffsetMode, TypedDocumentResult, TypedResultOptions,
};
use turbo_manual_examples::{Answer, Settings, default_embed_model, finish};

/// The block's settings, as `manual/blocks.md` lists them: `text+` may
/// repeat, the others may not.
pub const SETTINGS: [&str; 4] = ["max-tokens", "model", "save", "text+"];

/// The pipeline the block runs: structure, sentences, words, the cost
/// of a cut, place names, subwords, chunks, the document's outline and a
/// vector for each chunk.
pub const PROFILE: &str = "default-v1";

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    // A setting the block does not have is a slip of the hand, not a
    // run without it.
    settings.only(&SETTINGS)?;
    let server = settings.server();
    let mut request = request_of(settings)?;
    // The model the block names, or the server's default embedding model.
    if request.model.is_empty() {
        request.model = default_embed_model(&server).await?;
    }
    let answer = analyzed(&server, request).await?;
    let typed = answer.typed.as_ref().ok_or("the answer has no typed projection")?;
    let mut out = printed(&answer, typed);
    if let Some(name) = settings.one("save") {
        std::fs::write(name, &answer.graph).map_err(|why| format!("cannot write the graph to {name}: {why}"))?;
        out.push_str(&format!("\nSaved {} bytes as {name}.\n", answer.graph.len()));
    }
    Ok(out)
}

/// The request the block sends, the model left empty when the block
/// names none: the `text` lines joined by an empty line, the budget only
/// when `max-tokens` is given, and the annotations in UTF-8 offsets on
/// the text as sent (view 0).
pub fn request_of(settings: &Settings) -> Result<AnalyzePipelineRequest, String> {
    let paragraphs = settings.all("text");
    if paragraphs.is_empty() {
        return Err("the block has no text: give one or more --text 'paragraph'".into());
    }
    let budget = match settings.one("max-tokens") {
        None => None,
        Some(value) => match value.trim().parse::<u32>() {
            Ok(n) if n >= 1 => Some(ChunkBudget { max_tokens: n, ..Default::default() }),
            _ => {
                return Err(format!(
                    "--max-tokens `{value}` is not a whole number of at least 1: it is the most tokens a chunk holds"
                ));
            }
        },
    };
    Ok(AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: paragraphs.join("\n\n"),
        profile: PROFILE.into(),
        model: settings.one("model").unwrap_or_default().to_owned(),
        chunk_budget: budget,
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    })
}

/// The stream's final answer: its `complete` event.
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

/// The layers a layer was made from: the `reads` of its provenance in
/// the typed answer, in their order, by layer name.
pub fn made_from(typed: &TypedDocumentResult, layer: &str, instance: &str) -> Vec<String> {
    let found = typed.provenance.iter().find(|p| p.layer == layer && p.instance == instance);
    found.map(|p| p.reads.iter().map(|r| r.layer.clone()).collect()).unwrap_or_default()
}

/// The summary line, an empty line and the layers table: one row for
/// each layer of the answer, in the graph's order.
pub fn printed(answer: &DocumentGraphResponse, typed: &TypedDocumentResult) -> String {
    let annotations: u64 = answer.layers.iter().map(|l| u64::from(l.items)).sum();
    let layers = match answer.layers.len() {
        1 => "1 layer".to_owned(),
        n => format!("{n} layers"),
    };
    let mut out = format!(
        "{layers} over {} bytes of text: {annotations} annotations. The graph is {} bytes.\n\n",
        typed.raw_text.len(),
        answer.graph.len()
    );
    let heading = ["layer", "written by", "annotations", "made from"].map(str::to_owned);
    let rows: Vec<Vec<String>> = answer
        .layers
        .iter()
        .map(|l| {
            let from = made_from(typed, &l.layer, &l.instance).join(", ");
            vec![l.layer.clone(), l.annotator.clone(), l.items.to_string(), from]
        })
        .collect();
    out.push_str(&table(&heading, &rows));
    out
}

/// Rows under their headings, each column as wide as its widest cell in
/// characters, two spaces apart: `annotations` (the third) right-aligned,
/// the others left-aligned, no line ending in a space.
pub fn table(heading: &[String], rows: &[Vec<String>]) -> String {
    let widths: Vec<usize> = (0..heading.len())
        .map(|c| rows.iter().map(|r| r[c].chars().count()).fold(heading[c].chars().count(), usize::max))
        .collect();
    let mut out = String::new();
    for row in std::iter::once(heading).chain(rows.iter().map(Vec::as_slice)) {
        let cells: Vec<String> = row
            .iter()
            .enumerate()
            .map(|(c, cell)| {
                let pad = " ".repeat(widths[c] - cell.chars().count());
                if c == 2 { format!("{pad}{cell}") } else { format!("{cell}{pad}") }
            })
            .collect();
        out.push_str(cells.join("  ").trim_end());
        out.push('\n');
    }
    out
}
