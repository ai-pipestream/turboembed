//! The run block `blocks` as a program: a page of Markdown through the
//! step `turbo-structure:blocks` of `AnalyzeDocumentProgressive`. It
//! prints the blocks the server found as an outline, each one under the
//! block it is in, and writes the graph's bytes to the file that `save`
//! names, for the `context` program.

use std::collections::HashSet;
use std::ops::Range;

use turbo_client::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_client::proto::result::analyze_progressive_event::Event;
use turbo_client::proto::result::typed_annotation::Value;
use turbo_client::proto::result::{AnalyzePipelineRequest, DocumentGraphResponse, OffsetMode, TypedResultOptions};
use turbo_manual_examples::book::MAX_MESSAGE;
use turbo_manual_examples::lines::text_of;
use turbo_manual_examples::samples::sample;
use turbo_manual_examples::{Answer, Settings, finish};

/// The block's settings, as `manual/blocks.md` lists them.
pub const SETTINGS: [&str; 3] = ["sample", "save", "text+"];

/// The step that reads the page.
pub const STEP: &str = "turbo-structure:blocks";

/// One block, as the layer `turbo:structure` has it. Its number is its
/// place in the layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub kind: String,
    /// The number of the smallest block around it.
    pub parent: Option<usize>,
    pub depth: u32,
    /// Its bytes in the page.
    pub bytes: Range<usize>,
}

#[tokio::main]
async fn main() {
    finish(run(&Settings::from_args()).await)
}

pub async fn run(settings: &Settings) -> Answer {
    settings.only(&SETTINGS)?;
    let page = page_of(settings)?;
    let answer = analyzed(&settings.server(), &page).await?;
    let blocks = blocks_of(&answer)?;
    let mut out = outline(&page, &blocks, answer.graph.len());
    if let Some(name) = settings.one("save") {
        std::fs::write(name, &answer.graph).map_err(|why| format!("cannot write {name}: {why}"))?;
        out.push_str(&format!("\nThe graph is in {name}.\n"));
    }
    Ok(out)
}

/// The page to send: the `text` lines, or else the sample text that
/// `sample` names. Line breaks at its end are left out.
pub fn page_of(settings: &Settings) -> Result<String, String> {
    let page = if settings.one("text").is_some() { text_of(settings)? } else { sample(settings)?.1 };
    Ok(page.trim_end_matches('\n').to_owned())
}

/// The final answer for `page`, with its layers written out.
async fn analyzed(server: &str, page: &str) -> Result<DocumentGraphResponse, Box<dyn std::error::Error>> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: page.into(),
        steps: vec![STEP.into()],
        typed_result: Some(TypedResultOptions { offsets: OffsetMode::Utf8 as i32, ..Default::default() }),
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?.max_decoding_message_size(MAX_MESSAGE);
    let mut stream = client.analyze_document_progressive(request).await?.into_inner();
    let mut complete = None;
    while let Some(event) = stream.message().await? {
        if let Some(Event::Complete(answer)) = event.event {
            complete = Some(answer);
        }
    }
    Ok(complete.ok_or("the stream ended without its final answer")?)
}

/// The blocks of the layer `turbo:structure`, in its order: a block
/// comes after the one it is in.
pub fn blocks_of(answer: &DocumentGraphResponse) -> Result<Vec<Block>, String> {
    let layers = answer.typed.iter().flat_map(|typed| &typed.layers);
    let layer = layers.into_iter().find(|layer| layer.id == "turbo:structure");
    let mut blocks: Vec<Block> = Vec::new();
    for annotation in layer.map_or(&[][..], |layer| &layer.annotations) {
        let (Some(Value::Structure(block)), [span]) = (&annotation.value, &annotation.spans[..]) else {
            return Err("the structure layer has an annotation that is not one block".into());
        };
        let parent = block.parent_index.map(|parent| parent as usize);
        if parent.is_some_and(|parent| parent >= blocks.len()) {
            return Err(format!("block {} is in block {parent:?}, which does not come before it", blocks.len()));
        }
        let bytes = span.start as usize..span.end as usize;
        blocks.push(Block { kind: block.kind.clone(), parent, depth: block.depth, bytes });
    }
    Ok(blocks)
}

/// The numbers of the blocks around block `at`, the outermost first, and
/// `at` itself last: the path to it from the whole page.
pub fn path(blocks: &[Block], at: usize) -> Vec<usize> {
    let mut path = vec![at];
    let mut block = &blocks[at];
    while let Some(parent) = block.parent {
        path.push(parent);
        block = &blocks[parent];
    }
    path.reverse();
    path
}

/// The printout: every block with its number and its bytes, indented by
/// how many blocks are around it. One that has no block inside it has
/// its text behind its kind.
fn outline(page: &str, blocks: &[Block], graph: usize) -> String {
    let deep = (0..blocks.len()).map(|i| path(blocks, i).len()).max().unwrap_or(0);
    let nested = if deep > 1 { format!(" nested {deep} deep") } else { String::new() };
    let sizes = [page.len(), graph].map(|n| count(n, "byte"));
    let mut out = format!("{}, {}{nested}, a graph of {}\n\n", sizes[0], count(blocks.len(), "block"), sizes[1]);
    let parents: HashSet<usize> = blocks.iter().filter_map(|block| block.parent).collect();
    for (i, block) in blocks.iter().enumerate() {
        let bytes = format!("{}..{}", block.bytes.start, block.bytes.end);
        let indent = "  ".repeat(path(blocks, i).len() - 1);
        let text = page.get(block.bytes.clone()).filter(|_| !parents.contains(&i));
        let text = text.and_then(|text| text.lines().next());
        out.push_str(&format!("{i:3}  {bytes:>10}  {indent}{}", block.kind));
        out.push_str(&text.map_or(String::new(), |text| format!("  {text}")));
        out.push('\n');
    }
    out
}

/// `1 byte`, `2 bytes`: a count and its noun, plural when it is not 1.
fn count(n: usize, noun: &str) -> String {
    if n == 1 { format!("1 {noun}") } else { format!("{n} {noun}s") }
}
