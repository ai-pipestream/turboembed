//! The rule sentences of the built-in progressive profiles (#2899): the
//! step keeps an English title, a month and "e.g." inside their sentence,
//! and what is built on the sentences follows.

#![cfg(feature = "full")]

mod common;

use common::*;
use tokio_stream::StreamExt as _;
use turbo_analysis::ViewId;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Document, Layer};
use turbo_analysis_layers::{Chunks, Sentences};
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::*;
use turbo_kserve::results::document::codecs;

const TEXT: &str = "Dr. Jane Smith flew to Boston. Mr. Brown agreed, e.g. at 5 p.m. on Jan. 4.";

/// The document a profile leaves for a text on `model`, read from the event that
/// completes the run.
async fn analyzed(client: &mut Analysis, profile: &str, model: &str, text: &str) -> Document {
    let req = AnalyzePipelineRequest {
        doc_id: format!("doc-{profile}"),
        text: text.into(),
        offsets: OffsetMode::Utf8 as i32,
        profile: profile.into(),
        model: model.into(),
        ..AnalyzePipelineRequest::default()
    };
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut graph = None;
    while let Some(ev) = stream.next().await {
        if let Some(Event::Complete(complete)) = ev.unwrap().event {
            graph = Some(complete.graph);
        }
    }
    let graph = graph.unwrap_or_else(|| panic!("{profile} completed"));
    import(&DocumentGraph::from_bytes(&graph).unwrap(), codecs()).unwrap()
}

/// The text each span of a layer covers.
fn covered<'a>(doc: &'a Document, (starts, ends): (&[u32], &[u32])) -> Vec<&'a str> {
    let text = doc.text(ViewId::SOURCE);
    starts.iter().zip(ends).map(|(&s, &e)| &text[s as usize..e as usize]).collect()
}

/// A profile that runs the rule sentence step gives the two sentences of
/// the text. Neither "Dr." nor "Mr." ends one, and "Jan." keeps its day.
#[tokio::test]
async fn a_built_in_profile_keeps_an_english_abbreviation_in_its_sentence() {
    let (server, mut client) = serve().await;
    for (profile, model) in [("minimal-v1", ""), ("default-v1", NAME)] {
        let doc = analyzed(&mut client, profile, model, TEXT).await;
        let sentences = doc.get::<Sentences>().unwrap_or_else(|| panic!("{profile} has {}", Sentences::ID));
        assert_eq!(
            covered(&doc, sentences.spans.columns()),
            ["Dr. Jane Smith flew to Boston.", "Mr. Brown agreed, e.g. at 5 p.m. on Jan. 4."],
            "{profile}"
        );
    }
    server.stop().await;
}

/// The chunks are cut where sentences end. A text long enough to be cut
/// several times has no chunk that ends at "Jan." or begins at the day
/// behind it: each begins and ends with a whole sentence of the text.
#[tokio::test]
async fn a_chunk_is_not_cut_behind_an_english_abbreviation() {
    let (server, mut client) = serve().await;
    let text = format!("{TEXT} ").repeat(12);
    let doc = analyzed(&mut client, "default-v1", NAME, text.trim_end()).await;
    let chunks = doc.get::<Chunks>().unwrap();
    let covered = covered(&doc, chunks.spans.columns());
    assert!(chunks.level.iter().filter(|&&level| level == 0).count() > 1, "the text is cut: {covered:?}");
    for chunk in covered {
        assert!(chunk.starts_with("Dr. ") || chunk.starts_with("Mr. "), "{chunk:?} begins inside a sentence");
        assert!(chunk.ends_with("Boston.") || chunk.ends_with("Jan. 4."), "{chunk:?} ends inside a sentence");
    }
    server.stop().await;
}
