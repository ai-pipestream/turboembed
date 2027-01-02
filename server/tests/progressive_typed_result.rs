//! The progressive Complete event carries the typed projection of its
//! graph when the request asks for it (issue #2517 F15). Before, the
//! answer was only DocumentGraph bytes, which a proto client could read
//! only by sending them back through InspectDocumentGraph.

#![cfg(feature = "full")]

mod common;

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, ChunkAnnotation, ChunkBudget, DocumentGraphResponse, InputBinding,
    InspectDocumentGraphRequest, OffsetMode, PiiOutputOptions, TypedDocumentResult, TypedResultOptions,
};
use turbo_kserve::results::typed::round_trip_typed_document;

use common::*;

const TEXT: &str = "# Heading\n\nCafé typed answers. A second sentence follows.";

fn request(typed_result: Option<TypedResultOptions>) -> AnalyzePipelineRequest {
    AnalyzePipelineRequest {
        doc_id: "doc-typed".into(),
        text: TEXT.into(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "minimal".into(),
        binding: Some(InputBinding {
            source_revision: "rev-1".into(),
            parse_artifact_id: "parse/1".into(),
            parse_artifact_digest: vec![7; 32],
        }),
        typed_result,
        operation_key: "op-typed".into(),
        ..Default::default()
    }
}

/// `t` with its receipt's attempt cleared: each projection's receipt is
/// its own attempt, and all else is equal.
fn attempt(mut t: TypedDocumentResult) -> TypedDocumentResult {
    t.receipt.as_mut().expect("a receipt").attempt_id.clear();
    t
}

async fn complete(client: &mut Analysis, req: AnalyzePipelineRequest) -> DocumentGraphResponse {
    let mut stream = client.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut done = None;
    while let Some(item) = stream.next().await {
        if let Some(Event::Complete(c)) = item.unwrap().event {
            done = Some(c);
        }
    }
    done.expect("a complete event")
}

#[tokio::test]
async fn the_complete_event_carries_the_typed_projection_it_was_asked_for() {
    let (s, mut c) = serve().await;
    let opts = TypedResultOptions { view: 0, offsets: OffsetMode::Utf16 as i32, chunk_text: false };
    let done = complete(&mut c, request(Some(opts))).await;
    let typed = done.typed.clone().expect("the typed projection");
    assert_eq!((typed.doc_id.as_str(), typed.offsets), ("doc-typed", OffsetMode::Utf16 as i32));
    assert!(!typed.layers.is_empty(), "{typed:?}");
    // The same projection InspectDocumentGraph gives for the same graph.
    let inspected = c
        .inspect_document_graph(InspectDocumentGraphRequest {
            doc_id: "doc-typed".into(),
            graph: done.graph.to_vec(),
            view: 0,
            offsets: OffsetMode::Utf16 as i32,
            binding: request(None).binding,
            operation_key: "op-typed".into(),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(typed.receipt.as_ref().map(|r| r.operation_key.as_str()), Some("op-typed"));
    assert_eq!(attempt(typed), attempt(inspected));
    // Unasked, there is none, as before.
    assert_eq!(complete(&mut c, request(None)).await.typed, None);
    s.stop().await;
}

#[tokio::test]
async fn a_view_past_u16_is_refused_before_anything_runs() {
    let (s, mut c) = serve().await;
    let opts = TypedResultOptions { view: 70_000, offsets: OffsetMode::Utf8 as i32, chunk_text: false };
    let e = c.analyze_document_progressive(request(Some(opts))).await.unwrap_err();
    assert_eq!(e.code(), tonic::Code::InvalidArgument, "{e:?}");
    assert!(e.message().contains("typed_result.view 70000"), "{e:?}");
    s.stop().await;
}

/// The masked view the `turbo-pii:masked` step writes beside the source.
const MASKED: u32 = 1;

#[tokio::test]
async fn the_projection_is_of_the_view_asked_for() {
    let (s, mut c) = serve().await;
    // Both texts disclosed, so each view's projection carries its own.
    let pii_output = Some(PiiOutputOptions { full_text: true, rewritten_text: true, ..Default::default() });
    let mut texts = Vec::new();
    for view in [0, MASKED] {
        let req = AnalyzePipelineRequest {
            doc_id: "doc-view".into(),
            text: "Write to alice.view@example.com before noon.".into(),
            offsets: OffsetMode::Utf8 as i32,
            steps: vec!["turbo-pii:pii".into(), "turbo-pii:masked".into()],
            pii_output,
            typed_result: Some(TypedResultOptions { view, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
            ..Default::default()
        };
        let done = complete(&mut c, req).await;
        let typed = done.typed.clone().expect("the typed projection");
        assert_eq!(typed.view, view, "{typed:?}");
        let inspected = c
            .inspect_document_graph(InspectDocumentGraphRequest {
                doc_id: "doc-view".into(),
                graph: done.graph.to_vec(),
                view,
                offsets: OffsetMode::Utf8 as i32,
                pii_output,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner();
        texts.push(typed.raw_text.clone());
        assert_eq!(attempt(typed), attempt(inspected), "view {view}");
    }
    assert!(texts[0].contains("alice.view@example.com") && !texts[1].contains("alice.view"), "{texts:?}");
    s.stop().await;
}

#[tokio::test]
async fn a_view_the_graph_lacks_fails_the_stream_at_complete() {
    let (s, mut c) = serve().await;
    let opts = TypedResultOptions { view: 3, offsets: OffsetMode::Utf8 as i32, chunk_text: false };
    let mut stream = c.analyze_document_progressive(request(Some(opts))).await.unwrap().into_inner();
    let mut failed = None;
    while let Some(item) = stream.next().await {
        match item {
            // A view the graph lacks ends the stream with its error
            // alone: no complete event and no receipt comes before it.
            Ok(ev) => assert!(
                !matches!(ev.event, Some(Event::Complete(_) | Event::Receipt(_))),
                "a complete event or a receipt despite the view"
            ),
            Err(e) => failed = Some(e),
        }
    }
    let e = failed.expect("the stream fails");
    assert_eq!(e.code(), tonic::Code::InvalidArgument, "{e:?}");
    assert!(e.message().contains("target view 3 is outside"), "{e:?}");
    s.stop().await;
}

/// The model tokens of each chunk a profile cuts `text` into under
/// `budget`, leaving out the rows marked over budget.
async fn chunk_tokens(
    c: &mut Analysis,
    profile: &str,
    model: &str,
    budget: Option<ChunkBudget>,
) -> Result<Vec<u32>, tonic::Status> {
    let req = AnalyzePipelineRequest {
        doc_id: "doc-budget".into(),
        text: "One short sentence opens the page. A second one follows it closely. ".repeat(6),
        offsets: OffsetMode::Utf8 as i32,
        profile: profile.into(),
        model: model.into(),
        chunk_budget: budget,
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
        ..Default::default()
    };
    let mut stream = c.analyze_document_progressive(req).await?.into_inner();
    let mut typed = None;
    while let Some(item) = stream.next().await {
        if let Some(Event::Complete(done)) = item?.event {
            typed = done.typed;
        }
    }
    let typed = typed.expect("the typed projection");
    let chunks = typed.layers.iter().find(|l| l.id == "turbo:chunks").expect("a chunk layer");
    Ok(chunks
        .annotations
        .iter()
        .filter_map(|a| match &a.value {
            Some(Typed::Chunk(chunk)) => (!chunk.over_budget).then_some(chunk.model_tokens),
            other => panic!("{other:?}"),
        })
        .collect())
}

/// `chunk_budget` (#2439) is the chunker's budget under a profile as
/// under listed steps: a ceiling under the model's window cuts more
/// chunks, each within it, and a profile with no chunker refuses it.
#[tokio::test]
async fn a_chunk_budget_is_the_chunkers_under_a_profile() {
    let (s, mut c) = serve().await;
    let default = chunk_tokens(&mut c, "default-v1", NAME, None).await.unwrap();
    let budget = ChunkBudget { max_tokens: 24, target_tokens: 0, size_weight: 0 };
    let cut = chunk_tokens(&mut c, "default-v1", NAME, Some(budget)).await.unwrap();
    assert!(default.iter().any(|&tokens| tokens > 24), "the default budget is wider: {default:?}");
    assert!(!cut.is_empty() && cut.iter().all(|&tokens| tokens <= 24), "{cut:?}");
    assert!(cut.len() > default.len(), "{} chunks, {} by default", cut.len(), default.len());
    // Both fields 0 is the budget left out.
    let zeros = ChunkBudget { max_tokens: 0, target_tokens: 0, size_weight: 0 };
    assert_eq!(chunk_tokens(&mut c, "default-v1", NAME, Some(zeros)).await.unwrap(), default);
    let e =
        chunk_tokens(&mut c, "minimal-v1", "", Some(budget)).await.expect_err("a budget with no chunker was served");
    assert_eq!(e.code(), tonic::Code::InvalidArgument, "{e:?}");
    assert!(e.message().contains("the steps do not include turbo:chunker"), "{e:?}");
    s.stop().await;
}

/// A document of two sections, with text outside ASCII and outside the
/// BMP so the three offset units differ, and an address that is PII.
const CHUNKED: &str = "# Caf\u{e9} notes \u{1F680}\n\n\
    The first paragraph opens the page. It names the na\u{ef}ve reader and the week they met. \
    Write to ana.chunk@example.com before the meeting.\n\n\
    ## R\u{e9}sum\u{e9}\n\n\
    The second section closes the page \u{1F680}. Its last sentence thanks the reader for the notes.\n";

/// The chunking steps over `CHUNKED` in `offsets`, with `chunk_text` and
/// with `pii_output`; `turbo-pii:pii` makes the document one holding PII.
fn chunked(offsets: OffsetMode, chunk_text: bool, pii_output: Option<PiiOutputOptions>) -> AnalyzePipelineRequest {
    let steps = [
        "turbo-structure:blocks",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:structure-boundaries",
        "turbo:subwords",
        "turbo:chunker",
        "turbo-pii:pii",
    ];
    AnalyzePipelineRequest {
        doc_id: "doc-chunk-text".into(),
        text: CHUNKED.into(),
        offsets: offsets as i32,
        steps: steps.into_iter().map(String::from).collect(),
        model: NAME.into(),
        chunk_budget: Some(ChunkBudget { max_tokens: 24, target_tokens: 0, size_weight: 0 }),
        pii_output,
        typed_result: Some(TypedResultOptions { view: 0, offsets: offsets as i32, chunk_text }),
        ..Default::default()
    }
}

/// `start..end` of `text` in `offsets` units.
fn slice(text: &str, offsets: OffsetMode, start: u32, end: u32) -> String {
    let (start, end) = (start as usize, end as usize);
    match offsets {
        OffsetMode::Utf8 => text[start..end].to_owned(),
        OffsetMode::Utf16 => String::from_utf16(&text.encode_utf16().collect::<Vec<_>>()[start..end]).unwrap(),
        OffsetMode::CodePoint => text.chars().skip(start).take(end - start).collect(),
    }
}

/// The chunk annotations of `typed`, each with its one span.
fn chunks_of(typed: &mut TypedDocumentResult) -> Vec<(&mut ChunkAnnotation, (u32, u32))> {
    let layer = typed.layers.iter_mut().find(|l| l.id == "turbo:chunks").expect("a chunk layer");
    let rows = layer.annotations.iter_mut().map(|a| match (&mut a.value, &a.spans[..]) {
        (Some(Typed::Chunk(chunk)), [span]) => (chunk, (span.start, span.end)),
        other => panic!("{other:?}"),
    });
    rows.collect()
}

/// `chunk_text` (#3692) fills each chunk's text: the text sent at the
/// chunk's span, in every offset unit. Unasked, the chunks carry none
/// and the projection is otherwise the same, and RoundTripTypedDocument
/// refuses a text that is not the one at its span.
#[tokio::test]
async fn chunk_text_is_the_text_at_each_chunks_span_in_every_unit() {
    let (s, mut c) = serve().await;
    let full_text = Some(PiiOutputOptions { full_text: true, ..Default::default() });
    let mut by_unit = Vec::new();
    for offsets in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let mut typed = complete(&mut c, chunked(offsets, true, full_text)).await.typed.expect("the projection");
        assert_eq!(typed.raw_text, CHUNKED);
        let chunks = chunks_of(&mut typed);
        assert!(chunks.len() >= 4, "the text is several chunks: {chunks:?}");
        let mut texts = Vec::new();
        for (chunk, (start, end)) in chunks {
            assert_eq!(chunk.text, slice(CHUNKED, offsets, start, end), "{offsets:?} {start}..{end}");
            assert!(!chunk.text.trim().is_empty(), "{chunk:?}");
            texts.push(chunk.text.clone());
        }
        let joined = texts.concat();
        assert!(joined.contains('\u{1F680}') && joined.contains("R\u{e9}sum\u{e9}"), "{texts:?}");
        assert_eq!(round_trip_typed_document(&typed).unwrap(), typed);
        let mut forged = typed.clone();
        chunks_of(&mut forged)[1].0.text.pop();
        let e = round_trip_typed_document(&forged).expect_err("a chunk text cut short was taken");
        assert!(e.message.contains("turbo:chunks[1] chunk text is not the text at its spans"), "{e:?}");

        // Unasked, the same chunks with no text, as before.
        let mut plain = complete(&mut c, chunked(offsets, false, full_text)).await.typed.unwrap();
        assert!(chunks_of(&mut plain).iter().all(|(chunk, _)| chunk.text.is_empty()));
        chunks_of(&mut typed).into_iter().for_each(|(chunk, _)| chunk.text.clear());
        assert_eq!(plain.layers, typed.layers, "{offsets:?}");
        by_unit.push(texts);
    }
    // The three units name the same texts.
    assert_eq!(by_unit[0], by_unit[1]);
    assert_eq!(by_unit[0], by_unit[2]);
    s.stop().await;
}

/// A chunk's text is the projection's own text, so it leaves only when
/// that text does: on a document holding PII, without `full_text` the
/// chunks are withheld with the text and no chunk text is answered.
#[tokio::test]
async fn chunk_text_is_withheld_with_the_text_it_is_cut_from() {
    let (s, mut c) = serve().await;
    let full_text = Some(PiiOutputOptions { full_text: true, ..Default::default() });
    let mut shown = complete(&mut c, chunked(OffsetMode::Utf8, true, full_text)).await.typed.unwrap();
    assert!(chunks_of(&mut shown).iter().any(|(chunk, _)| chunk.text.contains("ana.chunk@example.com")));
    let mut withheld = complete(&mut c, chunked(OffsetMode::Utf8, true, None)).await.typed.unwrap();
    assert_eq!((withheld.raw_text.as_str(), withheld.withheld_text_len), ("", Some(CHUNKED.len() as u32)));
    assert!(chunks_of(&mut withheld).is_empty(), "{withheld:?}");
    assert!(!format!("{withheld:?}").contains("ana.chunk"), "{withheld:?}");
    s.stop().await;
}

/// Every chunk row: its span, level, token count, cost, and text.
fn chunk_facts(typed: &TypedDocumentResult) -> Vec<(u32, u32, u32, u32, i64, String)> {
    let Some(layer) = typed.layers.iter().find(|l| l.id == "turbo:chunks" && l.instance.is_empty()) else {
        return Vec::new();
    };
    layer
        .annotations
        .iter()
        .map(|a| match (&a.value, &a.spans[..]) {
            (Some(Typed::Chunk(chunk)), [span]) => {
                (span.start, span.end, chunk.level, chunk.model_tokens, chunk.cost, chunk.text.clone())
            }
            other => panic!("{other:?}"),
        })
        .collect()
}

fn any_chunk_text(typed: &TypedDocumentResult) -> bool {
    typed
        .layers
        .iter()
        .any(|l| l.annotations.iter().any(|a| matches!(&a.value, Some(Typed::Chunk(chunk)) if !chunk.text.is_empty())))
}

/// An empty document and a profile that cuts no chunks gain no text when
/// `chunk_text` is set. On a plain text the flag adds no row the unasked
/// call did not already have, and it does not move spans, token counts,
/// or the chunk cost.
#[tokio::test]
async fn chunk_text_invents_no_row_on_an_empty_or_unchunked_document() {
    let (s, mut c) = serve().await;
    let full_text = Some(PiiOutputOptions { full_text: true, ..Default::default() });
    let mut empty = chunked(OffsetMode::CodePoint, true, full_text);
    empty.text.clear();
    let typed = complete(&mut c, empty).await.typed.expect("the projection");
    assert!(typed.raw_text.is_empty(), "{typed:?}");
    assert!(chunk_facts(&typed).is_empty(), "{typed:?}");
    assert!(!any_chunk_text(&typed), "{typed:?}");

    // minimal-v1 stops at tokens: there is no chunk layer to fill.
    let plain = AnalyzePipelineRequest {
        doc_id: "doc-no-chunks".into(),
        text: "Caf\u{e9} stands alone \u{1F680}.".into(),
        offsets: OffsetMode::Utf16 as i32,
        profile: "minimal-v1".into(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf16 as i32, chunk_text: true }),
        ..Default::default()
    };
    let typed = complete(&mut c, plain).await.typed.expect("the projection");
    assert_eq!(typed.raw_text, "Caf\u{e9} stands alone \u{1F680}.");
    assert!(typed.layers.iter().all(|l| l.id != "turbo:chunks"), "{typed:?}");
    assert!(!any_chunk_text(&typed), "{typed:?}");

    // No markdown heading. The chunker may still answer a level-1 parent
    // over the chunk; the flag must not add one the unasked call lacks,
    // and each row's text is the source slice of its span.
    let text = "Caf\u{e9} opens the page \u{1F680}. A second sentence follows it.";
    let ask = |chunk_text| AnalyzePipelineRequest {
        doc_id: "doc-plain".into(),
        text: text.into(),
        offsets: OffsetMode::Utf16 as i32,
        steps: [
            "turbo-structure:blocks",
            "turbo-sentdetect:rules",
            "turbo-tokenize:uax29-untyped",
            "turbo:structure-boundaries",
            "turbo:subwords",
            "turbo:chunker",
        ]
        .into_iter()
        .map(String::from)
        .collect(),
        model: NAME.into(),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf16 as i32, chunk_text }),
        ..Default::default()
    };
    let asked = complete(&mut c, ask(true)).await.typed.expect("the projection");
    let mut plain_rows = chunk_facts(&asked);
    assert!(!plain_rows.is_empty(), "{asked:?}");
    for (start, end, _, _, _, chunk_text) in &plain_rows {
        assert_eq!(chunk_text, &slice(text, OffsetMode::Utf16, *start, *end), "{start}..{end}");
    }
    let unasked = complete(&mut c, ask(false)).await.typed.expect("the projection");
    assert!(chunk_facts(&unasked).iter().all(|row| row.5.is_empty()));
    for row in &mut plain_rows {
        row.5.clear();
    }
    assert_eq!(chunk_facts(&unasked), plain_rows, "bounds, cost, or token counts moved");
    s.stop().await;
}

/// Chunks cut on the source, projected onto the masked view: with
/// `chunk_text` each row's text is that view's own slice in the asked
/// unit, never the source address the mask removed.
#[tokio::test]
async fn chunk_text_on_the_masked_view_is_that_views_slice() {
    let (s, mut c) = serve().await;
    let text = "Caf\u{e9} notes \u{1F680}. Write to ana.view@example.com today.";
    let steps = [
        "turbo-structure:blocks",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:structure-boundaries",
        "turbo:subwords",
        "turbo:chunker",
        "turbo-pii:pii",
        "turbo-pii:masked",
    ];
    let pii_output = Some(PiiOutputOptions { full_text: true, rewritten_text: true, ..Default::default() });
    let req = |view, chunk_text| AnalyzePipelineRequest {
        doc_id: "doc-masked-text".into(),
        text: text.into(),
        offsets: OffsetMode::Utf16 as i32,
        steps: steps.iter().map(|s| (*s).to_owned()).collect(),
        model: NAME.into(),
        pii_output,
        typed_result: Some(TypedResultOptions { view, offsets: OffsetMode::Utf16 as i32, chunk_text }),
        ..Default::default()
    };
    let source = complete(&mut c, req(0, true)).await.typed.expect("the source projection");
    assert!(source.raw_text.contains("ana.view@example.com"), "{}", source.raw_text);
    let source_rows = chunk_facts(&source);
    assert!(source_rows.iter().any(|row| row.5.contains("ana.view@example.com")), "{source_rows:?}");
    for (start, end, _, _, _, chunk_text) in &source_rows {
        assert_eq!(chunk_text, &slice(&source.raw_text, OffsetMode::Utf16, *start, *end));
    }
    let masked_view =
        source.views.iter().position(|v| v.annotator.starts_with("turbo-pii:")).expect("a masked view") as u32;
    assert_ne!(masked_view, 0);

    let masked = complete(&mut c, req(masked_view, true)).await.typed.expect("the masked projection");
    assert!(!masked.raw_text.contains("ana.view"), "{}", masked.raw_text);
    assert_ne!(masked.raw_text, source.raw_text);
    let masked_rows = chunk_facts(&masked);
    assert!(!masked_rows.is_empty(), "the masked view dropped the chunks: {masked:?}");
    for (start, end, _, _, _, chunk_text) in &masked_rows {
        assert_eq!(chunk_text, &slice(&masked.raw_text, OffsetMode::Utf16, *start, *end), "{start}..{end}");
        assert!(!chunk_text.contains("ana.view"), "{chunk_text}");
    }
    let bare = complete(&mut c, req(masked_view, false)).await.typed.expect("the masked projection");
    assert!(chunk_facts(&bare).iter().all(|row| row.5.is_empty()));
    let mut cleared = masked_rows;
    for row in &mut cleared {
        row.5.clear();
    }
    assert_eq!(chunk_facts(&bare), cleared, "the flag moved bounds, cost, or token counts on the child view");
    s.stop().await;
}
