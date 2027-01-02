//! `turbo:source-items` on the wire (#5234): the references of the items a
//! `pipestream_document` was laid out from, in the graph and in the typed
//! result, so a client reads the items a chunk covers by span overlap.

use tonic::Code;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis_layers::SourceItems;
use turbo_kserve::proto::result::typed_annotation::Value;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, OffsetMode, SourceItemAnnotation, TypedAnnotation, TypedDocumentResult, TypedLayer,
    TypedResultOptions,
};
use turbo_kserve::results::document::codecs;
use turbo_structure::pipestream::seed_document;

use crate::pipestream_progressive::common;
use crate::pipestream_progressive::fixtures::{run_progressive, sample_pipestream_document};

fn layer<'a>(typed: &'a TypedDocumentResult, id: &str) -> &'a TypedLayer {
    typed.layers.iter().find(|l| l.id == id).unwrap_or_else(|| panic!("no {id} in the typed result"))
}

fn source_item(annotation: &TypedAnnotation) -> &SourceItemAnnotation {
    match annotation.value.as_ref() {
        Some(Value::SourceItem(item)) => item,
        other => panic!("turbo:source-items holds {other:?}"),
    }
}

fn overlaps(a: &TypedAnnotation, b: &TypedAnnotation) -> bool {
    a.spans.iter().any(|x| b.spans.iter().any(|y| x.start < y.end && y.start < x.end))
}

async fn typed_default(
    client: &mut common::Analysis,
    payload: &[u8],
    mode: OffsetMode,
) -> (Vec<u8>, TypedDocumentResult) {
    let (complete, _) = run_progressive(
        client,
        AnalyzePipelineRequest {
            doc_id: format!("source-items-{mode:?}"),
            profile: "default-v1".into(),
            model: common::NAME.into(),
            pipestream_document: payload.to_vec(),
            typed_result: Some(TypedResultOptions { view: 0, offsets: mode as i32, chunk_text: true }),
            ..Default::default()
        },
    )
    .await;
    let typed = complete.typed.expect("typed result");
    (complete.graph.to_vec(), typed)
}

#[tokio::test(flavor = "multi_thread")]
async fn the_typed_result_names_the_items_each_chunk_covers() {
    let (server, mut client) = common::serve().await;
    let payload = sample_pipestream_document(true);
    let (_, locator) = seed_document(&payload).unwrap();
    let seeded: Vec<_> = locator.items.iter().filter(|item| !item.span.is_empty()).collect();
    assert!(seeded.len() > 5, "the sample document has texts and table cells: {}", seeded.len());

    for mode in [OffsetMode::Utf8, OffsetMode::Utf16, OffsetMode::CodePoint] {
        let (graph, typed) = typed_default(&mut client, &payload, mode).await;

        let imported = import(&DocumentGraph::from_bytes(&graph).unwrap(), codecs()).unwrap();
        let in_graph = imported.get::<SourceItems>().expect("turbo:source-items in the graph");
        let refs: Vec<_> = in_graph.iter().map(|item| (item.span, item.self_ref.to_owned())).collect();
        assert_eq!(refs, seeded.iter().map(|item| (item.span, item.self_ref.clone())).collect::<Vec<_>>());

        let items = layer(&typed, "turbo:source-items");
        assert_eq!(items.annotations.len(), seeded.len(), "{mode:?}");
        for (annotation, want) in items.annotations.iter().zip(&seeded) {
            let got = source_item(annotation);
            assert_eq!(
                (got.self_ref.as_str(), got.container_ref.as_deref(), got.label.as_str(), got.furniture),
                (want.self_ref.as_str(), want.container_ref.as_deref(), want.label, want.furniture),
                "{mode:?}"
            );
            assert_eq!(annotation.spans.len(), 1, "{mode:?}: an item is one stretch of the source text");
            if mode == OffsetMode::Utf8 {
                assert_eq!((annotation.spans[0].start, annotation.spans[0].end), (want.span.start, want.span.end));
            }
        }

        let chunks = layer(&typed, "turbo:chunks");
        assert!(!chunks.annotations.is_empty(), "{mode:?}");
        for chunk in &chunks.annotations {
            let covered: Vec<_> = items
                .annotations
                .iter()
                .filter(|item| overlaps(chunk, item))
                .map(|a| &source_item(a).self_ref)
                .collect();
            assert!(!covered.is_empty(), "{mode:?}: a chunk at {:?} covers no source item", chunk.spans);
        }
        let zurich = items
            .annotations
            .iter()
            .filter(|a| source_item(a).self_ref == "#/texts/2")
            .map(|a| a.spans[0].end - a.spans[0].start)
            .collect::<Vec<_>>();
        let want_len = locator.items_for_ref("#/texts/2")[0].span;
        let text = &locator.text[want_len.start as usize..want_len.end as usize];
        let units = match mode {
            OffsetMode::Utf8 => text.len(),
            OffsetMode::Utf16 => text.encode_utf16().count(),
            _ => text.chars().count(),
        };
        assert_eq!(zurich, [units as u32], "{mode:?}: {text:?} in the result's offsets");
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_typed_document_with_a_nameless_source_item_is_refused() {
    let (server, mut client) = common::serve().await;
    let payload = sample_pipestream_document(true);
    let (_, typed) = typed_default(&mut client, &payload, OffsetMode::Utf8).await;

    let accepted = client.round_trip_typed_document(typed.clone()).await.unwrap().into_inner();
    assert_eq!(
        layer(&accepted, "turbo:source-items").annotations,
        layer(&typed, "turbo:source-items").annotations,
        "the items return as sent"
    );

    type Edit = fn(&mut SourceItemAnnotation);
    let cases: [(Edit, &str); 3] = [
        (|item| item.self_ref.clear(), "source_item has no self_ref"),
        (|item| item.label.clear(), "source_item has no label"),
        (|item| item.container_ref = Some(String::new()), "source_item has an empty container_ref"),
    ];
    for (edit, want) in cases {
        let mut broken = typed.clone();
        let items = broken.layers.iter_mut().find(|l| l.id == "turbo:source-items").unwrap();
        match items.annotations[1].value.as_mut() {
            Some(Value::SourceItem(item)) => edit(item),
            other => panic!("turbo:source-items holds {other:?}"),
        }
        let status = client.round_trip_typed_document(broken).await.expect_err(want);
        assert_eq!(status.code(), Code::InvalidArgument, "{want}: {status:?}");
        assert!(status.message().contains(want), "{want}: {}", status.message());
    }
    server.stop().await;
}
