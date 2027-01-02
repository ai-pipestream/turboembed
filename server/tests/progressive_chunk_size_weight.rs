//! `ChunkBudget.size_weight` sets the chunker's size weight on
//! `AnalyzeDocumentProgressive`, with 0 keeping the 1,000 default and
//! non-zero values cutting as `ProjectChunks` cuts under the same budget.

#![cfg(feature = "full")]

mod common;

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::proto::result::{
    AnalyzePipelineRequest, BudgetSpec, ChunkBudget, DocumentGraphResponse, OffsetMode, ProjectChunksRequest,
    TypedResultOptions,
};

use common::*;

/// Four eight-subword sentences in two paragraphs of plain text, with no
/// Markdown headings. With two special tokens of overhead per row, one
/// sentence is 10 tokens, one paragraph (two sentences) is 18, and both
/// paragraphs together are 34.
const PLAIN_TEXT: &str = "One short sentence opens the first page. One clear sentence leads the first part.\n\n\
    One brief sentence starts the next part. One final sentence ends the whole page.";

/// One row of the chunk layer: its span, level, token count, cost and text.
#[derive(Debug, PartialEq, Eq)]
struct Row {
    start: u32,
    end: u32,
    level: u32,
    tokens: u32,
    cost: i64,
    text: String,
}

async fn run_pipeline(c: &mut Analysis, chunk_budget: Option<ChunkBudget>) -> (DocumentGraphResponse, Vec<Row>) {
    let req = AnalyzePipelineRequest {
        doc_id: "doc-size-weight".into(),
        text: PLAIN_TEXT.into(),
        offsets: OffsetMode::Utf8 as i32,
        profile: "default-v1".into(),
        model: NAME.into(),
        chunk_budget,
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: true }),
        ..Default::default()
    };
    let mut stream = c.analyze_document_progressive(req).await.unwrap().into_inner();
    let mut done = None;
    while let Some(item) = stream.next().await {
        if let Some(Event::Complete(complete)) = item.unwrap().event {
            done = Some(complete);
        }
    }
    let done = done.expect("a complete event");
    let typed = done.typed.as_ref().expect("the typed projection");
    let layer = typed.layers.iter().find(|l| l.id == "turbo:chunks" && l.instance.is_empty()).expect("a chunk layer");
    let rows = layer
        .annotations
        .iter()
        .map(|a| match (&a.value, &a.spans[..]) {
            (Some(Typed::Chunk(chunk)), [span]) => Row {
                start: span.start,
                end: span.end,
                level: chunk.level,
                tokens: chunk.model_tokens,
                cost: chunk.cost,
                text: chunk.text.clone(),
            },
            other => panic!("{other:?}"),
        })
        .collect();
    (done, rows)
}

fn leaves(rows: &[Row]) -> Vec<&Row> {
    rows.iter().filter(|r| r.level == 0).collect()
}

fn chunk_hash(done: &DocumentGraphResponse) -> u64 {
    done.layers.iter().find(|l| l.layer == "turbo:chunks").expect("turbo:chunks").config_hash
}

#[tokio::test]
async fn zero_size_weight_keeps_the_default_graph_and_refuses_without_chunker() {
    let (s, mut c) = serve().await;

    // With max_tokens and target_tokens at 0, omitting chunk_budget, leaving
    // size_weight at 0 (its wire default when omitted), and setting
    // size_weight to 1,000 all write the same DocumentGraph bytes.
    let (unasked, unasked_rows) = run_pipeline(&mut c, None).await;
    let (all_zero, zero_rows) =
        run_pipeline(&mut c, Some(ChunkBudget { max_tokens: 0, target_tokens: 0, size_weight: 0 })).await;
    let (explicit_thousand, thousand_rows) =
        run_pipeline(&mut c, Some(ChunkBudget { max_tokens: 0, target_tokens: 0, size_weight: 1000 })).await;
    assert_eq!(all_zero.graph, unasked.graph);
    assert_eq!(explicit_thousand.graph, unasked.graph);
    assert_eq!(zero_rows, unasked_rows);
    assert_eq!(thousand_rows, unasked_rows);

    // Under explicit token bounds, size_weight 0 and 1,000 still produce
    // byte-for-byte identical DocumentGraph bytes.
    let (default_done, default_rows) =
        run_pipeline(&mut c, Some(ChunkBudget { max_tokens: 36, target_tokens: 12, size_weight: 0 })).await;
    let (unit_done, unit_rows) =
        run_pipeline(&mut c, Some(ChunkBudget { max_tokens: 36, target_tokens: 12, size_weight: 1000 })).await;
    assert_eq!(default_done.graph, unit_done.graph);
    assert_eq!(default_rows, unit_rows);
    assert_eq!(chunk_hash(&default_done), chunk_hash(&unit_done));

    // A non-zero size_weight on a profile with no chunker is refused on
    // field 19 before streaming.
    let err = c
        .analyze_document_progressive(AnalyzePipelineRequest {
            doc_id: "doc-no-chunker".into(),
            text: PLAIN_TEXT.into(),
            profile: "minimal-v1".into(),
            chunk_budget: Some(ChunkBudget { max_tokens: 0, target_tokens: 0, size_weight: 500 }),
            ..Default::default()
        })
        .await
        .expect_err("a size_weight with no chunker was served");
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err:?}");
    assert!(err.message().contains("the steps do not include turbo:chunker"), "{err:?}");

    s.stop().await;
}

#[tokio::test]
async fn non_zero_size_weights_move_plain_text_cuts_and_match_project_chunks() {
    let (s, mut c) = serve().await;

    // Fix max_tokens = 36 and target_tokens = 12 across three weights:
    // - 64 prices target distance below the 400 paragraph break and keeps
    //   all four sentences in one chunk (34 tokens, cost 215);
    // - 0 (default 1,000) cuts at the paragraph break into two 18-token
    //   chunks (costs 650 and 250);
    // - 8,000 pays the 1,000 sentence boundaries inside each paragraph to
    //   stay near the 12-token target, cutting four 10-token chunks.
    let budget = |size_weight| Some(ChunkBudget { max_tokens: 36, target_tokens: 12, size_weight });
    let (light_done, light_rows) = run_pipeline(&mut c, budget(64)).await;
    let (default_done, default_rows) = run_pipeline(&mut c, budget(0)).await;
    let (heavy_done, heavy_rows) = run_pipeline(&mut c, budget(8000)).await;

    let light_leaves = leaves(&light_rows);
    assert_eq!(light_leaves.len(), 1, "{light_rows:?}");
    assert_eq!((light_leaves[0].tokens, light_leaves[0].cost), (34, 215));
    assert_eq!(light_leaves[0].text, PLAIN_TEXT);

    let default_leaves = leaves(&default_rows);
    assert_eq!(default_leaves.len(), 2, "{default_rows:?}");
    assert_eq!(default_leaves.iter().map(|r| r.tokens).collect::<Vec<_>>(), [18, 18]);
    assert_eq!(default_leaves.iter().map(|r| r.cost).collect::<Vec<_>>(), [650, 250]);

    let heavy_leaves = leaves(&heavy_rows);
    assert_eq!(heavy_leaves.len(), 4, "{heavy_rows:?}");
    assert_eq!(heavy_leaves.iter().map(|r| r.tokens).collect::<Vec<_>>(), [10, 10, 10, 10]);
    assert_eq!(heavy_leaves.iter().map(|r| r.cost).collect::<Vec<_>>(), [1222, 622, 1222, 222]);

    assert_ne!(chunk_hash(&light_done), chunk_hash(&default_done));
    assert_ne!(chunk_hash(&heavy_done), chunk_hash(&default_done));

    // ProjectChunks with the same budgets (including the model's 2-token
    // overhead) cuts at the exact same boundaries and costs.
    let spec = |name: &str, size_weight| BudgetSpec {
        name: name.into(),
        max_tokens: 36,
        target_tokens: 12,
        size_weight,
        overhead: 2,
        fill_and_cut: false,
    };
    let projected = c
        .project_chunks(ProjectChunksRequest {
            graph: default_done.graph.to_vec(),
            offsets: OffsetMode::Utf8 as i32,
            include_strategy_matrix: true,
            strategy_budgets: vec![spec("w64", 64), spec("w1000", 1000), spec("w8000", 8000)],
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .strategy_matrix
        .expect("a strategy matrix")
        .strategies;
    assert_eq!(projected.len(), 3);
    for (entry, rows) in projected.iter().zip([&light_rows, &default_rows, &heavy_rows]) {
        let starts: Vec<u32> = rows.iter().map(|r| r.start).collect();
        let total_cost: i64 = rows.iter().map(|r| r.cost).sum();
        assert_eq!(entry.chunk_count, rows.len() as u32, "{}", entry.name);
        assert_eq!(entry.cut_starts, starts, "{}", entry.name);
        assert_eq!(entry.total_cost, total_cost, "{}", entry.name);
    }

    s.stop().await;
}
