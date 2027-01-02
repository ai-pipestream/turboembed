//! `turbo:clause-boundaries` on `AnalyzeDocumentProgressive` (#5240): a
//! sentence longer than the chunk budget is cut inside, at its clause
//! boundaries first and between tokens where a clause is still too long,
//! so no chunk of it is over the budget.

#![cfg(feature = "full")]

mod common;

use tokio_stream::StreamExt as _;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::typed_annotation::Value as Typed;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, ChunkBudget, OffsetMode, TypedResultOptions};

use common::*;

/// One sentence of four clauses and no sentence end before its last
/// character.
const LONG_SENTENCE: &str = "The council met on the first day of the month, the members read the long report \
    on the river, the mayor asked for more time to study the plan, and the vote was put off until the next meeting.";

/// One sentence of forty words with no clause boundary in it.
const RUN_OF_WORDS: &str = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike \
    november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu alpha bravo charlie \
    delta echo foxtrot golf hotel india juliet kilo lima mike november.";

const WITHOUT: &[&str] = &[
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:subwords",
    "turbo:chunker",
];

const WITH: &[&str] = &[
    "turbo-sentdetect:rules",
    "turbo-tokenize:uax29-untyped",
    "turbo:structure-boundaries",
    "turbo:clause-boundaries",
    "turbo:subwords",
    "turbo:chunker",
];

const MAX_TOKENS: u32 = 16;

/// One leaf chunk: its span, token count, cut and over-budget mark.
#[derive(Debug)]
struct Leaf {
    start: usize,
    end: usize,
    tokens: u32,
    cut: String,
    over_budget: bool,
}

async fn leaves(c: &mut Analysis, text: &str, steps: &[&str]) -> Vec<Leaf> {
    let req = AnalyzePipelineRequest {
        doc_id: "doc-clause-cuts".into(),
        text: text.into(),
        offsets: OffsetMode::Utf8 as i32,
        steps: steps.iter().map(|&s| s.to_owned()).collect(),
        model: NAME.into(),
        chunk_budget: Some(ChunkBudget { max_tokens: MAX_TOKENS, target_tokens: 0, size_weight: 0 }),
        typed_result: Some(TypedResultOptions { view: 0, offsets: OffsetMode::Utf8 as i32, chunk_text: false }),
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
    layer
        .annotations
        .iter()
        .filter_map(|a| match (&a.value, &a.spans[..]) {
            (Some(Typed::Chunk(chunk)), [span]) if chunk.level == 0 => Some(Leaf {
                start: span.start as usize,
                end: span.end as usize,
                tokens: chunk.model_tokens,
                cut: chunk.cut_reason.clone(),
                over_budget: chunk.over_budget,
            }),
            (Some(Typed::Chunk(_)), [_]) => None,
            other => panic!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn a_long_sentence_is_one_over_budget_chunk_without_the_step() {
    let (s, mut c) = serve().await;
    let rows = leaves(&mut c, LONG_SENTENCE, WITHOUT).await;
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].over_budget, "{rows:?}");
    assert!(rows[0].tokens > MAX_TOKENS, "{rows:?}");
    s.stop().await;
}

#[tokio::test]
async fn the_step_cuts_a_long_sentence_into_chunks_that_fit() {
    let (s, mut c) = serve().await;
    let rows = leaves(&mut c, LONG_SENTENCE, WITH).await;
    assert_fits_and_covers(&rows, LONG_SENTENCE);
    // Its four clauses are its four chunks.
    assert_eq!(rows.len(), 4, "{rows:?}");
    assert!(rows.iter().skip(1).all(|r| r.cut == "clause"), "{rows:?}");
    for row in &rows[..3] {
        assert!(LONG_SENTENCE[..row.end].ends_with(','), "{row:?}");
    }
    s.stop().await;
}

#[tokio::test]
async fn a_clause_longer_than_the_budget_is_cut_between_words() {
    let (s, mut c) = serve().await;
    let rows = leaves(&mut c, RUN_OF_WORDS, WITH).await;
    assert_fits_and_covers(&rows, RUN_OF_WORDS);
    // No cut falls inside a word.
    for row in &rows[..rows.len() - 1] {
        assert_eq!(&RUN_OF_WORDS[row.end..row.end + 1], " ", "{row:?}");
    }
    s.stop().await;
}

#[tokio::test]
async fn the_step_works_with_a_normalizer_and_its_layer_alias() {
    let (s, mut c) = serve().await;
    let spaced = LONG_SENTENCE.replace(", ", ",  ");
    let steps = &[
        "turbo:normalize:whitespace",
        "turbo-sentdetect:rules",
        "turbo-tokenize:uax29-untyped",
        "turbo:structure-boundaries",
        "turbo:clause-cuts",
        "turbo:subwords",
        "turbo:chunker",
    ];
    let rows = leaves(&mut c, &spaced, steps).await;
    assert_fits_and_covers(&rows, &spaced);
    assert_eq!(rows.len(), 4, "{rows:?}");
    assert!(rows.iter().skip(1).all(|r| r.cut == "clause"), "{rows:?}");
    s.stop().await;
}

/// Every chunk fits the budget, and the chunks cover `text` in order with
/// only whitespace between two of them.
fn assert_fits_and_covers(rows: &[Leaf], text: &str) {
    assert!(rows.len() > 1, "{rows:?}");
    for row in rows {
        assert!(!row.over_budget, "{row:?}");
        assert!(row.tokens <= MAX_TOKENS, "{row:?}");
        assert!(row.start < row.end, "{row:?}");
    }
    assert_eq!(rows[0].start, 0, "{rows:?}");
    assert_eq!(rows[rows.len() - 1].end, text.len(), "{rows:?}");
    for pair in rows.windows(2) {
        assert!(pair[0].end <= pair[1].start, "{pair:?}");
        let between = &text[pair[0].end..pair[1].start];
        assert!(between.chars().all(char::is_whitespace), "{between:?} between {pair:?}");
    }
}
