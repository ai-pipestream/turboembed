//! `ProjectChunks` answers, for a budget the caller names, with the
//! optimizer's cuts and cost, the fill-and-cut plan and its cost, and how
//! close each of the optimizer's choices was (issue #4480). Runs in both
//! server builds.

#[path = "kserve/mod.rs"]
mod kserve;

use kserve::*;
use turbo_analysis::export::export;
use turbo_analysis::{Document, Key, ModelRef, Provenance, Span, Spans, ViewId};
use turbo_analysis_layers::{Block, Boundaries, Cut, Sentences, Structure, Subwords};
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::{
    BudgetSpec, ChunkPlanProto, CutDecisionProto, OffsetMode, ProjectChunksRequest, StrategyComparisonEntryProto,
};
use turbo_kserve::results::codecs::codecs;

/// Six sentences of three tokens (a token is a word). The first holds a
/// character of four UTF-8 bytes and two UTF-16 units, so an offset in the
/// wrong unit shows.
const SENTENCES: [&str; 6] = [
    "\u{1F600} cats purr.",
    "Cats nap often.",
    "Cats hunt mice.",
    "Rust compiles fast.",
    "Rust checks types.",
    "Rust ships code.",
];

/// What a cut after each sentence costs: the gap after the third is cheap.
const COSTS: [i32; 6] = [1000, 1000, 100, 1000, 1000, 1000];

fn text() -> String {
    SENTENCES.join(" ")
}

/// Where sentence `k` starts in bytes, the unit the layers use.
fn byte(k: usize) -> u32 {
    SENTENCES[..k].iter().map(|s| s.len() as u32 + 1).sum()
}

/// Where sentence `k` starts in UTF-16 units, the unit the requests ask for.
fn utf16(k: usize) -> u32 {
    text()[..byte(k) as usize].encode_utf16().count() as u32
}

/// The graph a pipeline hands over before chunking: sentences, the
/// model's subwords and the price of every gap, with `sections` as
/// top-level sections over runs of the sentences.
fn graph(sentences: &[(u32, u32)], sections: &[std::ops::Range<usize>]) -> Vec<u8> {
    let text = text();
    let mut doc = Document::new(text.as_str());
    let mut spans = Spans::new(ViewId::SOURCE);
    for &(start, end) in sentences {
        spans.push(Span::new(start, end));
    }
    doc.add(&Key::DEFAULT, Sentences { spans }, Provenance::by("test")).unwrap();
    let mut pieces = Spans::new(ViewId::SOURCE);
    let mut at = 0u32;
    for word in text.split(' ') {
        pieces.push(Span::new(at, at + word.len() as u32));
        at += word.len() as u32 + 1;
    }
    let ids = vec![0; pieces.len()];
    let model = ModelRef { id: "toy".into(), revision: "1".into(), sha256: "0".into() };
    doc.add(&Key::DEFAULT, Subwords { spans: pieces, ids, model, token: None }, Provenance::by("test")).unwrap();
    let n = sentences.len();
    let bounds = Boundaries { cost: COSTS.iter().copied().cycle().take(n).collect(), reason: vec![Cut::Sentence; n] };
    doc.add(&Key::DEFAULT, bounds, Provenance::by("test")).unwrap();
    if !sections.is_empty() {
        let mut spans = Spans::new(ViewId::SOURCE);
        for r in sections {
            spans.push(Span::new(byte(r.start), byte(r.end - 1) + SENTENCES[r.end - 1].len() as u32));
        }
        let n = sections.len();
        let structure = Structure { spans, kind: vec![Block::Section; n], parent: vec![None; n], depth: vec![0; n] };
        doc.add(&Key::DEFAULT, structure, Provenance::by("test")).unwrap();
    }
    export(&doc, codecs()).unwrap().to_bytes().unwrap()
}

fn whole_sentences() -> Vec<(u32, u32)> {
    (0..SENTENCES.len()).map(|k| (byte(k), byte(k) + SENTENCES[k].len() as u32)).collect()
}

fn spec(name: &str, max: u32, target: u32, fill_and_cut: bool) -> BudgetSpec {
    BudgetSpec {
        name: name.into(),
        max_tokens: max,
        target_tokens: target,
        size_weight: 1000,
        overhead: 0,
        fill_and_cut,
    }
}

async fn matrix(graph: Vec<u8>, budgets: Vec<BudgetSpec>) -> Vec<StrategyComparisonEntryProto> {
    let (server, _) = serve(1).await;
    let mut client = AnalysisServiceClient::connect(format!("http://{}", server.local_addr())).await.unwrap();
    let request = ProjectChunksRequest {
        graph,
        offsets: OffsetMode::Utf16 as i32,
        include_strategy_matrix: true,
        strategy_budgets: budgets,
        ..Default::default()
    };
    client.project_chunks(request).await.unwrap().into_inner().strategy_matrix.unwrap().strategies
}

fn decision(chunk: u32, best_cost: i64, second_best_cost: Option<i64>) -> CutDecisionProto {
    CutDecisionProto { chunk, best_cost, second_best_cost, margin: second_best_cost.map(|second| second - best_cost) }
}

#[tokio::test]
async fn one_call_answers_with_both_plans_and_a_margin_per_cut() {
    // Twelve tokens hold four sentences; the target is three.
    let budgets = vec![spec("lesson", 12, 9, true), spec("plain", 12, 9, false), spec("single", 3, 3, true)];
    let rows = matrix(graph(&whole_sentences(), &[]), budgets).await;
    assert_eq!(rows.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(), ["lesson", "plain", "single"]);

    // The optimizer cuts at the cheap gap: 100 for it, and both chunks on
    // the target.
    let lesson = &rows[0];
    assert_eq!(lesson.cut_starts, [utf16(0), utf16(3)]);
    assert_eq!((lesson.chunk_count, lesson.over_budget_count, lesson.total_cost), (2, 0, 100));
    // Fill and cut takes four sentences and pays a full sentence gap, plus
    // 111 for each chunk being three tokens off a target of nine.
    assert_eq!(
        lesson.fill_and_cut,
        Some(ChunkPlanProto {
            cut_starts: vec![utf16(0), utf16(4)],
            chunk_tokens: vec![12, 6],
            chunk_costs: vec![1000 + 111, 111],
            total_cost: 1222,
            over_budget_count: 0,
        })
    );
    // The first chunk: the plan costs 100 in all, and the next best place
    // to end it (after the fourth sentence, the fill-and-cut plan) 1222.
    // The second: nothing to pay, against 1555 for cutting it once more.
    assert_eq!(lesson.decisions, [decision(0, 100, Some(1222)), decision(1, 0, Some(1555))]);
    assert_eq!(lesson.decisions[0].margin, Some(1122));
    assert_eq!(lesson.decisions[0].best_cost, lesson.total_cost);

    // The decisions come with every optimizer row; the second plan only
    // where the budget asks.
    let plain = &rows[1];
    assert_eq!(plain.fill_and_cut, None);
    assert_eq!((plain.cut_starts.clone(), plain.total_cost), (lesson.cut_starts.clone(), lesson.total_cost));
    assert_eq!(plain.decisions, lesson.decisions);

    // One sentence per chunk leaves no other place to end a chunk: no
    // runner-up and no margin, and the two plans are the same.
    let single = &rows[2];
    let starts: Vec<u32> = (0..6).map(utf16).collect();
    assert_eq!(single.cut_starts, starts);
    assert_eq!(single.total_cost, 4100);
    let costs = vec![1000, 1000, 100, 1000, 1000, 0];
    let plan = ChunkPlanProto {
        cut_starts: starts,
        chunk_tokens: vec![3; 6],
        chunk_costs: costs.clone(),
        total_cost: 4100,
        over_budget_count: 0,
    };
    assert_eq!(single.fill_and_cut, Some(plan));
    let rest = |k: usize| costs[k..].iter().sum::<i64>();
    assert_eq!(single.decisions, (0..6).map(|k| decision(k as u32, rest(k), None)).collect::<Vec<_>>());
    assert!(single.decisions.iter().all(|d| d.margin.is_none()));
}

#[tokio::test]
async fn sections_keep_their_parent_rows_out_of_the_second_plan_and_the_decisions() {
    // Two sections of three sentences; seven tokens hold two sentences.
    let mut budget = spec("sections", 7, 6, true);
    let rows = matrix(graph(&whole_sentences(), &[0..3, 3..6]), vec![budget.clone()]).await;
    let row = &rows[0];
    // The entry lists every row: each section's parent, then its chunks.
    // One sentence then two costs what two then one costs, and the
    // earlier cut wins the tie.
    assert_eq!(row.cut_starts, [utf16(0), utf16(0), utf16(1), utf16(3), utf16(3), utf16(4)]);
    assert_eq!((row.chunk_count, row.total_cost), (6, 2500));
    // A decision names its row among those, and a parent row has none. The
    // tie shows as a margin of zero.
    assert_eq!(
        row.decisions,
        [
            decision(1, 1250, Some(1250)),
            decision(2, 0, Some(1500)),
            decision(4, 1250, Some(1250)),
            decision(5, 0, Some(1500))
        ]
    );
    assert_eq!(row.decisions[0].margin, Some(0));
    // Fill and cut stops at the section's end as well, and lists chunks only.
    assert_eq!(
        row.fill_and_cut,
        Some(ChunkPlanProto {
            cut_starts: vec![utf16(0), utf16(2), utf16(3), utf16(5)],
            chunk_tokens: vec![6, 3, 6, 3],
            chunk_costs: vec![1000, 250, 1000, 250],
            total_cost: 2500,
            over_budget_count: 0,
        })
    );

    // Without the sections it fills across where they were.
    budget.name = "flat".into();
    let flat = &matrix(graph(&whole_sentences(), &[]), vec![budget]).await[0];
    assert_eq!(flat.fill_and_cut.as_ref().unwrap().cut_starts, [utf16(0), utf16(2), utf16(4)]);
    assert_eq!(flat.decisions.iter().map(|d| d.chunk).collect::<Vec<_>>(), (0..flat.chunk_count).collect::<Vec<_>>());
}

#[tokio::test]
async fn the_fixed_rows_carry_decisions_for_the_optimizer_and_no_second_plan() {
    let rows = matrix(graph(&whole_sentences(), &[]), Vec::new()).await;
    assert_eq!(
        rows.iter().map(|r| r.name.as_str()).collect::<Vec<_>>(),
        ["greedy_sentences", "structure_only", "semantic_dp"]
    );
    assert!(rows.iter().all(|r| r.fill_and_cut.is_none()));
    // The packer of the fixed rows makes no decisions.
    assert!(rows[0].decisions.is_empty());
    // At 256 tokens everything is one chunk, chosen over a cut somewhere.
    for row in &rows[1..] {
        assert_eq!(row.chunk_count, 1, "{}", row.name);
        assert_eq!(row.decisions.len(), 1, "{}", row.name);
        let d = &row.decisions[0];
        assert_eq!((d.chunk, d.best_cost), (0, row.total_cost), "{}", row.name);
        assert!(d.margin.is_some_and(|m| m > 0), "{}: {d:?}", row.name);
    }
}

#[tokio::test]
async fn an_empty_sentence_keeps_its_plans_and_has_no_decisions() {
    // The decision trace wants nonempty sentences. A graph with an empty
    // one was answered before the decisions existed, and still is.
    let mut sentences = whole_sentences();
    let end = sentences[5].1;
    sentences.push((end, end));
    let rows = matrix(graph(&sentences, &[]), vec![spec("lesson", 12, 9, true)]).await;
    let row = &rows[0];
    assert_eq!(row.cut_starts, [utf16(0), utf16(3)]);
    assert!(row.decisions.is_empty());
    assert_eq!(row.fill_and_cut.as_ref().unwrap().cut_starts, [utf16(0), utf16(4)]);
}
