//! The fill-and-cut plan (`Chunker::fill_and_cut`, issue #4480): the plan
//! the optimizer is compared with. It packs sentences to the maximum with
//! the chunker's own units, token counts and prices.

use turbo_analysis::*;
use turbo_analysis_layers::{Block, Boundaries, Chunks, Cut, Sentences, Structure, Subwords};
use turbo_chunker::{Budget, Chunker, ClauseBreak, ClauseCuts, SentenceClauseCuts, penalty};

fn model() -> ModelRef {
    ModelRef { id: "toy".into(), revision: "1".into(), sha256: "0".into() }
}

/// Sentences of the given token counts, laid end to end: each token is
/// one byte and one byte lies between two sentences.
fn layers(tokens: &[u32]) -> (Sentences, Subwords) {
    let (mut sentences, mut pieces) = (Spans::new(ViewId::SOURCE), Spans::new(ViewId::SOURCE));
    let mut at = 0;
    for &t in tokens {
        sentences.push(Span::new(at, at + t));
        for k in 0..t {
            pieces.push(Span::new(at + k, at + k + 1));
        }
        at += t + 1;
    }
    let ids = vec![0; pieces.len()];
    (Sentences { spans: sentences }, Subwords { spans: pieces, ids, model: model(), token: None })
}

fn sentence_costs(cost: &[i32]) -> Boundaries {
    Boundaries { cost: cost.to_vec(), reason: vec![Cut::Sentence; cost.len()] }
}

/// Top-level sections over runs of the sentences of `layers`.
fn sections(sentences: &Sentences, runs: &[std::ops::Range<u32>]) -> Structure {
    let mut spans = Spans::new(ViewId::SOURCE);
    for r in runs {
        spans.push(Span::new(sentences.spans.get(Ix::new(r.start)).start, sentences.spans.get(Ix::new(r.end - 1)).end));
    }
    let n = runs.len();
    Structure { spans, kind: vec![Block::Section; n], parent: vec![None; n], depth: vec![0; n] }
}

fn leaves(c: &Chunks) -> Vec<usize> {
    (0..c.spans.len()).filter(|&i| c.level[i] == 0).collect()
}

fn leaf_total(c: &Chunks) -> i128 {
    leaves(c).into_iter().map(|i| i128::from(c.cost[i])).sum()
}

fn sentence_runs(c: &Chunks) -> Vec<(u32, u32)> {
    leaves(c).into_iter().map(|i| (c.sentences[i].start.get() as u32, c.sentences[i].end.get() as u32)).collect()
}

fn optimized(budget: Budget, s: &Sentences, w: &Subwords, b: &Boundaries, st: Option<&Structure>) -> Chunks {
    Chunker { budget }.annotate((s, w, b, st, None, None)).unwrap().0
}

#[test]
fn it_fills_to_the_maximum_and_prices_each_chunk_as_the_optimizer_does() {
    // Six sentences of three tokens. The gap after the third is cheap, and
    // the optimizer cuts there. Filling to twelve tokens takes four.
    let (s, w) = layers(&[3; 6]);
    let b = sentence_costs(&[1000, 1000, 100, 1000, 1000, 1000]);
    let budget = Budget { max: 12, target: 9, size_weight: 1000, overhead: 0 };

    let fill = Chunker { budget }.fill_and_cut(&s, &w, &b, None, None).unwrap();
    assert_eq!(sentence_runs(&fill), [(0, 4), (4, 6)]);
    assert_eq!(fill.model_tokens, [12, 6]);
    assert_eq!(fill.cut, [Cut::DocumentStart, Cut::Sentence]);
    assert_eq!(fill.over_budget, [false, false]);
    assert_eq!(fill.level, [0, 0]);
    // The boundary that closes the chunk plus the size penalty: a sentence
    // gap and 12 tokens against a target of 9, then no boundary and 6.
    assert_eq!(penalty(12, budget), 111);
    assert_eq!(penalty(6, budget), 111);
    assert_eq!(fill.cost, [1000 + 111, 111]);
    fill.check().unwrap();

    let best = optimized(budget, &s, &w, &b, None);
    assert_eq!(sentence_runs(&best), [(0, 3), (3, 6)]);
    assert_eq!(best.cost, [100, 0]);
}

#[test]
fn the_overhead_counts_against_the_maximum() {
    let (s, w) = layers(&[3; 4]);
    let b = sentence_costs(&[1000; 4]);
    let budget = |overhead| Budget { max: 8, target: 8, size_weight: 0, overhead };
    let fill = |overhead| Chunker { budget: budget(overhead) }.fill_and_cut(&s, &w, &b, None, None).unwrap();
    assert_eq!(sentence_runs(&fill(2)), [(0, 2), (2, 4)]);
    assert_eq!(fill(2).model_tokens, [8, 8]);
    assert_eq!(fill(2).prompt_overhead, 2);
    // One more token of overhead and two sentences no longer fit.
    assert_eq!(sentence_runs(&fill(3)), [(0, 1), (1, 2), (2, 3), (3, 4)]);
}

#[test]
fn it_never_fills_across_a_section_and_keeps_the_parent_rows() {
    let (s, w) = layers(&[3; 6]);
    let b = sentence_costs(&[1000; 6]);
    let st = sections(&s, &[0..3, 3..6]);
    let budget = Budget { max: 7, target: 6, size_weight: 1000, overhead: 0 };

    // Without the sections it packs pairs from the start.
    let blind = Chunker { budget }.fill_and_cut(&s, &w, &b, None, None).unwrap();
    assert_eq!(sentence_runs(&blind), [(0, 2), (2, 4), (4, 6)]);

    let fill = Chunker { budget }.fill_and_cut(&s, &w, &b, Some(&st), None).unwrap();
    assert_eq!(fill.level, [1, 0, 0, 1, 0, 0]);
    assert_eq!(sentence_runs(&fill), [(0, 2), (2, 3), (3, 5), (5, 6)]);
    assert_eq!(
        fill.cut,
        [Cut::DocumentStart, Cut::DocumentStart, Cut::Sentence, Cut::Section, Cut::Section, Cut::Sentence]
    );
    // The end of a section is free, as for the optimizer.
    assert_eq!(fill.cost, [0, 1000, penalty(3, budget) as i64, 0, 1000, penalty(3, budget) as i64]);
    fill.check().unwrap();
}

#[test]
fn a_sentence_over_the_maximum_is_alone_and_marked() {
    let (s, w) = layers(&[2, 9, 2, 2]);
    let b = sentence_costs(&[1000; 4]);
    let budget = Budget { max: 4, target: 4, size_weight: 0, overhead: 0 };
    let fill = Chunker { budget }.fill_and_cut(&s, &w, &b, None, None).unwrap();
    assert_eq!(sentence_runs(&fill), [(0, 1), (1, 2), (2, 4)]);
    assert_eq!(fill.over_budget, [false, true, false]);
    assert_eq!(fill.model_tokens, [2, 9, 4]);
}

#[test]
fn a_sentence_over_the_maximum_is_split_at_its_clause_cuts_as_the_optimizer_splits_it() {
    let (s, w) = layers(&[2, 8, 2]);
    let b = sentence_costs(&[1000; 3]);
    let at = s.spans.get(Ix::new(1)).start;
    let whole = |tokens: Vec<Span>| SentenceClauseCuts {
        cut_gaps: vec![],
        alternate_gaps: vec![],
        breaks: vec![ClauseBreak::Token(0); tokens.len().saturating_sub(1)],
        tokens,
    };
    let cl = ClauseCuts {
        sentences: vec![
            whole(vec![]),
            whole((0..4).map(|k| Span::new(at + 2 * k, at + 2 * k + 2)).collect()),
            whole(vec![]),
        ],
    };
    let budget = Budget { max: 4, target: 4, size_weight: 1000, overhead: 0 };
    let c = Chunker { budget };
    let fill = c.fill_and_cut(&s, &w, &b, None, Some(&cl)).unwrap();
    let best = c.annotate((&s, &w, &b, None, Some(&cl), None)).unwrap().0;
    assert!(fill.cut.contains(&Cut::Clause), "{:?}", fill.cut);
    assert_eq!(fill.over_budget, vec![false; fill.spans.len()]);
    // Nothing is left to choose here, so the two plans are one.
    assert_eq!(
        fill.spans.iter().map(|(_, s)| s).collect::<Vec<_>>(),
        best.spans.iter().map(|(_, s)| s).collect::<Vec<_>>()
    );
    assert_eq!((fill.cost, fill.model_tokens, fill.cut), (best.cost, best.model_tokens, best.cut));
}

/// The sample of the chunking lesson (#4424) as its embedding model counts
/// it: 17 sentences in four paragraphs. The expected cuts and costs were
/// worked out apart from this crate when the lesson was researched: the
/// table fill written again from the served layers, and every plan priced
/// by brute force.
#[test]
fn the_lesson_sample_gives_the_researched_plans_and_margins() {
    let tokens = [9, 12, 11, 10, 8, 13, 12, 10, 7, 12, 10, 9, 6, 9, 13, 10, 11];
    let (s, w) = layers(&tokens);
    let mut cost = vec![1000; 17];
    for paragraph_end in [4, 8, 12] {
        cost[paragraph_end - 1] = 400;
    }
    let b = sentence_costs(&cost);
    // The pipeline's budget for a maximum: half of it as the target, and
    // twice the target as the size weight.
    let budget = |max: u32| Budget { max, target: max / 2, size_weight: max, overhead: 0 };
    let cuts = |c: &Chunks| sentence_runs(c)[1..].iter().map(|r| r.0).collect::<Vec<_>>();
    // Per maximum: the optimizer's cuts (after sentence) and cost, then
    // fill and cut's.
    type Plan<'a> = (&'a [u32], i128);
    let table: [(u32, Plan, Plan); 5] = [
        (40, (&[3, 6, 8, 12, 15], 3864), (&[3, 6, 9, 13, 16], 5084)),
        (48, (&[4, 8, 13], 1920), (&[4, 8, 13], 1920)),
        (56, (&[4, 8, 12], 1268), (&[5, 10, 15], 3110)),
        (64, (&[4, 8, 12], 1233), (&[6, 12], 1527)),
        (96, (&[8], 520), (&[9], 1122)),
    ];
    for (max, best_plan, fill_plan) in table {
        let best = optimized(budget(max), &s, &w, &b, None);
        assert_eq!((cuts(&best).as_slice(), leaf_total(&best)), best_plan, "optimizer at {max}");
        let fill = Chunker { budget: budget(max) }.fill_and_cut(&s, &w, &b, None, None).unwrap();
        assert_eq!((cuts(&fill).as_slice(), leaf_total(&fill)), fill_plan, "fill and cut at {max}");
    }
    // How close each choice was at 64: what the next best end of each
    // chunk would have cost more.
    let trace = Chunker { budget: budget(64) }.chunk_with_trace(&s, &w, &b, None, None).unwrap();
    let margins: Vec<i128> = trace.decisions().iter().map(|d| -d.unwrap().margin().unwrap()).collect();
    assert_eq!(margins, [294, 607, 596, 990]);
}

/// A small generator with a fixed sequence (no dependency).
struct Lcg(u64);
impl Lcg {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32) % n
    }
}

#[test]
fn every_chunk_is_full_and_the_plan_never_costs_less_than_the_optimizers() {
    let mut rng = Lcg(4480);
    let (mut strictly_worse, mut equal) = (0, 0);
    for case in 0..400 {
        let n = 1 + rng.below(12) as usize;
        let tokens: Vec<u32> = (0..n).map(|_| 1 + rng.below(9)).collect();
        let cost: Vec<i32> = (0..n).map(|_| [0, 100, 400, 600, 1000, 5000][rng.below(6) as usize]).collect();
        let (s, w) = layers(&tokens);
        let b = sentence_costs(&cost);
        let max = 4 + rng.below(16);
        let budget =
            Budget { max, target: 1 + rng.below(max), size_weight: rng.below(3) * 500, overhead: rng.below(3) };
        let split = 1 + rng.below(n as u32);
        let st = (case % 2 == 1 && (split as usize) < n).then(|| sections(&s, &[0..split, split..n as u32]));

        let fill = Chunker { budget }.fill_and_cut(&s, &w, &b, st.as_ref(), None).unwrap();
        let best = optimized(budget, &s, &w, &b, st.as_ref());
        fill.check().unwrap();
        assert!(leaf_total(&fill) >= leaf_total(&best), "case {case}: {:?} against {:?}", fill.cost, best.cost);
        if leaf_total(&fill) > leaf_total(&best) {
            strictly_worse += 1;
        } else {
            equal += 1;
        }

        // The leaves cover every sentence once, in order.
        let runs = sentence_runs(&fill);
        assert_eq!(runs.first().map(|r| r.0), Some(0));
        assert_eq!(runs.last().map(|r| r.1), Some(n as u32));
        assert!(runs.windows(2).all(|p| p[0].1 == p[1].0));
        // The same sections as the optimizer's plan.
        let parents =
            |c: &Chunks| (0..c.spans.len()).filter(|&i| c.level[i] == 1).map(|i| c.sentences[i]).collect::<Vec<_>>();
        assert_eq!(parents(&fill), parents(&best));

        let size = |a: u32, z: u32| tokens[a as usize..z as usize].iter().sum::<u32>() + budget.overhead;
        let section_end = |a: u32| match &st {
            Some(_) if a < split => split,
            _ => n as u32,
        };
        for (k, &(a, z)) in runs.iter().enumerate() {
            let i = leaves(&fill)[k];
            assert_eq!(fill.model_tokens[i], size(a, z));
            // Over the maximum only when one sentence alone is.
            assert_eq!(fill.over_budget[i], size(a, z) > max);
            assert!(size(a, z) <= max || z - a == 1, "case {case}: chunk {a}..{z}");
            // Full: the next sentence of its section would not have fit.
            assert!(z == section_end(a) || size(a, z + 1) > max, "case {case}: chunk {a}..{z} could take one more");
            let closing = if z == section_end(a) { 0 } else { i128::from(cost[z as usize - 1]) };
            assert_eq!(i128::from(fill.cost[i]), closing + penalty(u64::from(size(a, z)), budget), "case {case}");
        }
    }
    // The generator reaches both outcomes, so neither assertion is idle.
    assert!(strictly_worse > 50 && equal > 50, "{strictly_worse} worse, {equal} equal");
}

#[test]
fn it_refuses_what_the_chunker_refuses_under_its_own_name() {
    let (s, w) = layers(&[3; 3]);
    let budget = Budget { max: 8, target: 8, size_weight: 0, overhead: 0 };
    let Err(err) = Chunker { budget }.fill_and_cut(&s, &w, &sentence_costs(&[1000; 2]), None, None) else {
        panic!("two boundary costs for three sentences were accepted");
    };
    let text = err.to_string();
    assert!(text.contains("turbo:chunker-fill"), "{text}");
    assert!(text.contains("2 boundary costs and 2 reasons for 3 sentences"), "{text}");
}

#[test]
fn no_sentences_make_no_chunks() {
    let (s, w) = layers(&[]);
    let budget = Budget { max: 8, target: 8, size_weight: 0, overhead: 0 };
    let fill = Chunker { budget }.fill_and_cut(&s, &w, &sentence_costs(&[]), None, None).unwrap();
    assert_eq!(fill.spans.len(), 0);
}
