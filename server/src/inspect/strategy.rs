//! Strategy comparison matrix (`greedy_sentences`, `structure_only`, and
//! `semantic_dp` chunking runs) for `ProjectChunks` (issue `#1220`), with
//! the optimizer's decision per chunk and, where a budget asks for it, the
//! fill-and-cut plan at that budget (issue `#4480`).

use turbo_analysis::{Annotator, Document, Error, Ix, IxRange, Key, Span, Spans};
use turbo_analysis_layers::{Boundaries, Chunks, Cut, Sentences, Structure, Subwords};
use turbo_chunker::compare::{Run, compare};
use turbo_chunker::{Budget, Chunker, ClauseCuts, Costs, DecisionMargin, StructureBoundaries};

use super::bindings::require_default_binding;
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::offsets::Offsetter;
use crate::proto::result::{
    BudgetSpec, ChunkPlanProto, CutDecisionProto, StrategyComparisonEntryProto, StrategyMatrixProto,
};

fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, message)
}

fn greedy_sentence_chunks(sentences: &Sentences, subwords: &Subwords, budget: Budget) -> Chunks {
    let view = sentences.spans.view();
    let n = sentences.spans.len();
    let (sub_starts, sub_ends) = subwords.spans.columns();
    let mut spans = Spans::<Chunks>::new(view);
    let mut sent_ranges = Vec::new();
    let mut cuts = Vec::new();
    let mut costs = Vec::new();
    let mut model_tokens = Vec::new();
    let mut over_budget = Vec::new();

    if n > 0 {
        let mut cur_start = 0usize;
        let mut cur_tokens = budget.overhead;
        for i in 0..n {
            let sp = sentences.spans.get(Ix::new(i as u32));
            let s_sub = sub_ends.partition_point(|&e| e <= sp.start);
            let e_sub = sub_starts.partition_point(|&s| s < sp.end).max(s_sub);
            let tok_count = (e_sub - s_sub) as u32;
            if i > cur_start && cur_tokens.saturating_add(tok_count) > budget.max {
                let first = sentences.spans.get(Ix::new(cur_start as u32));
                let last = sentences.spans.get(Ix::new((i - 1) as u32));
                spans.push(Span::new(first.start, last.end));
                sent_ranges.push(IxRange::new(cur_start as u32, i as u32));
                cuts.push(if cur_start == 0 { Cut::DocumentStart } else { Cut::Sentence });
                costs.push(0);
                model_tokens.push(cur_tokens);
                over_budget.push(cur_tokens > budget.max);
                cur_start = i;
                cur_tokens = budget.overhead.saturating_add(tok_count);
            } else {
                cur_tokens = cur_tokens.saturating_add(tok_count);
            }
        }
        let first = sentences.spans.get(Ix::new(cur_start as u32));
        let last = sentences.spans.get(Ix::new((n - 1) as u32));
        spans.push(Span::new(first.start, last.end));
        sent_ranges.push(IxRange::new(cur_start as u32, n as u32));
        cuts.push(if cur_start == 0 { Cut::DocumentStart } else { Cut::Sentence });
        costs.push(0);
        model_tokens.push(cur_tokens);
        over_budget.push(cur_tokens > budget.max);
    }

    let len = spans.len();
    Chunks {
        spans,
        level: vec![0; len],
        parent: vec![None; len],
        sentences: sent_ranges,
        cut: cuts,
        cost: costs,
        model_tokens,
        over_budget,
        prompt_overhead: budget.overhead,
    }
}

/// One row of the matrix before it is written: the plan, the decision
/// behind each row the optimizer cut, and the fill-and-cut plan when the
/// budget asked for one.
struct Plan {
    spec: BudgetSpec,
    chunks: Chunks,
    decisions: Vec<Option<DecisionMargin>>,
    fill: Option<Chunks>,
}

/// What the chunker reads besides its budget.
#[derive(Copy, Clone)]
struct Inputs<'a> {
    sentences: &'a Sentences,
    subwords: &'a Subwords,
    structure: Option<&'a Structure>,
    clauses: Option<&'a ClauseCuts>,
}

impl Inputs<'_> {
    /// The optimizer's chunks and its decision per row. The trace wants
    /// nonempty sentences, so a graph with an empty one gets the same
    /// chunks from the plain chunker and no decisions. Any other refusal is
    /// the plain chunker's own, worded as before.
    fn optimize(self, budget: Budget, bounds: &Boundaries) -> Result<(Chunks, Vec<Option<DecisionMargin>>), Error> {
        let Inputs { sentences, subwords, structure, clauses } = self;
        let chunker = Chunker { budget };
        match chunker.chunk_with_trace(sentences, subwords, bounds, structure, clauses) {
            Ok(trace) => {
                let decisions = trace.decisions().to_vec();
                Ok((trace.into_chunks(), decisions))
            }
            Err(_) => {
                let chunks = chunker.annotate((sentences, subwords, bounds, structure, clauses, None))?.0;
                Ok((chunks, Vec::new()))
            }
        }
    }
}

/// A cost as the wire carries it: saturated to the i64 range, like the
/// chunk costs of the layer.
fn wire_cost(cost: i128) -> i64 {
    cost.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

fn decisions_proto(decisions: &[Option<DecisionMargin>]) -> Vec<CutDecisionProto> {
    let row = |(chunk, d): (usize, &Option<DecisionMargin>)| {
        d.map(|d| CutDecisionProto {
            chunk: chunk as u32,
            best_cost: wire_cost(d.best_cost),
            second_best_cost: d.second_best_cost.map(wire_cost),
            margin: d.second_best_cost.map(|second| wire_cost(second.saturating_sub(d.best_cost))),
        })
    };
    decisions.iter().enumerate().filter_map(row).collect()
}

/// The level-0 rows of a plan: the chunks, without the sections' parents.
fn plan_proto(chunks: &Chunks, text: &str, offsetter: &Offsetter) -> ChunkPlanProto {
    let leaves: Vec<usize> = (0..chunks.spans.len()).filter(|&i| chunks.level[i] == 0).collect();
    let starts: Vec<u32> = leaves.iter().map(|&i| chunks.spans.get(Ix::new(i as u32)).start).collect();
    ChunkPlanProto {
        cut_starts: offsetter.column_to_wire(text, &starts),
        chunk_tokens: leaves.iter().map(|&i| chunks.model_tokens[i]).collect(),
        chunk_costs: leaves.iter().map(|&i| chunks.cost[i]).collect(),
        total_cost: leaves.iter().fold(0i64, |sum, &i| sum.saturating_add(chunks.cost[i])),
        over_budget_count: leaves.iter().filter(|&&i| chunks.over_budget[i]).count() as u32,
    }
}

/// The subwords the graph's chunks were cut in, the default ones where no
/// chunks name theirs.
fn counted_subwords(doc: &Document) -> Option<&Subwords> {
    let default = Key::<Subwords>::DEFAULT;
    let read =
        doc.provenance(Key::<Chunks>::DEFAULT.id()).and_then(|p| p.reads.iter().find(|k| k.ty == default.id().ty));
    doc.get_key(&read.map_or(default, |k| Key::named(k.name)))
}

pub(super) fn build_strategy_matrix(
    doc: &Document,
    text: &str,
    offsetter: &Offsetter,
    requested: &[BudgetSpec],
) -> Result<Option<StrategyMatrixProto>, Failure> {
    let (Some(sentences), Some(subwords), Some(bounds)) =
        (doc.get::<Sentences>(), counted_subwords(doc), doc.get::<Boundaries>())
    else {
        return Ok(None);
    };
    require_default_binding::<Boundaries, Sentences>(doc)?;
    require_default_binding::<ClauseCuts, Sentences>(doc)?;
    require_default_binding::<Chunks, Sentences>(doc)?;
    let inputs = Inputs { sentences, subwords, structure: doc.get::<Structure>(), clauses: doc.get::<ClauseCuts>() };

    let mut runs: Vec<Plan> = Vec::new();
    if requested.is_empty() {
        let base_spec = BudgetSpec {
            name: "semantic_dp".into(),
            max_tokens: 256,
            target_tokens: 192,
            size_weight: 1000,
            overhead: 2,
            fill_and_cut: false,
        };
        let budget = Budget { max: 256, target: 192, size_weight: 1000, overhead: 2 };
        let named = |name: &str| BudgetSpec { name: name.into(), ..base_spec.clone() };
        let chunks = greedy_sentence_chunks(sentences, subwords, budget);
        runs.push(Plan { spec: named("greedy_sentences"), chunks, decisions: Vec::new(), fill: None });

        let struct_bounds = StructureBoundaries { costs: Costs::default() }
            .annotate((sentences, inputs.structure))
            .map_err(|e| bad(format!("structure_only boundaries: {e}")))?
            .0;
        // Structure alone: this row never splits a sentence at clause cuts.
        let (chunks, decisions) = Inputs { clauses: None, ..inputs }
            .optimize(budget, &struct_bounds)
            .map_err(|e| bad(format!("structure_only chunker: {e}")))?;
        runs.push(Plan { spec: named("structure_only"), chunks, decisions, fill: None });

        let (chunks, decisions) =
            inputs.optimize(budget, bounds).map_err(|e| bad(format!("semantic_dp chunker: {e}")))?;
        runs.push(Plan { spec: base_spec, chunks, decisions, fill: None });
    } else {
        for (idx, spec) in requested.iter().cloned().enumerate() {
            if spec.max_tokens == 0 {
                return Err(bad(format!("strategy_budgets[{idx}].max_tokens must be > 0")));
            }
            let budget = Budget {
                max: spec.max_tokens,
                target: if spec.target_tokens == 0 { spec.max_tokens } else { spec.target_tokens },
                size_weight: spec.size_weight,
                overhead: spec.overhead,
            };
            let (chunks, decisions) =
                inputs.optimize(budget, bounds).map_err(|e| bad(format!("strategy_budgets[{idx}] chunker: {e}")))?;
            let fill = if spec.fill_and_cut {
                let Inputs { structure, clauses, .. } = inputs;
                let plan = Chunker { budget }
                    .fill_and_cut(sentences, subwords, bounds, structure, clauses)
                    .map_err(|e| bad(format!("strategy_budgets[{idx}] fill and cut: {e}")))?;
                Some(plan)
            } else {
                None
            };
            runs.push(Plan { spec, chunks, decisions, fill });
        }
    }

    let baseline_chunks = doc.get::<Chunks>().or_else(|| runs.last().map(|plan| &plan.chunks));
    let mut entries = Vec::with_capacity(runs.len());
    for Plan { spec, chunks, decisions, fill } in &runs {
        let (matched, disagreements) = if let Some(base) = baseline_chunks {
            // Only the counts of shared and differing cuts leave here, and
            // they are a matter of offsets. Costs would add the margins of
            // a disagreement, which no field carries, and would refuse a
            // run whose chunks start inside a sentence: every run that
            // split a sentence at its clause cuts (#4504).
            let unpriced = |chunks| Run { chunks, execution: None, pricing: None };
            let rep = compare(unpriced(base), unpriced(chunks)).map_err(|e| bad(format!("strategy compare: {e}")))?;
            (rep.matched as u32, rep.disagreements.len() as u32)
        } else {
            (0, 0)
        };
        let over_budget_count = chunks.over_budget.iter().filter(|&&ob| ob).count() as u32;
        let total_cost: i64 = chunks.cost.iter().copied().fold(0i64, i64::saturating_add);
        let starts_bytes: Vec<u32> =
            (0..chunks.spans.len()).map(|i| chunks.spans.get(Ix::new(i as u32)).start).collect();
        let cut_starts = offsetter.column_to_wire(text, &starts_bytes);
        entries.push(StrategyComparisonEntryProto {
            name: if spec.name.is_empty() { format!("max_{}", spec.max_tokens) } else { spec.name.clone() },
            budget: Some(spec.clone()),
            chunk_count: chunks.spans.len() as u32,
            over_budget_count,
            total_cost,
            matched_cuts_with_baseline: matched,
            disagreements_with_baseline: disagreements,
            cut_starts,
            fill_and_cut: fill.as_ref().map(|plan| plan_proto(plan, text, offsetter)),
            decisions: decisions_proto(decisions),
        });
    }

    Ok(Some(StrategyMatrixProto { strategies: entries }))
}
