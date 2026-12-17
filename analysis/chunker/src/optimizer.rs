//! Optional decision costs from the same DP used by `segment`, and the
//! fill-and-cut plan that DP is measured against.
use turbo_analysis::Error;
use turbo_analysis_layers::{Boundaries, Chunks, Sentences, Structure, Subwords};

use crate::{Budget, Chunker, ClauseCuts, Segment, chunk_cost, no_term};

/// Cost of the selected next cut versus the next cheapest distinct next
/// cut. Both include the optimal suffix, in integer boundary-cost units.
/// This is a local DP decision gap, not a certificate about any specific
/// alternate partition. A downstream tie does not make this cut a tie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecisionMargin {
    pub best_cost: i128,
    /// None when the budget allows only one next cut.
    pub second_best_cost: Option<i128>,
}

impl DecisionMargin {
    /// Best minus runner-up: negative for a strict preference, zero for
    /// a tie, None with no alternative. Arithmetic saturates like the DP.
    pub fn margin(self) -> Option<i128> {
        self.second_best_cost.map(|second| self.best_cost.saturating_sub(second))
    }
}

/// One decision per selected segment, in the same order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentTrace {
    pub segments: Vec<Segment>,
    pub decisions: Vec<DecisionMargin>,
}

/// Like [`crate::segment`], recording the runner-up at each selected cut.
/// Units must be in source order, so earliest unit end means earliest
/// byte offset. The caller supplies deterministic token and term functions.
pub fn segment_with_trace(
    cut: &[i32],
    tokens: impl Fn(usize, usize) -> u32,
    b: Budget,
    term: impl Fn(usize, usize) -> i64,
) -> SegmentTrace {
    solve::<true>(cut, tokens, b, term)
}

pub(crate) fn solve<const TRACE: bool>(
    cut: &[i32],
    tokens: impl Fn(usize, usize) -> u32,
    b: Budget,
    term: impl Fn(usize, usize) -> i64,
) -> SegmentTrace {
    let n = cut.len();
    let size = |i: usize, j: usize| u64::from(tokens(i, j)) + u64::from(b.overhead);
    let cost = |i: usize, j: usize| {
        let boundary = if j < n { cut[j - 1] } else { 0 };
        chunk_cost(boundary, size(i, j), b, term(i, j))
    };
    let mut best = vec![0i128; n + 1];
    let mut next = vec![n; n + 1];
    let mut second = if TRACE { vec![None; n] } else { Vec::new() };
    for i in (0..n).rev() {
        for j in i + 1..=n {
            if j - i > 1 && size(i, j) > u64::from(b.max) {
                break;
            }
            let c = cost(i, j).saturating_add(best[j]);
            if j == i + 1 {
                best[i] = c;
                next[i] = j;
            } else if c < best[i] {
                if TRACE {
                    second[i] = Some(best[i]);
                }
                best[i] = c;
                next[i] = j;
            } else if TRACE && second[i].is_none_or(|s| c < s) {
                second[i] = Some(c);
            }
        }
    }
    let mut out = SegmentTrace { segments: Vec::new(), decisions: Vec::new() };
    let mut i = 0;
    while i < n {
        let j = next[i];
        out.segments.push(Segment { start: i, end: j, tokens: size(i, j), cost: cost(i, j) });
        if TRACE {
            out.decisions.push(DecisionMargin { best_cost: best[i], second_best_cost: second[i] });
        }
        i = j;
    }
    out
}

/// Fill and cut: every chunk takes units until the next one would pass
/// the maximum, then cuts, with no look at what a cut costs or at what
/// follows. Units, sizes and prices are those of [`solve`], which could
/// have picked this plan, so it never costs less than the plan `solve`
/// picks. A unit over the maximum is a chunk of its own, as there.
pub(crate) fn fill(
    cut: &[i32],
    tokens: impl Fn(usize, usize) -> u32,
    b: Budget,
    term: impl Fn(usize, usize) -> i64,
) -> SegmentTrace {
    let n = cut.len();
    let size = |i: usize, j: usize| u64::from(tokens(i, j)) + u64::from(b.overhead);
    let mut out = SegmentTrace { segments: Vec::new(), decisions: Vec::new() };
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && size(i, j + 1) <= u64::from(b.max) {
            j += 1;
        }
        let boundary = if j < n { cut[j - 1] } else { 0 };
        let cost = chunk_cost(boundary, size(i, j), b, term(i, j));
        out.segments.push(Segment { start: i, end: j, tokens: size(i, j), cost });
        i = j;
    }
    out
}

impl Chunker {
    /// The fill-and-cut plan at this budget: the chunks a packer makes
    /// that takes sentences until the next would pass `budget.max`. It is
    /// the plan the optimizer's is compared with, so everything but the
    /// choice of cuts is the chunker's own: the same token counts, the
    /// same boundary costs and size penalty in each chunk's cost, no
    /// chunk across a top-level section (each section's parent row comes
    /// first, as in the chunker's layer), blocks that fit kept whole, and
    /// a sentence over the maximum split at its clause cuts when `clauses`
    /// is given. Its level-0 costs therefore never sum to less than the
    /// optimizer's. Tables are not read.
    pub fn fill_and_cut(
        &self,
        sentences: &Sentences,
        subwords: &Subwords,
        bounds: &Boundaries,
        structure: Option<&Structure>,
        clauses: Option<&ClauseCuts>,
    ) -> Result<Chunks, Error> {
        const ID: &str = "turbo:chunker-fill";
        self.chunk_record_tables(ID, sentences, subwords, bounds, structure, clauses, None, |_| no_term, None, true)
    }
}

type ClauseRow = (turbo_analysis::Span, u64, i128);

/// Search both sides of flexible cuts when the preferred partition overflows.
/// A boundary choice is shared by the chunks on either side of that cut.
pub(crate) fn fit_alternate_cuts(
    units: &[turbo_analysis::Span],
    breaks: &[crate::ClauseBreak],
    alternatives: &[(usize, turbo_analysis::Span)],
    sw_starts: &[u32],
    sw_ends: &[u32],
    budget: Budget,
    preferred_overflows: usize,
) -> Vec<ClauseRow> {
    use turbo_analysis::Span;

    let n = units.len();
    let mut cuts = Vec::with_capacity(n + 1);
    cuts.push([Some(Span::new(units[0].start, units[0].start)), None]);
    cuts.extend(units.windows(2).map(|w| [Some(Span::new(w[0].end, w[1].start)), None]));
    cuts.push([Some(Span::new(units[n - 1].end, units[n - 1].end)), None]);
    for &(i, gap) in alternatives {
        cuts[i][1] = Some(gap);
    }
    let counts: Vec<_> = cuts
        .iter()
        .map(|opts| {
            opts.map(|gap| {
                gap.map(|g| (sw_starts.partition_point(|&x| x < g.start), sw_ends.partition_point(|&x| x <= g.end)))
            })
        })
        .collect();

    // Minimize overflowing chunks first, then departures from the preferred
    // operator attachment, then the usual chunk cost.
    type Score = (usize, usize, i128);
    struct Step {
        score: Score,
        next: (usize, usize),
        row: ClauseRow,
    }
    let mut best: Vec<[Option<Step>; 2]> = (0..=n).map(|_| [None, None]).collect();
    best[n][0] = Some(Step { score: (0, 0, 0), next: (n, 0), row: (Span::new(0, 0), 0, 0) });
    for i in (0..n).rev() {
        for (side, start) in cuts[i].iter().enumerate() {
            let Some(start) = start else { continue };
            let Some((_, first)) = counts[i][side] else { continue };
            for j in i + 1..=n {
                let mut fits = false;
                for (end_side, end) in cuts[j].iter().enumerate() {
                    let Some(end) = end else { continue };
                    let Some((last, _)) = counts[j][end_side] else { continue };
                    let size = last.saturating_sub(first) as u64 + u64::from(budget.overhead);
                    let overflow = size > u64::from(budget.max);
                    fits |= !overflow;
                    if start.end >= end.start || (overflow && j > i + 1) {
                        continue;
                    }
                    let Some(suffix) = &best[j][end_side] else { continue };
                    let closing = breaks.get(j - 1).and_then(|b| b.fallback_cost()).unwrap_or(0);
                    let cost = chunk_cost(closing, size, budget, 0);
                    let score = (
                        suffix.score.0 + usize::from(overflow),
                        suffix.score.1 + end_side,
                        cost.saturating_add(suffix.score.2),
                    );
                    if best[i][side].as_ref().is_none_or(|step| score < step.score) {
                        best[i][side] = Some(Step {
                            score,
                            next: (j, end_side),
                            row: (Span::new(start.end, end.start), size, cost),
                        });
                    }
                }
                // Subsequent boundaries are farther right for both attachments.
                if !fits {
                    break;
                }
            }
        }
    }
    let mut rows = Vec::new();
    let mut at = (0, 0);
    if best[0][0].as_ref().is_some_and(|step| step.score.0 < preferred_overflows) {
        while at.0 < n {
            let step = best[at.0][at.1].as_ref().expect("selected cut has a complete suffix");
            rows.push(step.row);
            at = step.next;
        }
    }
    rows
}
