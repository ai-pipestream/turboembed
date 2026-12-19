//! An iteration's pass over the events on several threads.
//!
//! The events are taken in blocks. For each block, the probabilities of
//! every event are computed in parallel over ranges of events; then the
//! expectations are added in parallel over disjoint ranges of predicates,
//! each thread walking the block's events in order and adding only into
//! its own predicates' parameters. Every expectation therefore receives
//! its terms in event order, and the log likelihood terms are added in
//! event order afterwards, exactly as the single threaded loop adds them:
//! the result does not depend on the thread count.

use super::{Chunk, Trainer};
use crate::error::Result;
use crate::threads::run_all;

/// Probabilities kept per block: about this many values.
const BLOCK_VALUES: usize = 1 << 20;

/// One event's result besides its probabilities.
#[derive(Clone, Copy, Default)]
struct Eval {
    log_likelihood: f64,
    seen: i32,
    correct: bool,
}

impl Trainer<'_> {
    /// The pass over every event into `expects` (zero on entry), on
    /// `self.threads` threads.
    pub(super) fn expectations_on_threads(&self, expects: &mut [f64]) -> Result<Chunk> {
        let n = self.index.num_unique_events();
        let outcomes = self.num_outcomes;
        let block = (BLOCK_VALUES / outcomes.max(1)).max(self.threads).min(n.max(1));
        let ranges = self.predicate_ranges();
        let mut dists = vec![0.0; block * outcomes];
        let mut evals = vec![Eval::default(); block];
        let mut out = Chunk { log_likelihood: 0.0, events: 0, correct: 0 };
        let mut first = 0;
        while first < n {
            let len = block.min(n - first);
            self.eval_block(first, &mut dists[..len * outcomes], &mut evals[..len])?;
            self.scatter_block(first, &dists[..len * outcomes], expects, &ranges)?;
            for e in &evals[..len] {
                out.log_likelihood += e.log_likelihood;
                out.events += e.seen;
                if e.correct {
                    out.correct += e.seen;
                }
            }
            first += len;
        }
        Ok(out)
    }

    /// The probabilities and results of the events from `first` on, one
    /// row of `dists` and one entry of `evals` per event.
    fn eval_block(&self, first: usize, dists: &mut [f64], evals: &mut [Eval]) -> Result<()> {
        let outcomes = self.num_outcomes;
        let per_thread = evals.len().div_ceil(self.threads);
        let parts = dists.chunks_mut(per_thread * outcomes).zip(evals.chunks_mut(per_thread)).enumerate();
        run_all(parts.map(|(t, (rows, evals))| {
            move || {
                for (i, (dist, e)) in rows.chunks_mut(outcomes).zip(evals.iter_mut()).enumerate() {
                    let (log_likelihood, seen, correct) = self.eval(first + t * per_thread + i, dist);
                    *e = Eval { log_likelihood, seen, correct };
                }
            }
        }))
    }

    /// The expectations of the events from `first` on, `dists` holding
    /// their probabilities, added into `expects` by `ranges` of predicates.
    fn scatter_block(&self, first: usize, dists: &[f64], expects: &mut [f64], ranges: &[(usize, usize)]) -> Result<()> {
        let outcomes = self.num_outcomes;
        let mut parts = Vec::with_capacity(ranges.len());
        let mut rest = expects;
        let mut offset = 0;
        for &(start, end) in ranges {
            let (part, tail) = std::mem::take(&mut rest).split_at_mut(end - offset);
            rest = tail;
            parts.push((start, &mut part[start - offset..]));
            offset = end;
        }
        run_all(parts.into_iter().map(|(start, part)| {
            move || {
                for (i, dist) in dists.chunks(outcomes).enumerate() {
                    self.scatter(first + i, dist, part, start);
                }
            }
        }))
    }

    /// The parameters cut at predicate boundaries into up to
    /// `self.threads` contiguous ranges of about equal length.
    fn predicate_ranges(&self) -> Vec<(usize, usize)> {
        let total = self.params.len();
        let want = self.threads.min(total.max(1));
        let mut ranges = Vec::with_capacity(want);
        let mut start = 0;
        for &boundary in &self.pattern_starts {
            let boundary = boundary as usize;
            let target = (ranges.len() + 1) * total / want;
            if boundary >= target && boundary > start && ranges.len() + 1 < want {
                ranges.push((start, boundary));
                start = boundary;
            }
        }
        ranges.push((start, total));
        ranges
    }
}
