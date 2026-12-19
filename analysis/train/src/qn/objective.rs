//! The negative log likelihood of the indexed events, with the L2 penalty.

use crate::error::Result;
use crate::index::DataIndex;
use crate::threads::run_all;

use super::{QnParams, inner_product, log_sum_of_exps};

/// The objective over the indexed events at a point
/// `x[outcome * features + feature]`, with the L2 penalty applied on top.
///
/// With `Threads` above one the work is split across that many threads
/// (at most one per processor and per event), in a way that keeps every sum in the
/// order the single threaded loops add it, so the value and the gradient
/// are the same, bit for bit, for every thread count:
///
/// - the value: each event's term is computed in parallel over ranges of
///   events, then the terms are added in event order;
/// - the gradient: first each event's log sum of exponentials in parallel
///   over ranges of events, then the gradient in parallel over disjoint
///   ranges of outcomes, each thread walking every event in order and
///   writing only its own outcomes' rows of the one shared gradient.
///   Each gradient element therefore receives its terms in event order,
///   as with one thread. The second phase recomputes an event's sums for
///   the thread's outcomes instead of keeping a table of probabilities.
pub(super) struct NegLogLikelihood<'i> {
    index: &'i DataIndex,
    pub(super) num_outcomes: usize,
    pub(super) num_features: usize,
    pub(super) dimension: usize,
    l2_cost: f64,
    /// Threads used for the passes over the events; one means the plain
    /// single threaded loops.
    threads: usize,
}

impl<'i> NegLogLikelihood<'i> {
    pub(super) fn new(index: &'i DataIndex, params: &QnParams) -> NegLogLikelihood<'i> {
        let num_outcomes = index.outcome_labels().len();
        let num_features = index.pred_labels().len();
        let threads = crate::threads::bounded(params.threads.max(1) as usize, index.num_unique_events());
        NegLogLikelihood {
            index,
            num_outcomes,
            num_features,
            dimension: num_outcomes * num_features,
            l2_cost: params.l2_cost,
            threads,
        }
    }

    /// The scratch `value_at` and `gradient_at` need: one sum per outcome,
    /// and with several threads two values per event.
    pub(super) fn scratch(&self) -> usize {
        if self.threads > 1 { 2 * self.index.num_unique_events() } else { self.num_outcomes }
    }

    #[inline]
    fn index_of(&self, outcome: usize, feature: u32) -> usize {
        outcome * self.num_features + feature as usize
    }

    /// Event `ei`'s sum for outcome `oi` under `x`.
    #[inline]
    fn sum(&self, ei: usize, oi: usize, x: &[f64]) -> f64 {
        let values = self.index.values(ei);
        let mut sum = 0.0;
        for (ai, &p) in self.index.context(ei).iter().enumerate() {
            let value = values.map_or(1.0, |v| f64::from(v[ai]));
            sum += value * x[self.index_of(oi, p)];
        }
        sum
    }

    /// Event `ei`'s sum per outcome under `x`, into `sums`.
    #[inline]
    fn sums(&self, ei: usize, x: &[f64], sums: &mut [f64]) {
        for (oi, sum) in sums.iter_mut().enumerate() {
            *sum = self.sum(ei, oi, x);
        }
    }

    /// Runs `work(first_event, out)` on contiguous ranges of `out`, one
    /// entry per event, one range per thread.
    fn per_event(&self, out: &mut [f64], work: impl Fn(usize, &mut [f64]) + Sync) -> Result<()> {
        let size = out.len().div_ceil(self.threads);
        let work = &work;
        run_all(out.chunks_mut(size).enumerate().map(|(t, part)| move || work(t * size, part)))
    }

    /// The events' log sums of exponentials under `x`, one per event.
    fn log_sums(&self, x: &[f64], lse: &mut [f64]) -> Result<()> {
        self.per_event(lse, |first, part| {
            let mut sums = vec![0.0; self.num_outcomes];
            for (i, out) in part.iter_mut().enumerate() {
                self.sums(first + i, x, &mut sums);
                *out = log_sum_of_exps(&sums);
            }
        })
    }

    /// The negative log likelihood plus the L2 term. With several threads
    /// the scratch keeps each event's log sum of exponentials for the
    /// `gradient_at` call that follows at the same point. The error is a
    /// worker thread the OS could not start.
    pub(super) fn value_at(&self, x: &[f64], scratch: &mut [f64]) -> Result<f64> {
        let mut value = 0.0;
        if self.threads == 1 {
            for ei in 0..self.index.num_unique_events() {
                self.sums(ei, x, scratch);
                let lse = log_sum_of_exps(scratch);
                let outcome = self.index.outcome(ei) as usize;
                value -= (scratch[outcome] - lse) * f64::from(self.index.seen(ei));
            }
        } else {
            let (lse, terms) = scratch.split_at_mut(self.index.num_unique_events());
            self.log_sums(x, lse)?;
            let lse = &*lse;
            self.per_event(terms, |first, part| {
                for (i, term) in part.iter_mut().enumerate() {
                    let ei = first + i;
                    let outcome = self.index.outcome(ei) as usize;
                    *term = (self.sum(ei, outcome, x) - lse[ei]) * f64::from(self.index.seen(ei));
                }
            })?;
            for &term in terms.iter() {
                value -= term;
            }
        }
        if self.l2_cost > 0.0 {
            value += self.l2_cost * inner_product(x, x);
        }
        Ok(value)
    }

    /// The gradient at `x` into `gradient`. It must follow a `value_at`
    /// call at the same `x` with the same scratch, as the minimizer
    /// always calls them: with several threads it reads the log sums
    /// that call left there.
    pub(super) fn gradient_at(&self, x: &[f64], scratch: &mut [f64], gradient: &mut [f64]) -> Result<()> {
        if self.threads == 1 {
            gradient.fill(0.0);
            self.gradient_of_events(x, scratch, gradient);
            if self.l2_cost > 0.0 {
                for (g, &xi) in gradient.iter_mut().zip(x) {
                    *g += 2.0 * self.l2_cost * xi;
                }
            }
            return Ok(());
        }
        let lse = &scratch[..self.index.num_unique_events()];
        let threads = self.threads.min(self.num_outcomes).max(1);
        let rows = self.num_outcomes.div_ceil(threads).max(1);
        let row_len = self.num_features;
        if row_len == 0 {
            return Ok(());
        }
        let parts = gradient.chunks_mut(rows * row_len).enumerate();
        run_all(parts.map(|(t, part)| move || self.gradient_of_outcomes(x, lse, t * rows, part)))
    }

    /// One thread's gradient over every event in order: the sums, the
    /// probabilities, then each context's terms.
    fn gradient_of_events(&self, x: &[f64], expectation: &mut [f64], gradient: &mut [f64]) {
        for ei in 0..self.index.num_unique_events() {
            self.sums(ei, x, expectation);
            let lse = log_sum_of_exps(expectation);
            for e in expectation.iter_mut() {
                *e = (*e - lse).exp();
            }
            let context = self.index.context(ei);
            let values = self.index.values(ei);
            let outcome = self.index.outcome(ei) as usize;
            let seen = f64::from(self.index.seen(ei));
            for (oi, &e) in expectation.iter().enumerate() {
                let empirical = if outcome == oi { 1.0 } else { 0.0 };
                for (ai, &p) in context.iter().enumerate() {
                    let value = values.map_or(1.0, |v| f64::from(v[ai]));
                    gradient[self.index_of(oi, p)] += value * (e - empirical) * seen;
                }
            }
        }
    }

    /// The gradient rows of the outcomes from `first` on, `rows` being
    /// those rows of the shared gradient: every event in order, each term
    /// as [`Self::gradient_of_events`] computes it, then the L2 term.
    fn gradient_of_outcomes(&self, x: &[f64], lse: &[f64], first: usize, rows: &mut [f64]) {
        rows.fill(0.0);
        let row_len = self.num_features;
        let count = rows.len() / row_len;
        for (ei, &lse) in lse.iter().enumerate() {
            let context = self.index.context(ei);
            let values = self.index.values(ei);
            let outcome = self.index.outcome(ei) as usize;
            let seen = f64::from(self.index.seen(ei));
            for r in 0..count {
                let oi = first + r;
                let e = (self.sum(ei, oi, x) - lse).exp();
                let empirical = if outcome == oi { 1.0 } else { 0.0 };
                let row = &mut rows[r * row_len..(r + 1) * row_len];
                for (ai, &p) in context.iter().enumerate() {
                    let value = values.map_or(1.0, |v| f64::from(v[ai]));
                    row[p as usize] += value * (e - empirical) * seen;
                }
            }
        }
        if self.l2_cost > 0.0 {
            let start = first * row_len;
            let end = start + rows.len();
            for (g, &xi) in rows.iter_mut().zip(&x[start..end]) {
                *g += 2.0 * self.l2_cost * xi;
            }
        }
    }
}
