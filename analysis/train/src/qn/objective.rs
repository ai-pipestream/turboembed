//! The negative log likelihood of the indexed events, with the L2 penalty.

use crate::error::Result;
use crate::index::DataIndex;
use crate::threads::run_all;

use super::{QnParams, inner_product, log_sum_of_exps};

/// The objective over the indexed events at a point
/// `x[outcome * features + feature]`, with the L2 penalty applied on top.
///
/// The point is laid out outcome by outcome, but an event reads it
/// feature by feature: for each feature of its context, that feature's
/// parameter for every outcome. So `value_at` first copies the point into
/// the scratch feature by feature (`[feature * outcomes + outcome]`),
/// where a feature's parameters are neighbours, and the gradient is
/// collected in that layout too and copied out at the end. No sum changes
/// its order by this: an event's sum for an outcome still adds its
/// context in context order, and a gradient element its events in event
/// order.
///
/// With `Threads` above one the work is split across that many threads
/// (at most one per processor and per event), in a way that keeps every sum in the
/// order the single threaded loops add it, so the value and the gradient
/// are the same, bit for bit, for every thread count:
///
/// - the value: each event's log sum of exponentials and its term are
///   computed in parallel over ranges of events, then the terms are added
///   in event order;
/// - the gradient: in parallel over disjoint ranges of outcomes, each
///   thread walking every event in order with the log sums the value left
///   in the scratch, and collecting only its own outcomes' elements.
///   Each gradient element therefore receives its terms in event order,
///   as with one thread. A thread recomputes an event's sums for its
///   outcomes instead of keeping a table of probabilities.
pub(super) struct NegLogLikelihood<'i> {
    index: &'i DataIndex,
    pub(super) num_outcomes: usize,
    pub(super) num_features: usize,
    pub(super) dimension: usize,
    l2_cost: f64,
    /// Threads used for the passes over the events; one means no thread
    /// is started.
    threads: usize,
}

/// The scratch between a `value_at` call and the `gradient_at` call at
/// the same point.
struct Scratch<'s> {
    /// The point by feature: `[feature * outcomes + outcome]`.
    point: &'s mut [f64],
    /// The gradient while it is collected, each thread's outcomes by
    /// feature.
    collected: &'s mut [f64],
    /// Each event's log sum of exponentials.
    lse: &'s mut [f64],
    /// Each event's term of the value.
    terms: &'s mut [f64],
}

/// Rows moved together by [`transpose`], so that the scattered side of
/// the copy stays within a few cache lines per row.
const TRANSPOSE_ROWS: usize = 16;

/// Up to this many outcomes the loops over them are compiled for the
/// exact count.
const NARROW: usize = 8;

/// Evaluates `$work` with `$sums` a zeroed slice of `$count` sums. For a
/// count up to [`NARROW`] the slice has a length the compiler knows, so
/// the inlined loops over it are of exactly that length.
macro_rules! with_sums {
    ($count:expr, $sums:ident => $work:expr) => {{
        let mut narrow = [0.0; NARROW];
        macro_rules! fixed {
            ($n:literal) => {{
                let $sums = &mut narrow[..$n];
                $work
            }};
        }
        match $count {
            1 => fixed!(1),
            2 => fixed!(2),
            3 => fixed!(3),
            4 => fixed!(4),
            5 => fixed!(5),
            6 => fixed!(6),
            7 => fixed!(7),
            8 => fixed!(8),
            count => {
                let $sums = &mut vec![0.0; count][..];
                $work
            }
        }
    }};
}

/// `dst[r * cols + c] = src[c * src_cols + first + r]`: the rows of `dst`
/// are the columns of `src` from `first` on.
fn transpose(src: &[f64], src_cols: usize, first: usize, dst: &mut [f64], cols: usize) {
    for (block, rows) in dst.chunks_mut(TRANSPOSE_ROWS * cols).enumerate() {
        let r0 = first + block * TRANSPOSE_ROWS;
        let count = rows.len() / cols;
        for c in 0..cols {
            let from = &src[c * src_cols + r0..c * src_cols + r0 + count];
            for (r, &v) in from.iter().enumerate() {
                rows[r * cols + c] = v;
            }
        }
    }
}

/// Runs the jobs, each on its own thread unless there is only one.
fn run<F: FnOnce() + Send>(mut jobs: Vec<F>) -> Result<()> {
    if jobs.len() == 1 {
        jobs.remove(0)();
        return Ok(());
    }
    run_all(jobs)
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

    /// The scratch `value_at` and `gradient_at` need: the point and the
    /// gradient by feature, and two values per event.
    pub(super) fn scratch(&self) -> usize {
        2 * self.dimension + 2 * self.index.num_unique_events()
    }

    fn split<'s>(&self, scratch: &'s mut [f64]) -> Scratch<'s> {
        let events = self.index.num_unique_events();
        let (point, rest) = scratch.split_at_mut(self.dimension);
        let (collected, rest) = rest.split_at_mut(self.dimension);
        let (lse, terms) = rest.split_at_mut(events);
        Scratch { point, collected, lse, terms }
    }

    /// Event `ei`'s sums for the outcomes from `first` on, one per entry
    /// of `sums`, under the point laid out by feature. Inlined so that a
    /// caller with a fixed number of sums gets loops of that length.
    #[inline(always)]
    fn sums(&self, ei: usize, point: &[f64], first: usize, sums: &mut [f64]) {
        sums.fill(0.0);
        let count = sums.len();
        let context = self.index.context(ei);
        match self.index.values(ei) {
            None => {
                for &p in context {
                    let at = p as usize * self.num_outcomes + first;
                    for (sum, &x) in sums.iter_mut().zip(&point[at..at + count]) {
                        *sum += x;
                    }
                }
            }
            Some(values) => {
                for (ai, &p) in context.iter().enumerate() {
                    let value = f64::from(values[ai]);
                    let at = p as usize * self.num_outcomes + first;
                    for (sum, &x) in sums.iter_mut().zip(&point[at..at + count]) {
                        *sum += value * x;
                    }
                }
            }
        }
    }

    /// The log sum of exponentials and the value's term of each event
    /// from `first_event` on, one per entry of `lse` and `terms`.
    #[inline(always)]
    fn terms(&self, first_event: usize, point: &[f64], sums: &mut [f64], lse: &mut [f64], terms: &mut [f64]) {
        for (i, (lse, term)) in lse.iter_mut().zip(terms).enumerate() {
            let ei = first_event + i;
            self.sums(ei, point, 0, sums);
            *lse = log_sum_of_exps(sums);
            let outcome = self.index.outcome(ei) as usize;
            *term = (sums[outcome] - *lse) * f64::from(self.index.seen(ei));
        }
    }

    /// The negative log likelihood plus the L2 term. The scratch keeps
    /// the point by feature and each event's log sum of exponentials for
    /// the `gradient_at` call that follows at the same point. The error
    /// is a worker thread the OS could not start.
    pub(super) fn value_at(&self, x: &[f64], scratch: &mut [f64]) -> Result<f64> {
        let Scratch { point, lse, terms, .. } = self.split(scratch);
        let (outcomes, features) = (self.num_outcomes, self.num_features);
        if self.dimension > 0 {
            let rows = features.div_ceil(self.threads);
            let parts = point.chunks_mut(rows * outcomes).enumerate();
            run(parts.map(|(t, part)| move || transpose(x, features, t * rows, part, outcomes)).collect())?;
        }
        let point = &*point;
        let size = lse.len().div_ceil(self.threads);
        let parts = lse.chunks_mut(size).zip(terms.chunks_mut(size)).enumerate();
        run(parts
            .map(|(t, (lse, terms))| {
                move || {
                    let first = t * size;
                    with_sums!(outcomes, sums => self.terms(first, point, sums, lse, terms))
                }
            })
            .collect())?;
        let mut value = 0.0;
        for &term in terms.iter() {
            value -= term;
        }
        if self.l2_cost > 0.0 {
            value += self.l2_cost * inner_product(x, x);
        }
        Ok(value)
    }

    /// The gradient at `x` into `gradient`. It must follow a `value_at`
    /// call at the same `x` with the same scratch, as the minimizer
    /// always calls them: it reads the point by feature and the log sums
    /// that call left there.
    pub(super) fn gradient_at(&self, x: &[f64], scratch: &mut [f64], gradient: &mut [f64]) -> Result<()> {
        if self.dimension == 0 {
            return Ok(());
        }
        let Scratch { point, collected, lse, .. } = self.split(scratch);
        let (point, lse) = (&*point, &*lse);
        let threads = self.threads.min(self.num_outcomes);
        let rows = self.num_outcomes.div_ceil(threads);
        let row_len = self.num_features;
        let parts = gradient.chunks_mut(rows * row_len).zip(collected.chunks_mut(rows * row_len)).enumerate();
        run(parts
            .map(|(t, (part, collected))| move || self.gradient_of_outcomes(x, point, lse, t * rows, collected, part))
            .collect())
    }

    /// Every event's terms, in event order, for the outcomes from `first`
    /// on (one per entry of `sums`) added into `collected`, which holds
    /// those outcomes by feature.
    #[inline(always)]
    fn collect(&self, point: &[f64], lse: &[f64], first: usize, sums: &mut [f64], collected: &mut [f64]) {
        let count = sums.len();
        for (ei, &lse) in lse.iter().enumerate() {
            self.sums(ei, point, first, sums);
            let seen = f64::from(self.index.seen(ei));
            let values = self.index.values(ei);
            // What every feature of the event adds for an outcome: the
            // probability less the empirical one, times the count when no
            // value comes between the two.
            for sum in sums.iter_mut() {
                *sum = (*sum - lse).exp();
            }
            if let Some(own) = (self.index.outcome(ei) as usize).checked_sub(first)
                && own < count
            {
                sums[own] -= 1.0;
            }
            if values.is_none() {
                for sum in sums.iter_mut() {
                    *sum *= seen;
                }
            }
            for (ai, &p) in self.index.context(ei).iter().enumerate() {
                let at = p as usize * count;
                let into = &mut collected[at..at + count];
                match values {
                    None => {
                        for (g, &term) in into.iter_mut().zip(sums.iter()) {
                            *g += term;
                        }
                    }
                    Some(values) => {
                        let value = f64::from(values[ai]);
                        for (g, &difference) in into.iter_mut().zip(sums.iter()) {
                            *g += value * difference * seen;
                        }
                    }
                }
            }
        }
    }

    /// The gradient rows of the outcomes from `first` on, `rows` being
    /// those rows of the gradient and `collected` scratch as long: every
    /// event in order, an element's term being
    /// `value * (probability - empirical) * seen`, then the L2 term.
    fn gradient_of_outcomes(
        &self,
        x: &[f64],
        point: &[f64],
        lse: &[f64],
        first: usize,
        collected: &mut [f64],
        rows: &mut [f64],
    ) {
        let row_len = self.num_features;
        let count = rows.len() / row_len;
        collected.fill(0.0);
        with_sums!(count, sums => self.collect(point, lse, first, sums, collected));
        transpose(collected, count, 0, rows, row_len);
        if self.l2_cost > 0.0 {
            let start = first * row_len;
            let end = start + rows.len();
            for (g, &xi) in rows.iter_mut().zip(&x[start..end]) {
                *g += 2.0 * self.l2_cost * xi;
            }
        }
    }
}
