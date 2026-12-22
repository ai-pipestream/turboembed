//! An iteration's pass over the events on several threads.
//!
//! The events are taken in blocks. For each block, the probabilities of
//! every event are computed in parallel over ranges of events; then the
//! expectations are added in parallel over disjoint ranges of predicates,
//! each thread taking its predicates one by one and, from a list made
//! once of where each predicate occurs ([`Occurrences`]), adding the
//! block's events that have it, in event order, into that predicate's
//! parameters. Every expectation therefore receives its terms in event
//! order, and the log likelihood terms are added in event order
//! afterwards, exactly as the single threaded loop adds them: the result
//! does not depend on the thread count.

use super::{Chunk, Trainer, add_expectations, update};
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

/// Where each predicate occurs: for predicate `p`, the entries
/// `starts[p]..starts[p + 1]` of `events` and `positions` are the events
/// whose context has it and its position there, in event order and, in
/// one event, context order: the order the single threaded loop meets
/// them in.
pub(super) struct Occurrences {
    starts: Vec<u32>,
    events: Vec<u32>,
    positions: Vec<u32>,
}

impl Occurrences {
    pub(super) fn new(index: &crate::index::DataIndex) -> Occurrences {
        let n = index.num_unique_events();
        let mut starts = vec![0u32; index.pred_labels().len() + 1];
        for ei in 0..n {
            for &p in index.context(ei) {
                starts[p as usize + 1] += 1;
            }
        }
        for p in 1..starts.len() {
            starts[p] += starts[p - 1];
        }
        let total = starts[starts.len() - 1] as usize;
        let mut next = starts.clone();
        let mut events = vec![0u32; total];
        let mut positions = vec![0u32; total];
        for ei in 0..n {
            for (j, &p) in index.context(ei).iter().enumerate() {
                let at = next[p as usize] as usize;
                events[at] = ei as u32;
                positions[at] = j as u32;
                next[p as usize] += 1;
            }
        }
        Occurrences { starts, events, positions }
    }
}

/// A thread's share of the predicates: the predicates `first..end`, whose
/// parameters start at `offset`.
#[derive(Clone, Copy)]
struct Share {
    first: usize,
    end: usize,
    offset: usize,
}

impl Trainer<'_> {
    /// The pass over every event into `expects` (zero on entry), on
    /// `self.threads` threads.
    pub(super) fn expectations_on_threads(&self, expects: &mut [f64]) -> Result<Chunk> {
        let n = self.index.num_unique_events();
        let outcomes = self.num_outcomes;
        let block = (BLOCK_VALUES / outcomes.max(1)).max(self.threads).min(n.max(1));
        let occurrences = self.occurrences.get_or_init(|| Occurrences::new(self.index));
        let shares = self.shares(occurrences);
        // How far into each predicate's occurrences the blocks have come.
        let mut done: Vec<u32> = occurrences.starts[..occurrences.starts.len() - 1].to_vec();
        let mut dists = vec![0.0; block * outcomes];
        let mut evals = vec![Eval::default(); block];
        let mut out = Chunk { log_likelihood: 0.0, events: 0, correct: 0 };
        let mut first = 0;
        while first < n {
            let len = block.min(n - first);
            self.eval_block(first, &mut dists[..len * outcomes], &mut evals[..len])?;
            self.scatter_block(first, &dists[..len * outcomes], expects, &mut done, occurrences, &shares)?;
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
    /// their probabilities, added into `expects`, each share of the
    /// predicates on its own thread. `done` is how far into each
    /// predicate's occurrences the blocks before came.
    fn scatter_block(
        &self,
        first: usize,
        dists: &[f64],
        expects: &mut [f64],
        done: &mut [u32],
        occurrences: &Occurrences,
        shares: &[Share],
    ) -> Result<()> {
        let outcomes = self.num_outcomes;
        let end_event = (first + dists.len() / outcomes) as u32;
        let mut parts = Vec::with_capacity(shares.len());
        let (mut expects, mut done) = (expects, done);
        for (i, &share) in shares.iter().enumerate() {
            let next = shares.get(i + 1).map_or(self.params.len(), |s| s.offset);
            let (part, rest) = std::mem::take(&mut expects).split_at_mut(next - share.offset);
            let (cursors, rest_done) = std::mem::take(&mut done).split_at_mut(share.end - share.first);
            (expects, done) = (rest, rest_done);
            parts.push((share, part, cursors));
        }
        run_all(parts.into_iter().map(|(share, part, cursors)| {
            move || {
                for (p, cursor) in (share.first..share.end).zip(cursors) {
                    let range = self.pattern_range(p as u32);
                    let pattern = &self.outcomes[range.clone()];
                    let into = &mut part[range.start - share.offset..range.end - share.offset];
                    let last = occurrences.starts[p + 1];
                    while *cursor < last && occurrences.events[*cursor as usize] < end_event {
                        let ei = occurrences.events[*cursor as usize] as usize;
                        let row = (ei - first) * outcomes;
                        let position = occurrences.positions[*cursor as usize] as usize;
                        let value = self.index.values(ei).map(|v| f64::from(v[position]));
                        let seen = f64::from(self.index.seen(ei));
                        add_expectations(into, pattern, &dists[row..row + outcomes], value, seen);
                        *cursor += 1;
                    }
                }
            }
        }))
    }

    /// The parameter update of the end of an iteration, the parameters in
    /// `self.threads` runs: each parameter's update reads only its own
    /// expectation.
    pub(super) fn update_on_threads(&mut self) -> Result<()> {
        let (smoothing, constant) = (self.smoothing, self.correction_constant);
        let size = self.params.len().div_ceil(self.threads).max(1);
        let parts = self.params.chunks_mut(size).zip(self.expects.chunks_mut(size)).zip(self.observed.chunks(size));
        run_all(
            parts.map(|((params, expects), observed)| move || update(smoothing, constant, params, expects, observed)),
        )
    }

    /// The predicates cut into up to `self.threads` contiguous shares of
    /// about equal work: a predicate's occurrences times the length of
    /// its pattern.
    fn shares(&self, occurrences: &Occurrences) -> Vec<Share> {
        let predicates = self.pattern_starts.len() - 1;
        let work = |p: usize| {
            let pattern = (self.pattern_starts[p + 1] - self.pattern_starts[p]) as u64;
            u64::from(occurrences.starts[p + 1] - occurrences.starts[p]) * pattern
        };
        let total: u64 = (0..predicates).map(work).sum();
        let want = self.threads.min(predicates.max(1)) as u64;
        let mut shares = Vec::with_capacity(want as usize);
        let mut share = Share { first: 0, end: 0, offset: 0 };
        let mut before = 0u64;
        for (p, &start) in self.pattern_starts[..predicates].iter().enumerate() {
            // Cut before this predicate once the shares so far have their
            // part of the work.
            let made = shares.len() as u64 + 1;
            if p > share.first && made < want && before >= made * total / want {
                share.end = p;
                shares.push(share);
                share = Share { first: p, end: 0, offset: start as usize };
            }
            before += work(p);
        }
        share.end = predicates;
        shares.push(share);
        shares
    }
}
