//! The second pass over the candidates: what it adds and what it settles.

use turbo_analysis_layers::{PiiEvidence, PiiKind, RejectReason};

use super::{Hit, Hits, Rank};
use crate::scan::{Extractor, PERSON_NUMBERS};

impl Hits {
    /// The list for both passes. [`Hits::default`] is the one for the first.
    pub(crate) fn for_both_passes() -> Hits {
        Hits { second_pass: true, ..Hits::default() }
    }

    /// Counts every candidate from now on as one of the second pass, which
    /// yields to a longer one of either pass.
    pub(crate) const fn begin_second_pass(&mut self) {
        self.rank = Rank::Added;
    }

    /// Adds a candidate of the second pass with one fact, or none without that
    /// pass. A scanner goes on as if it had found nothing.
    pub(crate) fn add_more(
        &mut self,
        start: usize,
        end: usize,
        kind: PiiKind,
        fact: PiiEvidence,
        write: impl FnOnce(&mut String),
    ) {
        if self.second_pass {
            let rank = if PERSON_NUMBERS.contains(kind) { Rank::Person } else { Rank::Added };
            let before = std::mem::replace(&mut self.rank, rank);
            self.add(start, end, kind, fact, write);
            self.rank = before;
        }
    }

    /// Rejects an added candidate where the first pass has its own reading of
    /// the same kind.
    pub(crate) fn settle_added(&mut self) {
        // The kinds that the second pass finds with more labels or rules.
        const SHARED: [PiiKind; 3] = [PiiKind::StreetAddress, PiiKind::PassportNumber, PiiKind::Card];
        let waits = |h: &Hit| h.rank == Rank::Added && h.rejected.is_none() && SHARED.contains(&h.kind);
        if !self.hits.iter().any(waits) {
            return;
        }
        let first = SHARED.map(|kind| {
            let of_kind = |h: &&Hit| h.rank == Rank::First && h.rejected.is_none() && h.kind == kind;
            (kind, Taken::new(self.hits.iter().filter(of_kind).map(|h| (h.start, h.end))))
        });
        for h in self.hits.iter_mut().filter(|h| waits(h)) {
            if first.iter().any(|(kind, taken)| *kind == h.kind && taken.touches(h.start, h.end)) {
                h.rejected = Some(RejectReason::RulePrecedence);
            }
        }
    }

    /// Whether candidate `i`, not rejected, is a phone whose digits are those of
    /// a person's number that becomes a mention: `admitted` answers that for
    /// one. A phone with a `+` stays, and so does one that a caller's extractor
    /// found (a deny list cannot report a built-in kind), or that has more
    /// digits than the number. `run_start` is the first candidate with its
    /// span, and the candidates are in order.
    pub(super) fn gives_way(&self, i: usize, run_start: usize, mut admitted: impl FnMut(&Hit) -> bool) -> bool {
        let phone = &self.hits[i];
        let digits = |h: &Hit| self.normalized(h).bytes().filter(u8::is_ascii_digit).count();
        let scanned = || self.detectors.get(phone.detector).is_some_and(|(id, _)| id == Extractor::Cursor.id());
        phone.kind == PiiKind::Phone
            && !self.normalized(phone).starts_with('+')
            && scanned()
            && self.hits[run_start..].iter().take_while(|h| h.start < phone.end).any(|h| {
                h.rank == Rank::Person
                    && h.rejected.is_none()
                    && h.end <= phone.end
                    && digits(h) == digits(phone)
                    && admitted(h)
            })
    }

    /// How many candidates there are.
    pub(crate) fn len(&self) -> usize {
        self.hits.len()
    }

    /// The text that the candidates no rule rejected stand on.
    pub(crate) fn taken(&self) -> Taken {
        Taken::new(self.hits.iter().filter(|h| h.rejected.is_none()).map(|h| (h.start, h.end)))
    }
}

/// Stretches of text in order, those that overlap as one.
pub(crate) struct Taken(Vec<(u32, u32)>);

impl Taken {
    fn new(spans: impl Iterator<Item = (u32, u32)>) -> Taken {
        let mut spans: Vec<_> = spans.collect();
        spans.sort_unstable();
        spans.dedup_by(|next, last| {
            let one = next.0 < last.1;
            last.1 = if one { last.1.max(next.1) } else { last.1 };
            one
        });
        Taken(spans)
    }

    /// The first stretch that ends after `at`, or an empty one past any text.
    fn from(&self, at: u32) -> (u32, u32) {
        self.0.get(self.0.partition_point(|s| s.1 <= at)).copied().unwrap_or((u32::MAX, u32::MAX))
    }

    /// The first stretch that ends after the byte `at`.
    pub(crate) fn after(&self, at: usize) -> (usize, usize) {
        let (start, end) = self.from(at as u32);
        (start as usize, end as usize)
    }

    fn touches(&self, start: u32, end: u32) -> bool {
        self.from(start).0 < end
    }
}
