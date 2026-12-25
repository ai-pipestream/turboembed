//! The second pass over the candidates: what it adds and what it settles.

use turbo_analysis_layers::{PiiEvidence, PiiKind};

use super::{Hit, Hits, strictly_inside};
use crate::scan::{Extractor, PERSON_NUMBERS};

impl Hits {
    /// The list for both passes. [`Hits::default`] is the one for the first.
    pub(crate) fn for_both_passes() -> Hits {
        Hits { second_pass: true, ..Hits::default() }
    }

    /// Counts every candidate from now on as one of the second pass, which
    /// yields to a longer one of either pass.
    pub(crate) const fn begin_second_pass(&mut self) {
        self.adding = true;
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
            let before = std::mem::replace(&mut self.adding, true);
            self.add(start, end, kind, fact, write);
            self.adding = before;
        }
    }

    /// Settles what the second pass found against the first: a phone without
    /// `+` goes where a person's number stands, and an added candidate goes
    /// where the first pass has its own reading of the same kind.
    pub(crate) fn settle_added(&mut self, text: &str) {
        if !self.hits.iter().any(|h| h.added) {
            return;
        }
        let spans = |keep: &dyn Fn(&Hit) -> bool| {
            Taken::new(self.hits.iter().filter(|h| h.rejected.is_none() && keep(h)).map(|h| (h.start, h.end)))
        };
        // What a caller's list or extractor calls a phone stays one.
        let phone = |h: &Hit| {
            let scanned = || self.detectors.get(h.detector).is_some_and(|(id, _)| id == Extractor::Cursor.id());
            !h.added && h.kind == PiiKind::Phone && !text[h.start as usize..].starts_with('+') && scanned()
        };
        let others = spans(&|h| !h.added && !phone(h));
        let person = |h: &Hit| h.added && PERSON_NUMBERS.contains(h.kind) && !others.encloses(h.start, h.end);
        let persons = spans(&person);
        // The kinds that the second pass finds with more labels or rules.
        let shared = [PiiKind::StreetAddress, PiiKind::PassportNumber, PiiKind::Card];
        let first = shared.map(|kind| (kind, spans(&|h| !h.added && h.kind == kind)));
        let goes = |h: &Hit| match h.added {
            true => first.iter().any(|(kind, taken)| *kind == h.kind && taken.touches(h.start, h.end)),
            false => phone(h) && persons.touches(h.start, h.end),
        };
        let mut goes: Vec<bool> = self.hits.iter().map(goes).collect();
        goes.reverse();
        let freed = &mut self.freed;
        self.hits.retain(|h| {
            let goes = goes.pop().expect("one answer for each");
            if goes && !h.added {
                freed.push((h.start, h.end));
            }
            !goes
        });
    }

    /// Where phones stood that gave way to a person's number. The digits beside
    /// that number may be a phone of their own: `736028/5163 01 99 00 12 34`.
    pub(crate) fn freed(&self) -> Taken {
        Taken::new(self.freed.iter().copied())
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

    /// Whether `start..end` is strictly inside one stretch.
    fn encloses(&self, start: u32, end: u32) -> bool {
        strictly_inside(self.from(start), (start, end))
    }
}
