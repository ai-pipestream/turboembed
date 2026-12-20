//! Preserve the winning chart's refusal independently of windowed Times.
//! A window that omits an endpoint cannot decide whether a pair exists.
use super::*;
use std::cell::RefCell;
use turbo_analysis::annotate::Writes;
use turbo_analysis::{Anchor, Document, KeyId, Layer, LayerSplicer, Provenance, Spans, TextSpans, ViewId};
use turbo_grammar::times::InvertedDayPair;

pub(crate) struct RefusedDays {
    pub spans: Spans<Self>,
    pub pairs: Vec<InvertedDayPair>,
}

impl Layer for RefusedDays {
    const ID: &'static str = "turbo-query:inverted-day-pairs";
    fn len(&self) -> usize {
        self.spans.len()
    }
    fn text_spans(&self) -> Option<TextSpans<'_>> {
        Some(self.spans.text_spans())
    }
}

impl RefusedDays {
    fn new(view: ViewId, pairs: Vec<InvertedDayPair>) -> Self {
        let mut spans = Spans::new(view);
        for pair in &pairs {
            spans.push(pair.span);
        }
        Self { spans, pairs }
    }
}

#[derive(Default)]
pub(super) struct Collector {
    whole: RefCell<Option<Vec<InvertedDayPair>>>,
    clipped: RefCell<Vec<Span>>,
}

impl Collector {
    pub(super) fn record(&self, pairs: Vec<InvertedDayPair>, offset: u32, whole: bool) {
        if whole {
            self.whole.replace(Some(pairs));
        } else {
            self.clipped
                .borrow_mut()
                .extend(pairs.into_iter().map(|p| Span::new(offset + p.span.start, offset + p.span.end)));
        }
    }
}

/// Publish the supplementary layer only for queries with evidence.
/// The ordinary path has the same single Times output as the public wrapper.
pub(crate) struct QueryTimes(pub(super) Times, Vec<InvertedDayPair>);

type Both = (Times, RefusedDays);

impl Writes for QueryTimes {
    const N: usize = Both::N;
    const DEFAULT_IDS: &'static [KeyId] = Both::DEFAULT_IDS;
    fn ids(names: &[&'static str]) -> Vec<KeyId> {
        Both::ids(names)
    }
    fn anchors() -> Vec<Anchor> {
        Both::anchors()
    }
    fn splicers() -> Vec<Option<Box<dyn LayerSplicer>>> {
        Both::splicers()
    }
    fn store(self, doc: &mut Document, names: &[&'static str], p: &Provenance) -> Result<(), Error> {
        if self.1.is_empty() {
            (self.0,).store(doc, names, p)
        } else {
            let layer = RefusedDays::new(self.0.spans.view(), self.1);
            (self.0, layer).store(doc, names, p)
        }
    }
}

pub(crate) struct PairAware(pub QueryTimeAnnotator);

impl QueryTimeAnnotator {
    pub(super) fn with_day_pairs(&self, input: Refs<'_, Self>) -> Result<QueryTimes, Error> {
        let (view, tokens, _, date) = input;
        let evidence = Collector::default();
        let mut times = self.windowed(input, &evidence)?;
        let clipped = evidence.clipped.into_inner();
        let pairs = if let Some(pairs) = evidence.whole.into_inner() {
            pairs
        } else if !clipped.is_empty() {
            let reference = date.and_then(|d| d.date).map(DateTime::midnight).or(self.reference);
            let (full, pairs) = self.inner.find_with_day_pairs(view.text(), view.id(), reference);
            // A window can end on the number of a clock. Replace only its
            // clipped pair with the readings selected in full context.
            let mut rows: Vec<_> = full
                .spans
                .iter()
                .filter(|(_, s)| clipped.iter().any(|p| p.overlaps(*s)))
                .map(|(i, _)| full.get(i))
                .collect();
            let restored = rows.len();
            for (i, span) in times.spans.iter() {
                if !rows[..restored].iter().any(|r| r.span.overlaps(span)) {
                    rows.push(times.get(i));
                }
            }
            rows.sort_by_key(|r| r.span.start);
            let mut merged = Times::new(view.id());
            for row in rows {
                merged.push(row);
            }
            times = merged;
            pairs
        } else if self.triggers.may_match(view.text(), tokens) {
            self.inner.find_day_pairs(view.text())
        } else {
            Vec::new()
        };
        Ok(QueryTimes(times, pairs))
    }
}

impl Annotator for PairAware {
    const ID: &'static str = QueryTimeAnnotator::ID;
    const VERSION: &'static str = QueryTimeAnnotator::VERSION;
    type Reads = <QueryTimeAnnotator as Annotator>::Reads;
    type Writes = QueryTimes;

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.0.with_day_pairs(input)
    }

    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}

pub(crate) struct DutchQueryTime {
    pub grammar: TimeAnnotator,
    pub reference: Option<DateTime>,
}

impl Annotator for DutchQueryTime {
    const ID: &'static str = "turbo-query:dutch-times";
    const VERSION: &'static str = QueryTimeAnnotator::VERSION;
    type Reads = (View, Tokens, Option<DocumentDate>);
    type Writes = QueryTimes;

    fn annotate(&self, (view, tokens, date): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let reference = date.and_then(|d| d.date).map(DateTime::midnight).or(self.reference);
        let text = view.text();
        let end = u32::try_from(text.len()).map_err(|_| Error::Annotator {
            annotator: Self::ID,
            detail: format!("a text of {} bytes is past the u32 offset range", text.len()),
        })?;
        // Counted moves can split the query into slices. Only the uncut
        // chart can supply day pairs in the coordinates of the whole view.
        let whole = std::cell::OnceCell::new();
        let times = crate::extract::find_counted_ranges(text, tokens, Span::new(0, end), |s| {
            let (times, pairs) = self.grammar.find_with_day_pairs(s, view.id(), reference);
            if s.len() == text.len() {
                let _ = whole.set(pairs);
            }
            times
        });
        let pairs = whole.into_inner().unwrap_or_else(|| self.grammar.find_day_pairs(text));
        Ok(QueryTimes(times, pairs))
    }
    fn config_hash(&self) -> u64 {
        self.grammar.config_hash() ^ self.reference.map_or(i64::MIN, DateTime::local_seconds) as u64
    }
}

/// Other profiles consult the Dutch chart only for calendar refusals.
pub(crate) struct DutchDayPairs(pub DutchQueryTime);

impl DutchDayPairs {
    fn cues() -> &'static turbo_grammar::times::DayRangeTriggers {
        static CUES: std::sync::OnceLock<turbo_grammar::times::DayRangeTriggers> = std::sync::OnceLock::new();
        CUES.get_or_init(|| TimeAnnotator::dutch_for_queries().day_range_triggers())
    }

    pub(crate) fn skip(doc: &Document) -> bool {
        doc.get::<Tokens>().is_some_and(|tokens| !Self::cues().may_match(doc.source(), tokens))
    }
}

impl Annotator for DutchDayPairs {
    const ID: &'static str = "turbo-query:dutch-day-pairs";
    const VERSION: &'static str = DutchQueryTime::VERSION;
    type Reads = (View, Tokens);
    type Writes = (RefusedDays,);
    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let (view, tokens) = input;
        // The pipeline's skip predicate applies only to single documents.
        let pairs = if Self::cues().may_match(view.text(), tokens) {
            self.0.grammar.find_day_pairs(view.text())
        } else {
            Vec::new()
        };
        Ok((RefusedDays::new(view.id(), pairs),))
    }
    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}
