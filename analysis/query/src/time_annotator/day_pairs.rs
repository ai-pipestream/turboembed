//! Preserve the winning chart's refusal independently of windowed Times.
//! A window that omits an endpoint cannot decide whether a pair exists.
use super::*;
use std::cell::RefCell;
use turbo_analysis::{Layer, Spans, TextSpans, ViewId};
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

pub(crate) struct PairAware(pub QueryTimeAnnotator);

impl QueryTimeAnnotator {
    pub(super) fn with_day_pairs(&self, input: Refs<'_, Self>) -> Result<(Times, RefusedDays), Error> {
        let (view, tokens, _, date) = input;
        let evidence = Collector::default();
        let mut times = self.windowed(input, &evidence)?;
        let clipped = evidence.clipped.into_inner();
        let pairs = if let Some(pairs) = evidence.whole.into_inner() {
            pairs
        } else if !clipped.is_empty() || month_context(&self.inner, view, tokens) {
            let reference = date.and_then(|d| d.date).map(DateTime::midnight).or(self.reference);
            let (full, pairs) = self.inner.find_with_day_pairs(view.text(), view.id(), reference);
            // A window can end on the number of a clock. Replace only its
            // clipped pair with the readings selected in full context.
            if !clipped.is_empty() {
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
            }
            pairs
        } else {
            Vec::new()
        };
        Ok((times, RefusedDays::new(view.id(), pairs)))
    }
}

impl Annotator for PairAware {
    const ID: &'static str = QueryTimeAnnotator::ID;
    const VERSION: &'static str = QueryTimeAnnotator::VERSION;
    type Reads = <QueryTimeAnnotator as Annotator>::Reads;
    type Writes = (Times, RefusedDays);

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.0.with_day_pairs(input)
    }

    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}

/// Gate extra context parses using the owning grammar's month vocabulary.
/// This only opens a chart; it supplies no day, connector or refusal span.
fn month_context(grammar: &TimeAnnotator, view: &View, tokens: &Tokens) -> bool {
    tokens.spans.len() >= 2
        && tokens.spans.iter().any(|(_, span)| {
            view.text()[span.range()]
                .split(|c: char| !c.is_alphabetic())
                .any(|w| !w.is_empty() && with_lowercase(w, |w| grammar.is_month_word(w)))
        })
}

pub(crate) struct DutchQueryTime {
    pub grammar: TimeAnnotator,
    pub reference: Option<DateTime>,
}

impl Annotator for DutchQueryTime {
    const ID: &'static str = "turbo-query:dutch-times";
    const VERSION: &'static str = QueryTimeAnnotator::VERSION;
    type Reads = (View, Tokens, Option<DocumentDate>);
    type Writes = (Times, RefusedDays);

    fn annotate(&self, (view, _, date): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let reference = date.and_then(|d| d.date).map(DateTime::midnight).or(self.reference);
        let (times, pairs) = self.grammar.find_with_day_pairs(view.text(), view.id(), reference);
        Ok((times, RefusedDays::new(view.id(), pairs)))
    }
    fn config_hash(&self) -> u64 {
        self.grammar.config_hash()
    }
}

/// Other profiles consult the Dutch chart only for calendar refusals.
pub(crate) struct DutchDayPairs(pub DutchQueryTime);

impl Annotator for DutchDayPairs {
    const ID: &'static str = "turbo-query:dutch-day-pairs";
    const VERSION: &'static str = DutchQueryTime::VERSION;
    type Reads = <DutchQueryTime as Annotator>::Reads;
    type Writes = (RefusedDays,);
    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let (view, tokens, _) = input;
        if month_context(&self.0.grammar, view, tokens) {
            Ok((self.0.annotate(input)?.1,))
        } else {
            Ok((RefusedDays::new(view.id(), Vec::new()),))
        }
    }
    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}
