//! Writes the time mentions a grammar finds as a [`Times`] layer, each
//! resolved against a reference date-time.
//!
//! The reference is the document's date at midnight when the pipeline has
//! a [`DocumentDate`], else the one the annotator was built with. There is
//! no clock: with neither, a mention whose value depends on a reference
//! (`tomorrow`, `next week`) is written with no start, no end and an empty
//! timex, its kind and grain still set; one that does not (`2016-11-07`,
//! `at 5`, `3 hours`) resolves as usual.

use std::sync::Mutex;

use turbo_analysis::{Annotator, Error, Refs, Span, View, ViewId};
use turbo_analysis_layers::{
    DAY_SECONDS, Date, DateTime, DocumentDate, Modifier, Relation, TimeGrain, TimeKind, TimeMention, Times,
};

use crate::engine::{Grammar, Output, Parser};
use crate::lang::en::ENGLISH_TIMES;
use crate::time::holding::hold_end;
use crate::time::spec::{DateSpec, Edge, Range, TimeOfDay, TimeValue};
use crate::time::{Resolution, Resolved, Timex, depends_on_reference, resolve};

/// Resolves values that name no reference, and gives open mentions a
/// mid-range anchor with room in both directions for their kind and grain.
fn neutral() -> DateTime {
    DateTime::midnight(Date::from_epoch_day(0).unwrap())
}

/// Runs a time grammar over a text view. Parsers are pooled, so their
/// buffers are reused between documents.
pub struct TimeAnnotator {
    grammar: &'static dyn Grammar,
    reference: Option<DateTime>,
    zones: Option<crate::time::zone::Region>,
    include_end_day: bool,
    keep_empty_windows: bool,
    pool: Mutex<Vec<Parser>>,
}

impl TimeAnnotator {
    pub fn new(grammar: &'static dyn Grammar) -> TimeAnnotator {
        TimeAnnotator {
            grammar,
            reference: None,
            zones: None,
            include_end_day: false,
            keep_empty_windows: false,
            pool: Mutex::new(Vec::new()),
        }
    }

    fn for_queries(grammar: &'static dyn Grammar) -> Self {
        Self { keep_empty_windows: true, ..Self::new(grammar) }
    }

    pub fn english() -> TimeAnnotator {
        TimeAnnotator::new(&ENGLISH_TIMES)
    }

    /// In queries, `around` between a day and a clock stays approx. The
    /// document annotator keeps the Recognizers-Text plain datetime.
    pub fn english_for_queries() -> TimeAnnotator {
        Self::for_queries(&crate::lang::en::time::ENGLISH_QUERY_TIMES)
    }

    pub fn spanish() -> TimeAnnotator {
        TimeAnnotator::new(&crate::lang::es::SPANISH_TIMES)
    }

    /// In queries, Spanish "starting" cues include the start of the named time.
    /// The document annotator retains the Recognizers-Text `after` modifier.
    pub fn spanish_for_queries() -> TimeAnnotator {
        Self::for_queries(&crate::lang::es::time::SPANISH_QUERY_TIMES)
    }

    pub fn dutch() -> TimeAnnotator {
        TimeAnnotator::new(&crate::lang::nl::DUTCH_TIMES)
    }

    /// In queries, `tot` before a whole day, month, year or other period
    /// (`tot 20 juli`, `tot volgende week`) takes in that period, as
    /// English `until` and Spanish `hasta` do in their query grammars. The
    /// document annotator bounds it at the period's start, as
    /// Recognizers-Text does.
    pub fn dutch_for_queries() -> TimeAnnotator {
        Self::for_queries(&crate::lang::nl::time::DUTCH_QUERY_TIMES)
    }

    /// The reference to resolve against when the pipeline has no document
    /// date.
    pub fn with_reference(mut self, reference: DateTime) -> TimeAnnotator {
        self.reference = Some(reference);
        self
    }

    /// Enable time zone suffixes in prose. CST, IST and PT require a matching region;
    /// other abbreviations have documented fixed offsets. City names need
    /// a reference date, except when the expression supplies one itself.
    pub fn with_time_zones(mut self, region: crate::time::zone::Region) -> Self {
        self.zones = Some(region);
        self
    }

    /// Include the final named day, numbered week, calendar month, quarter,
    /// half or year of a date range through the midnight after that period.
    ///
    /// A period named from the reference (`to next week`, `to next month`)
    /// ends the same way, at the start of the period after it.
    ///
    /// The numeric end and duration reflect the half-open interval. The TIMEX
    /// still represents the named endpoints. Explicit edges (`to the start
    /// of july`) and lengths keep their resolved bounds.
    pub fn with_inclusive_end_day(mut self) -> Self {
        self.include_end_day = true;
        self
    }

    /// Finds the time mentions in `text`, with spans in view `view`,
    /// resolved against `reference` when there is one.
    ///
    /// English, Spanish and Dutch recognize ISO week dates such as
    /// `2026-W29` (July 13 up to July 20) and `2026-W29-2` (July 14).
    /// The year must be 1000 through 2999, the two-digit week must exist
    /// in that ISO week-year, and the optional weekday is 1 (Monday)
    /// through 7 (Sunday). These dates resolve without a reference.
    /// In English and Spanish, `>=` and `<` use the starting Monday of a
    /// whole week, while `>` and `<=` use the following Monday. Dutch
    /// document annotation leaves the week unsigned. The Dutch query
    /// analyzer applies the sign when building the filter.
    ///
    /// English, Spanish and Dutch recognize extended calendar timestamps with
    /// an uppercase `T` and a 24-hour clock at minute or second precision.
    /// Examples include `2024-01-01T12:30` and `2024-01-01T12:30:45+02:00`.
    /// Inline `Z` and numeric offsets (`+HH`, `+HHMM`, or `+HH:MM`, with
    /// either sign) are enabled by default and normalized in the TIMEX.
    /// A date-free 24-hour clock with such a suffix (`15:00-05:00`,
    /// `15:00:00+02:00`, `15:00Z`) is likewise one time at the written
    /// clock. Use a leading `T` for an unambiguous negative offset, for
    /// example `T07:30-05:00` or `T07:30-0500`. Without the `T`, a negative
    /// `HH:MM` suffix is an offset only when a valid range reading would
    /// move the written end forward by 12 hours. Forward and overnight
    /// ranges such as `07:30-09:30` and `23:00-01:00` keep their written ends.
    /// A leading `>`, `>=`, `<`, or `<=` is included in the span and
    /// produces a one-sided range at the written local clock, unless it
    /// ends another operator (`->`). For example, `<=2024-01-01T12:30`
    /// sets an inclusive upper bound at 12:30.
    /// Bounds use seconds since the local epoch. A `.` or `,` fraction
    /// of a second stays in the TIMEX with a dot and bounds at its whole
    /// second; a fraction of a minute reads as its whole seconds.
    /// Malformed literals are omitted.
    ///
    /// A symbolic comparison allows only spaces and tabs between the sign and
    /// its operand, also inside a spaced `> =` or `< =`. Continuation-line
    /// quote markers and enclosing angle brackets leave the timestamp unsigned.
    ///
    /// # Panics
    ///
    /// When `text` is longer than `u32::MAX` bytes.
    pub fn find(&self, text: &str, view: ViewId, reference: Option<DateTime>) -> Times {
        let mut parser = self.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| Parser::new(self.grammar));
        let mut mentions = Vec::new();
        let literals = if self.grammar.iso_datetimes() && crate::time::iso::may_contain(text) {
            crate::time::iso::parse(&mut parser, text, self.zones)
        } else {
            parser.parse(text);
            Vec::new()
        };
        if self.zones.is_some() || !literals.is_empty() {
            let offsets = match self.zones {
                Some(_) => crate::time::zone::signed_offsets(text, parser.lexed()),
                None => Vec::new(),
            };
            parser.select_time_suffix(
                text,
                &mut mentions,
                literals.iter().map(|x| x.span),
                |values, value, start, end| {
                    let Some(region) = self.zones else { return Some(end) };
                    let next = offsets.partition_point(|offset| offset.end <= start);
                    if offsets.get(next).is_some_and(|offset| offset.start < end) {
                        return None;
                    }
                    Some(
                        values
                            .get(value)
                            .and_then(|v| crate::time::zone::for_clock(text, start, end, v, region))
                            .map_or(end, |z| z.end as u32),
                    )
                },
            );
        } else {
            parser.select(text, Output::Time, &mut mentions);
        }
        let mut times = Times::new(view);
        let mut timex = String::new();
        let now = reference.unwrap_or_else(neutral);
        let mut literals = literals.iter().peekable();
        for m in &mentions {
            while let Some(literal) = literals.next_if(|l| l.span.start < m.start) {
                literal.push(&mut times, &mut timex);
            }
            let Some(value) = parser.times().get(&m.value) else { continue };
            let relative = depends_on_reference(&value);
            let held = if self.include_end_day && reference.is_some() { hold_end(&value, now) } else { None };
            let value = held.unwrap_or(value);
            let partial = crate::time::partial::reads_part(&parser, text, m.node, &value);
            let Some(r) = (!partial).then(|| resolve(&value, now)).flatten() else {
                // An empty strict window owns the whole query phrase. Otherwise
                // a numeric layer could turn "less than 1 day from today" into
                // the open-ended bound "from today".
                if self.keep_empty_windows && matches!(value, TimeValue::Range { range: Range::Toward { .. }, .. }) {
                    times.push(TimeMention {
                        span: Span::new(m.start, m.end),
                        kind: TimeKind::DateRange,
                        grain: TimeGrain::Day,
                        modifier: Modifier::relation(Relation::Less),
                        start: None,
                        end: None,
                        duration_ms: None,
                        ambiguous: false,
                        relative,
                        timex: "",
                    });
                }
                continue;
            };
            // Match selection: only an explicit clock can consume a zone.
            let zone = self.zones.and_then(|region| crate::time::zone::for_clock(text, m.start, m.end, value, region));
            let offsets = zone.and_then(|z| crate::time::zone::Offsets::for_resolution(&r, z.zone, reference));
            // An explicit city zone without a resolvable date or during
            // a DST gap/fold stays unresolved, never a guessed offset.
            let unresolved = (relative && reference.is_none()) || (zone.is_some() && offsets.is_none());
            let end = zone.map_or(m.end, |z| z.end as u32);
            let span = Span::new(m.start, end);
            let range_end = match value {
                TimeValue::Range { range: Range::Between { end, end_edge, .. }, modifier: Modifier::NONE }
                    if self.include_end_day && r.kind == TimeKind::DateRange && end.time == TimeOfDay::None =>
                {
                    Some((end.date, end_edge))
                }
                // `year to date` ends on the reference day, which its
                // numeric end takes in like any day endpoint.
                TimeValue::Point { point, .. }
                    if self.include_end_day
                        && r.kind == TimeKind::DateRange
                        && point.time == TimeOfDay::None
                        && matches!(point.date, DateSpec::YearToDate) =>
                {
                    Some((DateSpec::CurrentDate, Edge::Start))
                }
                _ => None,
            };
            let reading = Reading { relative, unresolved };
            push(&mut times, span, &r, reading, offsets, range_end, &mut timex);
        }
        for literal in literals {
            literal.push(&mut times, &mut timex);
        }
        let times = match self.zones {
            Some(region) => crate::time::zone::add_standalone(text, parser.lexed(), times, region, reference),
            None => times,
        };
        if let Ok(mut pool) = self.pool.lock() {
            pool.push(parser);
        }
        times
    }

    fn annotate_view(&self, view: &View, document: Option<&DocumentDate>) -> Result<Times, Error> {
        let text = view.text();
        if u32::try_from(text.len()).is_err() {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: format!("a text of {} bytes is past the u32 offset range", text.len()),
            });
        }
        let reference = document.and_then(|d| d.date).map(DateTime::midnight).or(self.reference);
        Ok(self.find(text, view.id(), reference))
    }
}

/// Interpretation of a selected mention before its bounds are written.
struct Reading {
    relative: bool,
    unresolved: bool,
}

/// A bare named endpoint (a day, week, month, quarter, half or year), or
/// a period named from the reference (`next week`, `this weekend`, `next
/// fortnight`), includes its whole period: the end moves from the period's
/// start to the start of the period after it. Use the resolved year for
/// month lengths and leap days, including across New Year.
fn exclusive_end(date: DateSpec, end: i64) -> Option<i64> {
    let day = || Date::from_epoch_day(end.div_euclid(DAY_SECONDS));
    let next = match date {
        d if d.is_day() => return Some(end + DAY_SECONDS),
        DateSpec::Cal { month: 0, .. } => day()?.plus_years(1)?,
        DateSpec::Cal { .. } => day()?.plus_months(1)?,
        DateSpec::Week { .. } | DateSpec::MonthWeek { .. } => day()?.plus_weeks(1)?,
        DateSpec::Decade { .. } => day()?.plus_years(10)?,
        DateSpec::Quarter { .. } => day()?.plus_months(3)?,
        DateSpec::Half { .. } => day()?.plus_months(6)?,
        DateSpec::Fortnight { .. } => day()?.plus_weeks(2)?,
        DateSpec::Rel { grain, .. } | DateSpec::PeriodOfDay { grain, .. } => match grain {
            TimeGrain::Week => day()?.plus_weeks(1)?,
            TimeGrain::Weekend => day()?.plus_days(2)?,
            TimeGrain::Month => day()?.plus_months(1)?,
            TimeGrain::Quarter => day()?.plus_months(3)?,
            TimeGrain::Half => day()?.plus_months(6)?,
            TimeGrain::Year => day()?.plus_years(1)?,
            TimeGrain::Decade => day()?.plus_years(10)?,
            TimeGrain::Century => day()?.plus_years(100)?,
            _ => return Some(end),
        },
        _ => return Some(end),
    };
    Some(DateTime::midnight(next).local_seconds())
}

/// Writes a mention's preferred reading; when unresolved, only what it is.
fn push(
    times: &mut Times,
    span: Span,
    r: &Resolved,
    reading: Reading,
    offsets: Option<crate::time::zone::Offsets>,
    range_end: Option<(DateSpec, Edge)>,
    timex: &mut String,
) -> Option<()> {
    use std::fmt::Write as _;
    let alt = r.alternatives.get(r.preferred)?;
    timex.clear();
    let (mut start, mut end, mut duration_ms) = (None, None, None);
    if !reading.unresolved {
        if let Some(offsets) = offsets {
            let _ = crate::time::zone::write_timex(timex, alt.timex, offsets);
        } else {
            let _ = write!(timex, "{}", alt.timex);
        }
        match alt.value {
            Resolution::Point(i) => start = Some(i.seconds()),
            Resolution::Range { start: s, end: e } => {
                start = s.map(|i| i.seconds());
                end = e.map(|i| i.seconds());
            }
            Resolution::Duration { millis } => duration_ms = Some(millis),
            Resolution::NotResolved => {}
        }
        if let Timex::Range(_, _, d) = alt.timex {
            duration_ms = Some(d.millis());
        }
        // With no date, a start at hour 24 (`T24`) is midnight, second 0 of
        // the day. An end at hour 24 stays 86400, the end of the day.
        if r.kind.is_time_of_day() && start == Some(DAY_SECONDS) {
            start = Some(0);
        }
        if let (Some((date, edge)), Some(s), Some(e)) = (range_end, start, end) {
            let exclusive = if edge == Edge::Start && !alt.whole_end { exclusive_end(date, e)? } else { e };
            end = Some(exclusive);
            duration_ms = (exclusive - s).checked_mul(1_000);
        }
    }
    times.push(TimeMention {
        span,
        kind: r.kind,
        grain: r.grain,
        modifier: r.modifier,
        start,
        end,
        duration_ms,
        ambiguous: r.alternatives.len() > 1,
        relative: reading.relative,
        timex,
    });
    Some(())
}

impl Annotator for TimeAnnotator {
    /// The source fingerprint of this crate and the crates it depends on
    /// by path, set by `build.rs` (`source_digest.rs`).
    const VERSION: &'static str = env!("TURBO_TIME_GRAMMAR_DIGEST");
    const ID: &'static str = "turbo-grammar:times";
    type Reads = (View, Option<DocumentDate>);
    type Writes = (Times,);

    fn annotate(&self, (view, document): Refs<'_, Self>) -> Result<(Times,), Error> {
        Ok((self.annotate_view(view, document)?,))
    }

    /// FNV-1a over the grammar, reference and optional zone policy.
    fn config_hash(&self) -> u64 {
        let fixed = self.reference.map_or(i64::MIN, DateTime::local_seconds);
        let mut hash = turbo_analysis::Fnv1a::new();
        hash.bytes(self.grammar.name().as_bytes()).i64(fixed).u8(self.zones.map_or(0, |r| r as u8 + 1));
        if self.zones.is_some() {
            hash.bytes(b"line-break-zones-and-refused-offset-fields");
        }
        if self.keep_empty_windows {
            hash.bytes(b"keep-empty-windows");
        }
        if self.include_end_day {
            hash.bytes(b"inclusive-end-day");
        }
        hash.finish()
    }
}

#[cfg(test)]
mod tests {
    use turbo_analysis::Layer;
    use turbo_analysis_layers::{Relation, TimeGrain, TimeKind};

    use super::*;

    fn reference() -> DateTime {
        DateTime::parse("2016-11-07T16:12:00").unwrap()
    }

    #[test]
    fn mentions_resolve_against_the_reference() {
        let a = TimeAnnotator::english();
        let text = "I'll be back tomorrow at 8am, for 3 hours, every Monday.";
        let t = a.find(text, ViewId::SOURCE, Some(reference()));
        assert_eq!(t.check(), Ok(()));
        let got: Vec<_> = t.spans.iter().map(|(i, s)| (&text[s.start as usize..s.end as usize], t.get(i))).collect();
        assert_eq!(got.len(), 3, "{got:?}");
        let (s, m) = got[0];
        assert_eq!((s, m.kind, m.timex), ("tomorrow at 8am", TimeKind::DateTime, "2016-11-08T08"));
        assert_eq!(m.start, Some(DateTime::parse("2016-11-08T08:00").unwrap().local_seconds()));
        assert!(!m.ambiguous);
        let (s, m) = got[1];
        assert_eq!((s, m.kind, m.timex, m.duration_ms), ("3 hours", TimeKind::Duration, "PT3H", Some(10_800_000)));
        let (s, m) = got[2];
        assert_eq!((s, m.kind, m.timex, m.start), ("every Monday", TimeKind::Set, "XXXX-WXX-1", None));
    }

    #[test]
    fn an_open_reading_is_ambiguous_and_takes_the_next_one() {
        let t = TimeAnnotator::english().find("See you Friday", ViewId::SOURCE, Some(reference()));
        let m = t.get(t.spans.iter().next().unwrap().0);
        assert!(m.ambiguous);
        assert_eq!(m.start, Some(DateTime::parse("2016-11-11T00:00").unwrap().local_seconds()));

        let t = TimeAnnotator::english().find(
            "from 5 for 1 hour",
            ViewId::SOURCE,
            Some(DateTime::parse("2018-05-28T12:00:00").unwrap()),
        );
        assert_eq!(t.check(), Ok(()));
        assert_eq!(t.len(), 1);
        let m = t.get(t.spans.iter().next().unwrap().0);
        assert_eq!(m.kind, TimeKind::TimeRange);
        assert!(m.ambiguous);
        assert_eq!(
            (m.timex, m.start, m.end, m.duration_ms),
            ("(T05,T06:00:00,PT1H)", Some(18_000), Some(21_600), Some(3_600_000))
        );

        let late = TimeAnnotator::english().find("from 11pm for 2 hours", ViewId::SOURCE, Some(reference()));
        assert_eq!(late.check(), Ok(()));
        let m = late.get(late.spans.iter().next().unwrap().0);
        assert_eq!(
            (m.kind, m.start, m.end, m.duration_ms),
            (TimeKind::TimeRange, Some(82_800), Some(3_600), Some(7_200_000))
        );
    }

    #[test]
    fn without_a_reference_relative_mentions_stay_unresolved() {
        let text = "tomorrow, yesterday, last week, Monday or May 29, not on 2016-11-07";
        let t = TimeAnnotator::english().find(text, ViewId::SOURCE, None);
        assert_eq!(t.check(), Ok(()));
        let got: Vec<_> = t.spans.iter().map(|(i, s)| (&text[s.start as usize..s.end as usize], t.get(i))).collect();
        assert_eq!(got.len(), 6, "{got:?}");
        for &(s, m) in &got[..5] {
            assert_eq!((s, m.timex, m.start, m.end), (s, "", None, None));
        }
        assert_eq!((got[0].1.kind, got[0].1.grain), (TimeKind::Date, TimeGrain::Day));
        assert_eq!((got[1].1.kind, got[1].1.grain), (TimeKind::Date, TimeGrain::Day));
        assert_eq!((got[2].1.kind, got[2].1.grain), (TimeKind::DateRange, TimeGrain::Week));
        assert_eq!((got[3].1.kind, got[3].1.grain), (TimeKind::Date, TimeGrain::Day));
        assert_eq!((got[4].1.kind, got[4].1.grain), (TimeKind::Date, TimeGrain::Day));
        let fixed = got[5].1;
        assert_eq!(fixed.timex, "2016-11-07");
        assert!(fixed.start.is_some());
    }

    #[test]
    fn the_fixed_reference_is_used_and_hashed() {
        let a = TimeAnnotator::english().with_reference(reference());
        let b = TimeAnnotator::english();
        assert_ne!(a.config_hash(), b.config_hash());
        assert_eq!(a.config_hash(), TimeAnnotator::english().with_reference(reference()).config_hash());
    }

    #[test]
    fn spanish_mentions_resolve() {
        let text = "Nos vemos mañana a las 8 de la tarde.";
        let t = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference()));
        assert_eq!(t.check(), Ok(()));
        let got: Vec<_> =
            t.spans.iter().map(|(i, s)| (&text[s.start as usize..s.end as usize], t.get(i).timex)).collect();
        assert_eq!(got, [("mañana a las 8 de la tarde", "2016-11-08T20")]);
    }

    #[test]
    fn inclusive_end_day_changes_only_numeric_range_bounds() {
        let plain = TimeAnnotator::english();
        let inclusive = TimeAnnotator::english().with_inclusive_end_day();
        assert_ne!(plain.config_hash(), inclusive.config_hash());
        let text = "November 18-19 2026";
        let plain_rows = plain.find(text, ViewId::SOURCE, None);
        let inclusive_rows = inclusive.find(text, ViewId::SOURCE, None);
        assert_eq!((plain_rows.len(), inclusive_rows.len()), (1, 1));
        let raw = plain_rows.get(plain_rows.spans.iter().next().unwrap().0);
        let row = inclusive_rows.get(inclusive_rows.spans.iter().next().unwrap().0);
        assert_eq!(
            row,
            TimeMention {
                end: raw.end.map(|end| end + DAY_SECONDS),
                duration_ms: Some(2 * DAY_SECONDS * 1_000),
                ..raw
            }
        );

        let rows = inclusive.find("monday to friday", ViewId::SOURCE, None);
        assert_eq!(rows.len(), 1);
        let open = rows.get(rows.spans.iter().next().unwrap().0);
        assert_eq!((open.start, open.end, open.duration_ms, open.timex), (None, None, None, ""));
    }

    #[test]
    fn numeric_calendar_bounds_keep_the_named_timex_and_require_a_reference_for_open_years() {
        let plain = TimeAnnotator::english();
        let inclusive = TimeAnnotator::english().with_inclusive_end_day();
        let text = "from january to february";
        let reference = DateTime::midnight(Date::new(2024, 2, 10).unwrap());
        let raw = plain.find(text, ViewId::SOURCE, Some(reference));
        let full = inclusive.find(text, ViewId::SOURCE, Some(reference));
        let open = inclusive.find(text, ViewId::SOURCE, None);
        assert_eq!((raw.len(), full.len(), open.len()), (1, 1, 1));
        let named = raw.get(raw.spans.iter().next().unwrap().0);
        let row = full.get(full.spans.iter().next().unwrap().0);
        let unresolved = open.get(open.spans.iter().next().unwrap().0);
        let midnight = |month| Some(DateTime::midnight(Date::new(2024, month, 1).unwrap()).local_seconds());
        assert_eq!((named.start, named.end), (midnight(1), midnight(2)));
        assert_eq!(row, TimeMention { end: midnight(3), duration_ms: Some(60 * DAY_SECONDS * 1_000), ..named });
        assert_eq!(
            (unresolved.start, unresolved.end, unresolved.duration_ms, unresolved.timex),
            (None, None, None, "")
        );
    }

    #[test]
    fn until_takes_in_a_relative_period_only_in_the_query_grammars() {
        let reference = Some(DateTime::midnight(Date::new(2026, 7, 14).unwrap()));
        let bound = |annotator: &TimeAnnotator, text: &str| {
            let rows = annotator.find(text, ViewId::SOURCE, reference);
            assert_eq!(rows.len(), 1, "{text}");
            let row = rows.get(rows.spans.iter().next().unwrap().0);
            (row.modifier.relation, row.start, row.end)
        };
        let day = |d| Some(DateTime::midnight(Date::new(2026, 7, d).unwrap()).local_seconds());
        for (document, query, text) in [
            (TimeAnnotator::english(), TimeAnnotator::english_for_queries(), "until next week"),
            (TimeAnnotator::english(), TimeAnnotator::english_for_queries(), "till next week"),
            (TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries(), "hasta la próxima semana"),
            (TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries(), "tot volgende week"),
        ] {
            assert_ne!(document.config_hash(), query.config_hash(), "{text}");
            assert_eq!(bound(&document, text), (Relation::Before, None, day(20)), "{text}");
            assert_eq!(bound(&query, text), (Relation::Until, None, day(27)), "{text}");
        }
        let query = TimeAnnotator::english_for_queries();
        // A day bound names the day's start; the query filter ends at the
        // next midnight, as for `<= tomorrow`.
        assert_eq!(bound(&query, "until july 20"), (Relation::Until, None, day(20)));
        assert_eq!(bound(&TimeAnnotator::english(), "until july 20"), (Relation::Before, None, day(20)));
        assert_eq!(bound(&query, "until the start of next week"), (Relation::Before, None, day(20)));
    }

    #[test]
    fn a_second_run_gives_the_same_layer() {
        let a = TimeAnnotator::english();
        let text = "from 5 to 6pm of April 22, then next week and the last 3 days";
        let first = a.find(text, ViewId::SOURCE, Some(reference()));
        let second = a.find(text, ViewId::SOURCE, Some(reference()));
        assert_eq!(first.len(), second.len());
        for (i, _) in first.spans.iter() {
            assert_eq!(first.get(i), second.get(i));
        }
    }
}
