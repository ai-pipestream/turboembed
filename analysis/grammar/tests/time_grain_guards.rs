//! The grain `TimeAnnotator` writes for a moved point and for the end of
//! a day, read from the text (#3376, #3379).
//!
//! A date moved by days or longer is one day whatever unit moved it; a
//! moved clock keeps the grain of the finest unit that moved it. The end
//! of a day alone is its last second; with a relation, or cut at the
//! reference (`later this year`), the row keeps the grain of its period.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

type Row = (TimeKind, TimeGrain, String, Option<i64>, Option<i64>);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The kind, grain, modifier and bounds of the one row that covers all
/// of `text`, read on Tuesday 2026-07-14 at midnight.
fn row(text: &str) -> Row {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    assert_eq!(rows.len(), 1, "{text}");
    let (ix, span) = rows.spans.iter().next().unwrap();
    assert_eq!(&text[span.range()], text);
    let r = rows.get(ix);
    (r.kind, r.grain, r.modifier.to_string(), r.start, r.end)
}

fn expect(kind: TimeKind, grain: TimeGrain, modifier: &str, start: Option<&str>, end: Option<&str>) -> Row {
    (kind, grain, modifier.to_string(), start.map(local), end.map(local))
}

#[test]
fn a_moved_clock_keeps_the_grain_of_its_finest_unit() {
    use TimeGrain::{Hour, Minute, Second};
    for (text, grain, at) in [
        ("3 hours from now", Hour, "2026-07-14T03:00"),
        ("3 hours ago", Hour, "2026-07-13T21:00"),
        ("half an hour ago", Hour, "2026-07-13T23:30"),
        // A clock that lands on a midnight is still a clock.
        ("24 hours from now", Hour, "2026-07-15T00:00"),
        ("in 1 day and 2 hours", Hour, "2026-07-15T02:00"),
        ("in a month and 3 hours", Hour, "2026-08-14T03:00"),
        ("90 minutes from now", Minute, "2026-07-14T01:30"),
        ("an hour and 30 minutes from now", Minute, "2026-07-14T01:30"),
        ("30 seconds ago", Second, "2026-07-13T23:59:30"),
    ] {
        assert_eq!(row(text), expect(TimeKind::DateTime, grain, "", Some(at), None), "{text}");
    }
    let since = expect(TimeKind::DateTimeRange, Hour, "since", Some("2026-07-13T21:00"), None);
    assert_eq!(row("since 3 hours ago"), since);
}

#[test]
fn a_moved_date_is_one_day_whatever_unit_moved_it() {
    for (text, day) in [
        ("2 days ago", "2026-07-12T00:00"),
        ("in 2 days", "2026-07-16T00:00"),
        ("2 weeks from today", "2026-07-28T00:00"),
        ("2 weeks before today", "2026-06-30T00:00"),
        ("in 1 week and 2 days", "2026-07-23T00:00"),
        ("3 months ago", "2026-04-14T00:00"),
        ("a year ago", "2025-07-14T00:00"),
        // A month on from January 31 is the last day of February, and a
        // year on from a leap day is February 28.
        ("a month from january 31", "2027-02-28T00:00"),
        ("a year from feb 29 2028", "2029-02-28T00:00"),
    ] {
        assert_eq!(row(text), expect(TimeKind::Date, TimeGrain::Day, "", Some(day), None), "{text}");
    }
    let after = expect(TimeKind::DateRange, TimeGrain::Day, "after", Some("2026-07-28T00:00"), None);
    assert_eq!(row("after 2 weeks from today"), after);
}

#[test]
fn only_the_end_of_a_day_alone_has_second_grain() {
    for (text, last_second) in [
        ("end of tomorrow", "2026-07-15T23:59:59"),
        ("the end of the day", "2026-07-14T23:59:59"),
        ("end of monday", "2026-07-20T23:59:59"),
    ] {
        let alone = expect(TimeKind::DateTime, TimeGrain::Second, "", Some(last_second), None);
        assert_eq!(row(text), alone, "{text}");
    }
    // With a relation the row is a range of the day and keeps day grain.
    let noon = Some("2026-07-15T12:00");
    let midnight = Some("2026-07-16T00:00");
    for (text, modifier, start, end) in [
        ("since the end of tomorrow", "since-end", noon, None),
        ("after the end of tomorrow", "after-end", midnight, None),
        ("before the end of tomorrow", "before-end", None, midnight),
        ("until the end of tomorrow", "before-end", None, midnight),
        ("after the end of the day", "after-end", Some("2026-07-15T00:00"), None),
        // The later part of a day is its second half, not its last second.
        ("late tomorrow", "end", noon, midnight),
        ("later today", "end", Some("2026-07-14T12:00"), Some("2026-07-15T00:00")),
    ] {
        let ranged = expect(TimeKind::DateTimeRange, TimeGrain::Day, modifier, start, end);
        assert_eq!(row(text), ranged, "{text}");
    }
}

#[test]
fn a_period_cut_at_the_reference_keeps_its_grain() {
    use TimeGrain::{Month, Week, Year};
    for (text, grain, modifier, start, end) in [
        ("later this year", Year, "", "2026-07-14T00:00", "2027-01-01T00:00"),
        ("later this month", Month, "", "2026-07-16T00:00", "2026-08-01T00:00"),
        ("later this week", Week, "", "2026-07-16T00:00", "2026-07-20T00:00"),
        // Not cut: the end of a period is its last part and shows it.
        ("end of this year", Year, "end", "2026-07-01T00:00", "2027-01-01T00:00"),
        ("end of next week", Week, "end", "2026-07-23T00:00", "2026-07-27T00:00"),
    ] {
        assert_eq!(row(text), expect(TimeKind::DateRange, grain, modifier, Some(start), Some(end)), "{text}");
    }
}
