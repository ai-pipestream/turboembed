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

/// Every row in `text` with its surface, for phrases that stay apart.
fn rows(text: &str) -> Vec<(String, Row)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), (r.kind, r.grain, r.modifier.to_string(), r.start, r.end))
        })
        .collect()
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
        // Friday 17 July, and the same day reached by a move, end together.
        ("end of friday", "2026-07-17T23:59:59"),
        ("end of 3 days from today", "2026-07-17T23:59:59"),
        ("the end of 3 days from today", "2026-07-17T23:59:59"),
        ("end of the day 3 days from today", "2026-07-17T23:59:59"),
        ("3 days from the end of the day", "2026-07-17T23:59:59"),
        ("3 days after the end of the day", "2026-07-17T23:59:59"),
        ("end of 2 weeks from today", "2026-07-28T23:59:59"),
        ("end of the day 2 weeks from today", "2026-07-28T23:59:59"),
        ("2 weeks from the end of the day", "2026-07-28T23:59:59"),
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
        // The exclusive end of the moved day is the next midnight.
        ("after the end of 3 days from today", "after-end", Some("2026-07-18T00:00"), None),
        ("before the end of 3 days from today", "before-end", None, Some("2026-07-18T00:00")),
        ("by the end of 2 weeks from now", "before-end", None, Some("2026-07-29T00:00")),
        // The later part of a day is its second half, not its last second.
        ("late tomorrow", "end", noon, midnight),
        ("later today", "end", Some("2026-07-14T12:00"), Some("2026-07-15T00:00")),
        ("later tomorrow", "end", noon, midnight),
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

/// A clipped end portion stays apart from a move, because it is a
/// second half and not a last second. Other portions of a moved day
/// stay apart too. Each phrase reads as it did before moved ends.
#[test]
fn a_clipped_or_other_portion_of_a_moved_day_stays_apart() {
    for text in
        ["late 3 days from today", "later 3 days from today", "start of 3 days from today", "mid 3 days from today"]
    {
        let day = (
            "3 days from today".to_string(),
            expect(TimeKind::Date, TimeGrain::Day, "", Some("2026-07-17T00:00"), None),
        );
        assert_eq!(rows(text), [day], "{text}");
    }
    let dur = ("3 days".to_string(), expect(TimeKind::Duration, TimeGrain::Day, "", None, None));
    assert_eq!(
        rows("3 days after late tomorrow"),
        [
            dur.clone(),
            (
                "after late tomorrow".to_string(),
                expect(TimeKind::DateTimeRange, TimeGrain::Day, "after-end", Some("2026-07-16T00:00"), None)
            ),
        ]
    );
    assert_eq!(
        rows("3 days after later today"),
        [
            dur.clone(),
            (
                "after later today".to_string(),
                expect(TimeKind::DateTimeRange, TimeGrain::Day, "after-end", Some("2026-07-15T00:00"), None)
            ),
        ]
    );
    assert_eq!(
        rows("3 days from the start of the day"),
        [
            dur.clone(),
            (
                "start of the day".to_string(),
                expect(
                    TimeKind::DateTimeRange,
                    TimeGrain::Day,
                    "start",
                    Some("2026-07-14T00:00"),
                    Some("2026-07-14T12:00")
                )
            ),
        ]
    );
    // A moved period and a week after a day end are not a moved day.
    assert_eq!(
        rows("end of the day after this month"),
        [(
            "the day after this month".to_string(),
            expect(TimeKind::Date, TimeGrain::Day, "", Some("2026-08-01T00:00"), None)
        )]
    );
    assert_eq!(
        rows("3 days from the end of this week"),
        [
            dur,
            (
                "end of this week".to_string(),
                expect(TimeKind::DateRange, TimeGrain::Week, "end", Some("2026-07-16T00:00"), Some("2026-07-20T00:00"))
            ),
        ]
    );
    assert_eq!(
        rows("end of the day next week"),
        [
            (
                "end of the day".to_string(),
                expect(TimeKind::DateTime, TimeGrain::Second, "", Some("2026-07-14T23:59:59"), None)
            ),
            (
                "next week".to_string(),
                expect(TimeKind::DateRange, TimeGrain::Week, "", Some("2026-07-20T00:00"), Some("2026-07-27T00:00"))
            ),
        ]
    );
}

/// A comparator on the duration bounds elapsed time and does not name
/// a plain moved end. Those phrases keep the comparator on its own
/// mention and the end on its own, as they did before moved ends.
#[test]
fn a_compared_duration_before_a_day_end_stays_apart() {
    let after_end = (
        "after the end of the day".to_string(),
        expect(TimeKind::DateTimeRange, TimeGrain::Day, "after-end", Some("2026-07-15T00:00"), None),
    );
    assert_eq!(
        rows("more than 3 days after the end of the day"),
        [
            ("more than 3 days".to_string(), expect(TimeKind::Duration, TimeGrain::Day, "more", None, None)),
            after_end.clone()
        ]
    );
    assert_eq!(
        rows("less than 3 days after the end of the day"),
        [
            ("less than 3 days".to_string(), expect(TimeKind::Duration, TimeGrain::Day, "less", None, None)),
            after_end.clone()
        ]
    );
    // A head no length rule reads stays apart in the same way: a plain
    // duration and the day end on their own. So do the Spanish heads,
    // which the English grammar does not know.
    let plain = ("3 days".to_string(), expect(TimeKind::Duration, TimeGrain::Day, "", None, None));
    for head in [
        "over",
        "above",
        "exceeding",
        "under",
        "below",
        "min",
        "minimum",
        "max",
        "maximum",
        "no less",
        "no more",
        "greater than",
        "higher than",
        "lower than",
        "longer than",
        "shorter than",
        "earlier than",
        "later than",
        "no over",
        "no above",
        "no exceeding",
        "no under",
        "no below",
        "no-less",
        "no-more",
        "al menos",
        "por lo menos",
        "como minimo",
        "como mínimo",
        "como máximo",
        "como maximo",
        "más de",
        "mas de",
        "menos de",
        "un máximo de",
        "un mínimo de",
        "máximo de",
        "minimo de",
    ] {
        let text = format!("{head} 3 days after the end of the day");
        assert_eq!(rows(&text), [plain.clone(), after_end.clone()], "{text}");
    }
    // A head the duration rules read with its length keeps it, the
    // negation too, and the day end is still its own mention.
    for (heads, relation) in [
        (
            &[
                "at most",
                "up to",
                "no more than",
                "not more than",
                "no greater than",
                "not greater than",
                "no higher than",
                "not higher than",
                "not over",
                "not-over",
                "not\u{200b}over",
                "not above",
                "not exceeding",
                "a maximum of",
                "maximum of",
                "a max of",
                "max of",
            ][..],
            "until",
        ),
        (
            &[
                "at least",
                "no less than",
                "not less than",
                "no fewer than",
                "not fewer than",
                "no lower than",
                "not lower than",
                "not under",
                "not below",
                "a minimum of",
                "minimum of",
            ],
            "since",
        ),
        (&["fewer than", "less than"], "less"),
        (&["more than"], "more"),
    ] {
        for head in heads {
            let text = format!("{head} 3 days after the end of the day");
            let dur = (format!("{head} 3 days"), expect(TimeKind::Duration, TimeGrain::Day, relation, None, None));
            assert_eq!(rows(&text), [dur, after_end.clone()], "{text}");
        }
    }
    // A head on a move from the day end, and a trailing `or more` or
    // `or less` on the duration, stay apart too.
    let today_end = (
        "the end of the day".to_string(),
        expect(TimeKind::DateTime, TimeGrain::Second, "", Some("2026-07-14T23:59:59"), None),
    );
    for (head, surface, relation) in
        [("over", "3 days", ""), ("at least", "at least 3 days", "since"), ("at most", "at most 3 days", "until")]
    {
        let text = format!("{head} 3 days from the end of the day");
        let dur = (surface.to_string(), expect(TimeKind::Duration, TimeGrain::Day, relation, None, None));
        assert_eq!(rows(&text), [dur, today_end.clone()], "{text}");
    }
    for text in ["3 days or more after the end of the day", "3 days or less after the end of the day"] {
        assert_eq!(rows(text), [plain.clone(), after_end.clone()], "{text}");
    }
    assert_eq!(
        rows("within 3 days from the end of the day"),
        [
            (
                "within 3 days".to_string(),
                expect(TimeKind::DateRange, TimeGrain::Day, "", Some("2026-07-14T00:00"), Some("2026-07-17T00:00"))
            ),
            (
                "the end of the day".to_string(),
                expect(TimeKind::DateTime, TimeGrain::Second, "", Some("2026-07-14T23:59:59"), None)
            ),
        ]
    );
    assert_eq!(
        rows("within the next 3 days from the end of the day"),
        [
            (
                "within the next 3 days".to_string(),
                expect(TimeKind::DateRange, TimeGrain::Day, "", Some("2026-07-14T00:00"), Some("2026-07-17T00:00"))
            ),
            (
                "the end of the day".to_string(),
                expect(TimeKind::DateTime, TimeGrain::Second, "", Some("2026-07-14T23:59:59"), None)
            ),
        ]
    );
}

#[test]
fn only_nonzero_components_set_the_grain_of_a_mixed_shift() {
    for (mixed, simple) in [
        ("at least 1 week and 0 hours ago", "at least 1 week ago"),
        ("at most 1 week and 0 hours after christmas", "at most 1 week after christmas"),
        ("at most 1 week and 0 hours before christmas", "at most 1 week before christmas"),
        ("under 1 day and 0 minutes ago", "under 1 day ago"),
        ("2 hours and 0 minutes from now", "2 hours from now"),
        ("0 days and 2 hours ago", "2 hours ago"),
    ] {
        assert_eq!(row(mixed), row(simple), "{mixed}");
    }
    assert_eq!(row("0 hours ago").1, TimeGrain::Hour);
}
