//! A clock length starting from a day runs from that day's 00:00. A
//! length in minutes or seconds reports its own grain, as the
//! `more than` reading of the same length does. When the day is a
//! weekday and the length crosses more than one day, the end of the
//! range names the weekday it lands on.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

fn mention(annotator: &TimeAnnotator, text: &str) -> (TimeKind, TimeGrain, String, Option<i64>, Option<i64>) {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mentions: Vec<_> = rows
        .spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            assert_eq!(&text[span.range()], text, "{text}");
            (row.kind, row.grain, row.timex.to_string(), row.start, row.end)
        })
        .collect();
    assert_eq!(mentions.len(), 1, "{text}: {mentions:?}");
    mentions.into_iter().next().unwrap()
}

#[test]
fn minute_and_second_lengths_starting_from_a_day_report_their_own_grain() {
    let english = TimeAnnotator::english();
    for (text, grain, timex, start, end) in [
        (
            "30 minutes starting tomorrow",
            TimeGrain::Minute,
            "(2026-07-15T00:00,2026-07-15T00:30:00,PT30M)",
            "2026-07-15T00:00",
            "2026-07-15T00:30",
        ),
        (
            "90 seconds starting today",
            TimeGrain::Second,
            "(2026-07-14T00:00:00,2026-07-14T00:01:30,PT1M30S)",
            "2026-07-14T00:00",
            "2026-07-14T00:01:30",
        ),
        (
            "2 hours starting tomorrow",
            TimeGrain::Hour,
            "(2026-07-15T00,2026-07-15T02:00:00,PT2H)",
            "2026-07-15T00:00",
            "2026-07-15T02:00",
        ),
        (
            "for 30 minutes from today",
            TimeGrain::Minute,
            "(2026-07-14T00:00,2026-07-14T00:30:00,PT30M)",
            "2026-07-14T00:00",
            "2026-07-14T00:30",
        ),
        (
            "for 90 seconds from today",
            TimeGrain::Second,
            "(2026-07-14T00:00:00,2026-07-14T00:01:30,PT1M30S)",
            "2026-07-14T00:00",
            "2026-07-14T00:01:30",
        ),
        (
            "for 3 hours from today",
            TimeGrain::Hour,
            "(2026-07-14T00,2026-07-14T03:00:00,PT3H)",
            "2026-07-14T00:00",
            "2026-07-14T03:00",
        ),
        (
            "1 hour and 30 minutes starting tomorrow",
            TimeGrain::Minute,
            "(2026-07-15T00:00,2026-07-15T01:30:00,PT1H30M)",
            "2026-07-15T00:00",
            "2026-07-15T01:30",
        ),
    ] {
        assert_eq!(
            mention(&english, text),
            (TimeKind::DateTimeRange, grain, timex.to_string(), seconds(start), seconds(end)),
            "{text}",
        );
    }
}

#[test]
fn weekday_start_with_length_over_one_day_ends_on_its_real_weekday() {
    let english = TimeAnnotator::english();
    for (text, timex, start, end) in [
        (
            "60 hours starting monday",
            "(XXXX-WXX-1T00,XXXX-WXX-3T12:00:00,PT60H)",
            "2026-07-20T00:00",
            "2026-07-22T12:00",
        ),
        (
            "2 days and 3 hours starting monday",
            "(XXXX-WXX-1T00:00:00,XXXX-WXX-3T03:00:00,P2DT3H)",
            "2026-07-20T00:00",
            "2026-07-22T03:00",
        ),
        (
            "1 business day and 3 hours starting saturday",
            "(XXXX-WXX-6T00:00:00,XXXX-WXX-1T03:00:00,P1BDT3H)",
            "2026-07-18T00:00",
            "2026-07-20T03:00",
        ),
        // A clock range that ends after midnight keeps its one-day step.
        ("monday 11pm to 1am", "(XXXX-WXX-1T23,XXXX-WXX-2T01,PT2H)", "2026-07-20T23:00", "2026-07-21T01:00"),
    ] {
        assert_eq!(
            mention(&english, text),
            (TimeKind::DateTimeRange, TimeGrain::Hour, timex.to_string(), seconds(start), seconds(end)),
            "{text}",
        );
    }
}

/// A comparison before the length keeps the length a duration of its own:
/// no span from the day's 00:00 is read. Without a comparison, and after
/// `within`, the span is read.
#[test]
fn a_compared_clock_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    let kinds = |text: &str| -> Vec<(TimeKind, String)> {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        rows.spans.iter().map(|(i, span)| (rows.get(i).kind, text[span.range()].to_owned())).collect()
    };
    for (text, length) in [
        ("less than 3 hours starting tomorrow", "3 hours"),
        ("more than 3 hours starting tomorrow", "3 hours"),
        ("no less than 3 hours starting tomorrow", "3 hours"),
        ("at least 3 hours starting tomorrow", "3 hours"),
        ("under 3 hours beginning tomorrow", "3 hours"),
        ("< 3 hours starting tomorrow", "3 hours"),
        (">= 30 minutes starting today", "30 minutes"),
        ("fewer than 90 seconds starting today", "90 seconds"),
    ] {
        let got = kinds(text);
        assert!(got.iter().all(|(kind, _)| *kind != TimeKind::DateTimeRange), "{text}: {got:?}");
        assert!(got.iter().any(|(kind, s)| *kind == TimeKind::Duration && s.ends_with(length)), "{text}: {got:?}");
    }
    for text in ["3 hours starting tomorrow", "within 3 hours starting tomorrow"] {
        let got = kinds(text);
        assert_eq!(got, [(TimeKind::DateTimeRange, "3 hours starting tomorrow".to_owned())], "{text}");
    }
}

/// The tail of a longer length is no span of its own. A comparison the
/// grammar has no rule for (`at most`, `up to`) refuses the whole length,
/// and its last part must not become a span from the day's 00:00.
#[test]
fn the_tail_of_a_compared_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    for text in [
        "at most 2 hours and 30 minutes starting tomorrow",
        "up to 2 hours, 30 minutes starting tomorrow",
        "at least 1 hour 30 minutes starting tomorrow",
        "under one hour and thirty minutes beginning tomorrow",
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let got: Vec<_> = rows.spans.iter().map(|(i, span)| (rows.get(i).kind, &text[span.range()])).collect();
        assert!(got.iter().all(|(kind, _)| *kind != TimeKind::DateTimeRange), "{text}: {got:?}");
    }
}
