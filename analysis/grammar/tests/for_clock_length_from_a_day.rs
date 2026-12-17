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

/// An upper head or a sign before the length keeps the length a duration
/// of its own: no span from the day's 00:00 is read. The lower tail of a
/// longer upper head (`more than` in `no more than`) does not bind in its
/// place. Without a comparison, and after `within`, the span is read.
#[test]
fn a_compared_clock_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    let kinds = |text: &str| -> Vec<(TimeKind, String)> {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        rows.spans.iter().map(|(i, span)| (rows.get(i).kind, text[span.range()].to_owned())).collect()
    };
    for (text, length) in [
        ("less than 3 hours starting tomorrow", "3 hours"),
        ("no more than 3 hours starting tomorrow", "3 hours"),
        ("not more than 3 hours beginning tomorrow", "3 hours"),
        ("no more than 30 minutes starting today", "30 minutes"),
        ("under 3 hours beginning tomorrow", "3 hours"),
        ("> 3 hours starting tomorrow", "3 hours"),
        ("< 3 hours starting tomorrow", "3 hours"),
        (">= 30 minutes starting today", "30 minutes"),
        ("fewer than 90 seconds starting today", "90 seconds"),
        ("less than half an hour starting tomorrow", "half an hour"),
        ("at most half an hour and 30 minutes starting tomorrow", "half an hour and 30 minutes"),
        ("less than one half hour starting tomorrow", "one half hour"),
        ("less than 2 and a half hours starting tomorrow", "2 and a half hours"),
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

/// A lower head before a clock length from a whole day is on or after
/// that day's 00:00 moved by the length, as before `<length> after
/// <day>`: one mention over the whole text, with no end.
#[test]
fn a_lower_head_before_a_clock_length_from_a_day_starts_after_the_length() {
    let english = TimeAnnotator::english();
    for (text, start) in [
        ("more than 3 hours starting tomorrow", "2026-07-15T03:00"),
        ("at least 3 hours starting tomorrow", "2026-07-15T03:00"),
        ("no less than 3 hours starting tomorrow", "2026-07-15T03:00"),
        ("not less than 2 hours starting monday", "2026-07-20T02:00"),
        ("no fewer than 3 hours starting tomorrow", "2026-07-15T03:00"),
        ("over 3 hours beginning tomorrow", "2026-07-15T03:00"),
        ("at least 2 hours starting today", "2026-07-14T02:00"),
        ("more than 30 minutes starting tomorrow", "2026-07-15T00:30"),
        ("at least 1 hour 30 minutes starting tomorrow", "2026-07-15T01:30"),
        ("at least 1 hour and 30 minutes beginning tomorrow", "2026-07-15T01:30"),
        ("at least 2 hours starting july 20", "2026-07-20T02:00"),
        ("more than 2 hours starting christmas", "2026-12-25T02:00"),
    ] {
        let (_, _, timex, got_start, got_end) = mention(&english, text);
        assert_eq!((got_start, got_end), (seconds(start), None), "{text}: {timex}");
    }
}

/// The tail of a longer length is no span of its own. A comparison the
/// grammar has no rule for (`at most`, `up to`) refuses the whole length,
/// and its last part must not become a span from the day's 00:00. A span
/// a lower head binds takes the whole length and the head.
#[test]
fn the_tail_of_a_compared_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    for text in [
        "at most 2 hours and 30 minutes starting tomorrow",
        "up to 2 hours, 30 minutes starting tomorrow",
        "at least 1 hour 30 minutes starting tomorrow",
        "under one hour and thirty minutes beginning tomorrow",
        "at most 2 hours, and 30 minutes starting tomorrow",
        "at most 2h 30 minutes starting tomorrow",
        "at most 2h and 30 minutes starting tomorrow",
        "less than 2h, 30 minutes starting tomorrow",
        "at most one hour and thirty minutes starting tomorrow",
        "at most 1 hour and 30 minutes starting tomorrow",
        "at most the hour and 30 minutes starting tomorrow",
        "at most \u{bd} hour and 30 minutes starting tomorrow",
        "at most an hour and a half and 30 minutes starting tomorrow",
        "at most 2-hour 30 minutes starting tomorrow",
        "at most 2.5 hours and 30 minutes starting tomorrow",
        "at most 3 days and 2h starting tomorrow",
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let got: Vec<_> = rows.spans.iter().map(|(i, span)| (rows.get(i).kind, &text[span.range()])).collect();
        assert!(got.iter().all(|(kind, s)| *kind != TimeKind::DateTimeRange || *s == text), "{text}: {got:?}");
    }
}

/// `a few` and `a couple of` open the length one word after the article,
/// which must not hide the comparison before it: a span from the day
/// takes the head too, or is not read.
#[test]
fn a_compared_article_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    for text in [
        "at least a few hours starting tomorrow",
        "less than a couple of hours starting tomorrow",
        "at most a couple hours starting tomorrow",
        "at most an hour starting tomorrow",
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let got: Vec<_> = rows.spans.iter().map(|(i, span)| (rows.get(i).kind, &text[span.range()])).collect();
        assert!(got.iter().all(|(kind, s)| *kind != TimeKind::DateTimeRange || *s == text), "{text}: {got:?}");
    }
    let (kind, ..) = mention(&english, "a couple of hours starting tomorrow");
    assert_eq!(kind, TimeKind::DateTimeRange);
}

/// A calendar period before a length (`this week`, `every day`) is no
/// length it continues: the length keeps its span from the day's 00:00.
/// The match must be the length and its day, with the period apart.
#[test]
fn a_calendar_period_before_a_length_does_not_hide_its_span() {
    let english = TimeAnnotator::english();
    for (text, span, timex) in [
        ("every week for 2 hours from today", "for 2 hours from today", "(2026-07-14T00,2026-07-14T02:00:00,PT2H)"),
        ("this week for 2 hours from today", "for 2 hours from today", "(2026-07-14T00,2026-07-14T02:00:00,PT2H)"),
        (
            "this week, 2 hours starting tomorrow",
            "2 hours starting tomorrow",
            "(2026-07-15T00,2026-07-15T02:00:00,PT2H)",
        ),
        (
            "every day, 30 minutes starting tomorrow",
            "30 minutes starting tomorrow",
            "(2026-07-15T00:00,2026-07-15T00:30:00,PT30M)",
        ),
        (
            "last week and 2 hours starting tomorrow",
            "2 hours starting tomorrow",
            "(2026-07-15T00,2026-07-15T02:00:00,PT2H)",
        ),
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let got: Vec<_> = rows
            .spans
            .iter()
            .filter(|(i, _)| rows.get(*i).kind == TimeKind::DateTimeRange)
            .map(|(i, s)| (&text[s.range()], rows.get(i).timex.to_string()))
            .collect();
        assert_eq!(got, [(span, timex.to_owned())], "{text}");
    }
}

/// A length that is no whole number of seconds has no span from a day:
/// it would be empty.
#[test]
fn a_sub_second_clock_length_is_no_span_from_the_day() {
    let english = TimeAnnotator::english();
    for text in ["0.5 seconds starting tomorrow", "for 0.5 seconds from today", "1.5 seconds starting today"] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let got: Vec<_> = rows.spans.iter().map(|(i, span)| (rows.get(i).kind, &text[span.range()])).collect();
        assert!(got.iter().all(|(kind, _)| *kind != TimeKind::DateTimeRange), "{text}: {got:?}");
    }
}
