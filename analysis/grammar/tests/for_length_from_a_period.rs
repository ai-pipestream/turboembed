//! A clock length starting from a week, month, quarter or year runs from
//! the period's first day at 00:00, and reports the finest unit of the
//! length as its grain, as a clock length starting from a day does.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

#[test]
fn a_clock_length_from_a_period_reports_its_own_grain() {
    let english = TimeAnnotator::english();
    for (text, grain, timex, start, end) in [
        (
            "30 minutes starting 2027",
            TimeGrain::Minute,
            "(2027-01-01T00:00,2027-01-01T00:30:00,PT30M)",
            "2027-01-01T00:00",
            "2027-01-01T00:30",
        ),
        (
            "90 seconds starting next month",
            TimeGrain::Second,
            "(2026-08-01T00:00:00,2026-08-01T00:01:30,PT1M30S)",
            "2026-08-01T00:00",
            "2026-08-01T00:01:30",
        ),
        (
            "1 hour and 30 minutes starting next quarter",
            TimeGrain::Minute,
            "(2026-10-01T00:00,2026-10-01T01:30:00,PT1H30M)",
            "2026-10-01T00:00",
            "2026-10-01T01:30",
        ),
        (
            "2 hours starting next week",
            TimeGrain::Hour,
            "(2026-07-20T00,2026-07-20T02:00:00,PT2H)",
            "2026-07-20T00:00",
            "2026-07-20T02:00",
        ),
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.grain, row.timex.to_string(), row.start, row.end)
            })
            .collect();
        assert_eq!(
            mentions,
            [(text, TimeKind::DateTimeRange, grain, timex.to_owned(), seconds(start), seconds(end))],
            "{text}",
        );
    }
}

/// A month with no year gives the value its first day written out
/// gives: the same kind, grain, TIMEX3 value and bounds. `30 minutes
/// starting march` named 2026-03-01 while `30 minutes starting march 1`
/// named no year and read 2027-03-01.
#[test]
fn a_month_with_no_year_gives_the_value_of_its_first_day() {
    let english = TimeAnnotator::english();
    let value = |text: &str| {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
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
    };
    for (month, kind, grain, timex, start) in [
        (
            "30 minutes starting march",
            TimeKind::DateTimeRange,
            TimeGrain::Minute,
            "(XXXX-03-01T00:00,XXXX-03-01T00:30:00,PT30M)",
            "2027-03-01T00:00",
        ),
        (
            "2 hours starting march",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-03-01T00,XXXX-03-01T02:00:00,PT2H)",
            "2027-03-01T00:00",
        ),
        (
            "2 hours starting september",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(XXXX-09-01T00,XXXX-09-01T02:00:00,PT2H)",
            "2026-09-01T00:00",
        ),
        (
            "2 weeks starting march",
            TimeKind::DateRange,
            TimeGrain::Day,
            "(2026-03-01,2026-03-15,P2W)",
            "2026-03-01T00:00",
        ),
    ] {
        let got = value(month);
        assert_eq!((got.0, got.1, got.2.as_str(), got.3), (kind, grain, timex, seconds(start)), "{month}");
        assert_eq!(got, value(&format!("{month} 1")), "{month} against its first day");
    }
}

/// A short decade start reads as the decade does alone: `2 weeks
/// starting the 90s` counts from 1990, the last such decade by the
/// reference, not from 2090.
#[test]
fn a_short_decade_start_reads_as_the_decade_does_alone() {
    let english = TimeAnnotator::english();
    for (text, kind, grain, timex, start, end) in [
        (
            "2 weeks starting the 90s",
            TimeKind::DateRange,
            TimeGrain::Day,
            "(1990-01-01,1990-01-15,P2W)",
            "1990-01-01T00:00",
            "1990-01-15T00:00",
        ),
        (
            "2 hours starting the 90s",
            TimeKind::DateTimeRange,
            TimeGrain::Hour,
            "(1990-01-01T00,1990-01-01T02:00:00,PT2H)",
            "1990-01-01T00:00",
            "1990-01-01T02:00",
        ),
    ] {
        let rows = english.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.grain, row.timex.to_string(), row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, kind, grain, timex.to_owned(), seconds(start), seconds(end))], "{text}",);
    }
}

/// An upper head before a clock length from the year to date compares the
/// length, as before any other period, and the year to date keeps its
/// words: `less than 2 hours starting the year to date` is the compared
/// length and the year from January 1 to the reference day, as `less than
/// 2 hours starting the month to date` is. The length from the year to
/// date, which no resolver reads from a clock, does not take the phrase
/// and leave nothing.
#[test]
fn an_upper_head_before_a_clock_length_from_the_year_to_date_keeps_the_year_to_date() {
    let reference = DateTime::parse("2026-07-14T00:00");
    let mut wrong = Vec::new();
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for head in ["less than", "no more than", "at most", "under"] {
            for length in ["2 hours", "30 minutes", "36 hours"] {
                for cue in ["starting", "starting from"] {
                    let phrase = format!("{head} {length} {cue} the year to date");
                    for text in [phrase.clone(), format!("Sales {phrase} were up.")] {
                        let rows = annotator.find(&text, ViewId::SOURCE, reference);
                        let got: Vec<(String, String)> = rows
                            .spans
                            .iter()
                            .map(|(i, span)| (text[span.range()].to_owned(), rows.get(i).timex.to_string()))
                            .collect();
                        let year = (format!("{cue} the year to date"), "(2026-01-01,2026-07-14,P194D)".to_owned());
                        if got.len() != 2 || !got[0].0.ends_with(length) || got[1] != year {
                            wrong.push(format!("{text:?}: {got:?}"));
                        }
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
