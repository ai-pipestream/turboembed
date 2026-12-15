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
