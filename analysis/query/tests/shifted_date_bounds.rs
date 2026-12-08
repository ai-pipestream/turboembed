//! A date moved by a duration of whole days or longer is one day (#3322);
//! a moved clock keeps the grain of the duration's finest unit.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

#[test]
fn a_shifted_calendar_date_covers_one_day() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, comparison, lower, upper) in [
        ("2 weeks after today", Range, Some("2026-07-28T00:00"), Some("2026-07-29T00:00")),
        ("after 2 weeks from today", Gte, Some("2026-07-29T00:00"), None),
        ("before 2 weeks from today", Lt, None, Some("2026-07-28T00:00")),
        ("2 weeks before today", Range, Some("2026-06-30T00:00"), Some("2026-07-01T00:00")),
        // A month on from January 31 is the last day of February.
        ("a month from january 31", Range, Some("2027-02-28T00:00"), Some("2027-03-01T00:00")),
        ("a year from feb 29 2028", Range, Some("2029-02-28T00:00"), Some("2029-03-01T00:00")),
        // A clock moved by hours is an hour, not a day.
        ("3 hours from now", Range, Some("2026-07-14T03:00"), Some("2026-07-14T04:00")),
        ("in 1 day and 2 hours", Range, Some("2026-07-15T02:00"), Some("2026-07-15T03:00")),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds),
            (comparison, lower.map(local), upper.map(local)),
            "{query}"
        );
    }
}
