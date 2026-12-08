//! The end of a day alone is its last second, a half-open range of one
//! second (#3323).

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(query: &str) -> (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.duration_ms)
}

#[test]
fn end_of_tomorrow_covers_its_final_second() {
    for (query, last_second, next_midnight) in [
        ("end of tomorrow", "2026-07-15T23:59:59", "2026-07-16T00:00"),
        ("end of the day", "2026-07-14T23:59:59", "2026-07-15T00:00"),
        // The last day of a year and a leap day end at the next midnight.
        ("end of dec 31 2026", "2026-12-31T23:59:59", "2027-01-01T00:00"),
        ("the end of feb 29 2028", "2028-02-29T23:59:59", "2028-03-01T00:00"),
    ] {
        assert_eq!(
            row(query),
            (QueryComparisonOp::Range, Some(local(last_second)), Some(local(next_midnight)), Some(1_000)),
            "{query}"
        );
    }
}

/// `after the end of the day` reads `after` around the last second, so its
/// bound is the next midnight, not a day later.
#[test]
fn after_the_end_of_the_day_is_bound_at_the_next_midnight() {
    let (_, start, end, _) = row("after the end of the day");
    assert_eq!((start, end), (Some(local("2026-07-15T00:00")), None));
}
