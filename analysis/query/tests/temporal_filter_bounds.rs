//! Temporal filter bounds that the half-open, relational reading needs: an
//! `after` bound on a named day is the end of that day (#3286).

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(filter.surface, query, "{query}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

#[test]
fn after_a_day_is_bounded_by_the_end_of_that_day() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let analyzer = on_2026_07_14();
    for (query, comparison, start, end) in [
        // A named day: the bound is the next midnight (#3286).
        ("after yesterday", Gt, Some("2026-07-14T00:00"), None),
        ("after today", Gt, Some("2026-07-15T00:00"), None),
        ("after tomorrow", Gt, Some("2026-07-16T00:00"), None),
        ("after Monday", Gt, Some("2026-07-21T00:00"), None),
        ("after May 5", Gt, Some("2027-05-06T00:00"), None),
        ("after 1/1/2015", Gt, Some("2015-01-02T00:00"), None),
        // A period already ends where it ends.
        ("after 2016", Gt, Some("2017-01-01T00:00"), None),
        ("after next week", Gt, Some("2026-07-27T00:00"), None),
        ("after this month", Gt, Some("2026-08-01T00:00"), None),
        ("after the first 10 days of 2026", Gt, Some("2026-01-11T00:00"), None),
        ("after the end of tomorrow", Gt, Some("2026-07-16T00:00"), None),
        ("after tomorrow morning", Gt, Some("2026-07-15T12:00"), None),
        ("after tomorrow at 5pm", Gt, Some("2026-07-15T17:00"), None),
        // Other relations keep the start of the day.
        ("since yesterday", Gte, Some("2026-07-13T00:00"), None),
        ("before tomorrow", Lt, None, Some("2026-07-15T00:00")),
    ] {
        let (got, got_start, got_end, _) = row(&analyzer, query);
        assert_eq!((got, got_start, got_end), (comparison, start.map(local), end.map(local)), "{query}");
    }
    // A clock is a point: `after 3pm` stays at 15:00 local.
    assert_eq!(row(&analyzer, "after 3pm"), (Gt, Some(54_000), None, None));
}
