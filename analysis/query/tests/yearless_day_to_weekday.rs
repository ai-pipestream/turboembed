//! A range from a day with no year to a bare weekday takes the reading
//! of the day nearer to that weekday (#3806). A day still to come ends
//! on the weekday of its own week; a day already past keeps the coming
//! weekday.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The one temporal filter of `query`, read on Tuesday 2026-07-14, must
/// cover the whole query as a range from `start` up to `end`.
fn assert_range(query: &str, start: &str, end: &str) {
    assert_range_in("en", query, start, end);
}

fn assert_range_in(language: &str, query: &str, start: &str, end: &str) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(plan.filters.len(), 1, "{query}: {:?}", plan.filters);
    let filter = &plan.filters[0];
    assert_eq!(filter.surface, query);
    assert_eq!(filter.comparison, QueryComparisonOp::Range, "{query}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(local(start)), Some(local(end))), "{query}");
}

#[test]
fn a_coming_day_ends_on_the_weekday_of_its_own_week() {
    for query in ["from July 20 until Friday", "from July 20 to Friday", "between July 20 and Friday"] {
        assert_range(query, "2026-07-20T00:00", "2026-07-25T00:00");
    }
    assert_range("from July 20 until Sunday", "2026-07-20T00:00", "2026-07-27T00:00");
}

#[test]
fn a_weekday_before_the_day_is_the_one_after_it() {
    // July 23 is a Thursday, so its Monday is the 27th.
    assert_range("from July 23 until Monday", "2026-07-23T00:00", "2026-07-28T00:00");
}

#[test]
fn a_day_already_past_keeps_the_coming_weekday() {
    assert_range("from July 1 until Friday", "2026-07-01T00:00", "2026-07-18T00:00");
    assert_range("from July 13 until Friday", "2026-07-13T00:00", "2026-07-18T00:00");
}

#[test]
fn two_dated_ends_and_a_relative_start_are_unchanged() {
    assert_range("from July 20 until July 24", "2026-07-20T00:00", "2026-07-25T00:00");
    assert_range("from next Monday until Friday", "2026-07-20T00:00", "2026-07-25T00:00");
}

#[test]
fn spanish_joins_a_dated_start_and_a_weekday_end() {
    for query in
        ["desde el 20 de julio hasta el viernes", "del 20 de julio al viernes", "entre el 20 de julio y el viernes"]
    {
        assert_range_in("es", query, "2026-07-20T00:00", "2026-07-25T00:00");
    }
    assert_range_in("es", "desde el 1 de julio hasta el viernes", "2026-07-01T00:00", "2026-07-18T00:00");
}

#[test]
fn dutch_joins_a_dated_start_and_a_weekday_end() {
    for query in ["van 20 juli tot vrijdag", "van 20 juli tot en met vrijdag", "20 juli tot vrijdag"] {
        assert_range_in("nl", query, "2026-07-20T00:00", "2026-07-25T00:00");
    }
    assert_range_in("nl", "van 1 juli tot vrijdag", "2026-07-01T00:00", "2026-07-18T00:00");
    // A day of an open year still does not run to a bare year.
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze("18 nov-2014").unwrap();
    let StructuredFilterPayload::Temporal(t) = &plan.filters[0].payload else { panic!("{:?}", plan.filters) };
    assert_eq!(t.start_epoch_seconds, Some(local("2014-11-18T00:00")));
    assert_eq!(t.end_epoch_seconds, Some(local("2014-11-19T00:00")));
}
