//! `after` before a named portion of a period (#3406, #3411). The start of
//! a period is an instant, which `after` leaves out (`gt`). Its middle and
//! its end are periods of their own: `after` is bound at their exclusive
//! end and takes that instant in (`gte`).

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TimeGrain};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, TimeGrain);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison and bounds of the query's one temporal filter, read on
/// Tuesday 2026-07-14.
fn row(query: &str) -> Row {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(filter.surface, query, "{query}");
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.grain)
}

/// The start of a day, week, month or year is the instant the period
/// begins at, in every wording of the portion and of the period.
#[test]
fn after_the_start_of_a_period_is_strict() {
    for (query, start, grain) in [
        ("after the start of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after the start of today", "2026-07-14T00:00", TimeGrain::Day),
        ("after the start of the day", "2026-07-14T00:00", TimeGrain::Day),
        ("after the beginning of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after early tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("> the start of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after the start of the week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the start of this week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the beginning of the week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the start of next week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the start of the month", "2026-07-01T00:00", TimeGrain::Month),
        ("after the start of july", "2026-07-01T00:00", TimeGrain::Month),
        ("after early july", "2026-07-01T00:00", TimeGrain::Month),
        ("after the start of next month", "2026-08-01T00:00", TimeGrain::Month),
        ("after the start of the year", "2026-01-01T00:00", TimeGrain::Year),
        ("after the start of 2026", "2026-01-01T00:00", TimeGrain::Year),
        ("after the beginning of 2026", "2026-01-01T00:00", TimeGrain::Year),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gt, Some(local(start)), None, grain), "{query}");
    }
}

/// The middle of a period is a period: alone it is a range, and `after`
/// it is from the end of that range on.
#[test]
fn after_the_middle_of_a_period_includes_the_end_of_the_middle() {
    for (after, middle, middle_start, middle_end, grain) in [
        (
            "after the middle of tomorrow",
            "the middle of tomorrow",
            "2026-07-15T10:00",
            "2026-07-15T14:00",
            TimeGrain::Day,
        ),
        ("after mid tomorrow", "mid tomorrow", "2026-07-15T10:00", "2026-07-15T14:00", TimeGrain::Day),
        ("after the middle of today", "the middle of today", "2026-07-14T10:00", "2026-07-14T14:00", TimeGrain::Day),
        ("> the middle of tomorrow", "the middle of tomorrow", "2026-07-15T10:00", "2026-07-15T14:00", TimeGrain::Day),
        (
            "after the middle of the week",
            "the middle of the week",
            "2026-07-14T00:00",
            "2026-07-17T00:00",
            TimeGrain::Week,
        ),
        (
            "after the middle of this week",
            "the middle of this week",
            "2026-07-14T00:00",
            "2026-07-17T00:00",
            TimeGrain::Week,
        ),
        (
            "after the middle of the month",
            "the middle of the month",
            "2026-07-10T00:00",
            "2026-07-21T00:00",
            TimeGrain::Month,
        ),
        ("after the middle of july", "the middle of july", "2026-07-10T00:00", "2026-07-21T00:00", TimeGrain::Month),
        ("after mid july", "mid july", "2026-07-10T00:00", "2026-07-21T00:00", TimeGrain::Month),
        (
            "after the middle of the year",
            "the middle of the year",
            "2026-05-01T00:00",
            "2026-09-01T00:00",
            TimeGrain::Year,
        ),
        ("after the middle of 2026", "the middle of 2026", "2026-05-01T00:00", "2026-09-01T00:00", TimeGrain::Year),
        ("after mid 2026", "mid 2026", "2026-05-01T00:00", "2026-09-01T00:00", TimeGrain::Year),
    ] {
        let end = Some(local(middle_end));
        assert_eq!(row(middle), (QueryComparisonOp::Range, Some(local(middle_start)), end, grain), "{middle}");
        assert_eq!(row(after), (QueryComparisonOp::Gte, end, None, grain), "{after}");
    }
}

/// The end of a week, month or year is `gte` at the next period's first
/// instant, whether the grammar names the period (`this week`, `july`,
/// `2026`) or the article does (`the week`). #3325 pinned `gt` here and
/// #3315 made it `gte`; the pair test in `end_of_day_bound.rs` holds the
/// two wordings together without naming the comparison.
#[test]
fn after_the_end_of_a_week_month_or_year_includes_the_next_period() {
    for (query, next, grain) in [
        ("after the end of the week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the end of this week", "2026-07-20T00:00", TimeGrain::Week),
        ("after end of week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the end of next week", "2026-07-27T00:00", TimeGrain::Week),
        ("after the end of the month", "2026-08-01T00:00", TimeGrain::Month),
        ("after the end of july", "2026-08-01T00:00", TimeGrain::Month),
        ("after late july", "2026-08-01T00:00", TimeGrain::Month),
        ("after the end of last month", "2026-07-01T00:00", TimeGrain::Month),
        ("after the end of the year", "2027-01-01T00:00", TimeGrain::Year),
        ("after the end of 2026", "2027-01-01T00:00", TimeGrain::Year),
        ("after end of year", "2027-01-01T00:00", TimeGrain::Year),
        ("after the end of next year", "2028-01-01T00:00", TimeGrain::Year),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gte, Some(local(next)), None, grain), "{query}");
    }
}
