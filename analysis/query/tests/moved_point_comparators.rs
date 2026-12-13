//! A comparator head before a moved point bounds the distance moved, as
//! `more than 3 days ago` does: `at most 3 days ago` is on or after the
//! day three days back, `over 3 days after christmas` is after the day
//! three days past it. The head reads the same in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>, String);

/// The one temporal filter of `query` and the free text left over.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    (
        filter.surface.clone(),
        query[filter.value_span.range()].to_owned(),
        filter.comparison,
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        plan.free_text,
    )
}

/// Each query, its value span, and the bound it reads, in both profiles.
fn check(rows: &[(&str, &str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for &(query, value, op, start, end) in rows {
            let want = (query.to_owned(), value.to_owned(), op, start.map(local), end.map(local), String::new());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_comparator_head_bounds_a_point_moved_into_the_past() {
    use QueryComparisonOp::{Gte, Lt};
    let back3 = Some("2026-07-11T00:00");
    let after_back3 = Some("2026-07-12T00:00");
    check(&[
        // The reading these follow.
        ("more than 3 days ago", "3 days", Lt, None, back3),
        ("less than 3 days ago", "3 days", Gte, back3, None),
        // At most three days back is that day or later.
        ("at most 3 days ago", "3 days", Gte, back3, None),
        ("up to 3 days ago", "3 days", Gte, back3, None),
        ("max 3 days ago", "3 days", Gte, back3, None),
        // Over three days back is before that day.
        ("over 3 days ago", "3 days", Lt, None, back3),
        // At least three days back is that day or earlier.
        ("at least 3 days ago", "3 days", Lt, None, after_back3),
    ]);
}

#[test]
fn a_comparator_head_bounds_a_point_moved_into_the_future() {
    use QueryComparisonOp::{Gte, Lt};
    check(&[
        // The reading these follow.
        ("more than 3 days after christmas", "more than 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
        // Over three days on is after the day it lands on.
        ("over 3 days after christmas", "over 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
        // At least three days on is that day or later.
        ("at least 3 days after christmas", "at least 3 days after christmas", Gte, Some("2026-12-28T00:00"), None),
        ("al menos 3 días después de hoy", "al menos 3 días después de hoy", Gte, Some("2026-07-17T00:00"), None),
        // At most two weeks on is that day or earlier.
        ("at most 2 weeks from today", "at most 2 weeks from today", Lt, None, Some("2026-07-29T00:00")),
    ]);
}
