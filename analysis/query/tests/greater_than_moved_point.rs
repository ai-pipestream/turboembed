//! `greater than` and `higher than` before a point moved by a duration
//! bound the distance moved, as `more than` does there: `greater than 3
//! days ago` is before the day three days back. Before a point no
//! duration moved only `greater than` still compares the point
//! (`greater than 2016` is after that year), as the `>` sign does in
//! both places; `higher than` does not compare an unmoved point.

use turbo_analysis_layers::{Relation, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The one temporal filter of a query: its surface, value span,
/// comparison, kind, relation, bounds with their inclusivity, and the
/// free text left over.
#[derive(Debug, PartialEq)]
struct Row {
    surface: String,
    value: String,
    op: QueryComparisonOp,
    kind: TimeKind,
    relation: Relation,
    start: (Option<i64>, bool),
    end: (Option<i64>, bool),
    free: String,
}

fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    Row {
        surface: filter.surface.clone(),
        value: query[filter.value_span.range()].to_owned(),
        op: filter.comparison,
        kind: t.kind,
        relation: t.modifier.relation,
        start: (t.start_epoch_seconds, t.start_inclusive),
        end: (t.end_epoch_seconds, t.end_inclusive),
        free: plan.free_text,
    }
}

/// Each query reads exactly as its `more than` form does, in both
/// default profiles, with only the head word in the surface and value
/// span changed.
fn same_as(pairs: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for &(query, more) in pairs {
            let got = row(language, query);
            let mut want = row(language, more);
            assert_eq!(want.surface, more, "{language} {more}: the reference reading is one whole mention");
            assert_eq!(want.free, "", "{language} {more}: the reference reading leaves no free text");
            let head = &more[..more.to_lowercase().find(" than").unwrap()];
            let ours = &query[..query.to_lowercase().find(" than").unwrap()];
            want.surface = query.to_owned();
            want.value = want.value.replacen(head, ours, 1);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn greater_and_higher_than_bound_a_point_moved_into_the_past_as_more_than_does() {
    same_as(&[
        ("greater than 3 days ago", "more than 3 days ago"),
        ("higher than 3 days ago", "more than 3 days ago"),
        ("Greater Than 3 Days Ago", "More Than 3 Days Ago"),
        ("greater than 3 hours ago", "more than 3 hours ago"),
        ("greater than 2 weeks ago", "more than 2 weeks ago"),
        ("higher than three days ago", "more than three days ago"),
        ("greater than 2 weeks before christmas", "more than 2 weeks before christmas"),
        ("higher than 3 days before christmas", "more than 3 days before christmas"),
        ("no greater than 3 days ago", "no more than 3 days ago"),
        ("not greater than 3 days ago", "not more than 3 days ago"),
        ("no higher than 3 days ago", "no more than 3 days ago"),
        ("not higher than 3 days ago", "not more than 3 days ago"),
    ]);
}

#[test]
fn greater_and_higher_than_bound_a_point_moved_into_the_future_as_more_than_does() {
    same_as(&[
        ("greater than 3 days after christmas", "more than 3 days after christmas"),
        ("higher than 3 days after christmas", "more than 3 days after christmas"),
    ]);
}

#[test]
fn greater_than_three_days_ago_is_before_that_day() {
    for language in ["en", "es"] {
        let got = row(language, "greater than 3 days ago");
        assert_eq!(
            (got.op, got.relation, got.start, got.end, got.value.as_str()),
            (QueryComparisonOp::Lt, Relation::Before, (None, true), (Some(local("2026-07-11T00:00")), false), "3 days"),
            "{language}"
        );
    }
}

/// A point no duration moved, and the `>` / `<` signs before a moved
/// point, still compare the point itself.
#[test]
fn a_point_no_duration_moved_and_the_signs_still_compare_the_point() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    for language in ["en", "es"] {
        for (query, op, start, end) in [
            ("greater than 2016", Gte, Some(local("2017-01-01T00:00")), None),
            // A clock alone is seconds into the day.
            ("greater than 3pm", Gt, Some(15 * 3_600), None),
            ("greater than yesterday", Gte, Some(local("2026-07-14T00:00")), None),
            ("> 3 days ago", Gte, Some(local("2026-07-12T00:00")), None),
            ("< 3 days ago", Lt, None, Some(local("2026-07-11T00:00"))),
            ("later than 3 days ago", Gte, Some(local("2026-07-12T00:00")), None),
        ] {
            let got = row(language, query);
            assert_eq!(
                (got.surface.as_str(), got.op, got.start.0, got.end.0),
                (query, op, start, end),
                "{language} {query}"
            );
        }
    }
}

/// `year greater than` reads a moved point the same way, and its field
/// word stays free text.
#[test]
fn year_greater_than_a_moved_point_bounds_the_distance() {
    for language in ["en", "es"] {
        let got = row(language, "year greater than 3 years ago");
        assert_eq!(
            (got.surface.as_str(), got.op, got.start.0, got.end.0, got.free.as_str()),
            ("greater than 3 years ago", QueryComparisonOp::Lt, None, Some(local("2023-07-14T00:00")), "year"),
            "{language}"
        );
        let point = row(language, "year greater than 2016");
        assert_eq!(
            (point.surface.as_str(), point.op, point.start.0),
            ("year greater than 2016", QueryComparisonOp::Gte, Some(local("2017-01-01T00:00"))),
            "{language}"
        );
    }
}
