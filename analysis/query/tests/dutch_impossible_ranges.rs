//! Dutch ranges with an impossible named endpoint (#4753). The
//! impossible endpoint, including its year, stays in free text and the
//! valid endpoint survives as a filter, on both public profiles, for
//! `van .. tot ..`, `tussen .. en ..` and `tot en met`, both endpoint
//! orders, and the clipped month-bound shapes (`31 april`). Leap-year
//! controls keep the whole range; bare impossible dates stay free.

use turbo_analysis_layers::{Date, DateTime, TimeKind};
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

fn dutch() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn dutch_profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn english() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn midnight(s: &str) -> Option<i64> {
    Some(DateTime::midnight(Date::parse(s).unwrap()).local_seconds())
}

/// The impossible endpoint and its year stay free; the valid day binds.
#[test]
fn impossible_endpoint_keeps_only_the_valid_day_in_both_profiles() {
    for (query, kept, free, start, end) in [
        ("van 29 februari 2027 tot 3 maart", "3 maart", "29 februari 2027", "2027-03-03", "2027-03-04"),
        ("tussen 29 februari 2027 en 3 maart", "3 maart", "tussen 29 februari 2027", "2027-03-03", "2027-03-04"),
        ("van 29 februari 2027 tot en met 3 maart", "3 maart", "29 februari 2027", "2027-03-03", "2027-03-04"),
        ("van 3 maart tot 29 februari 2027", "3 maart", "29 februari 2027", "2027-03-03", "2027-03-04"),
        ("tussen 3 maart en 29 februari 2027", "3 maart", "tussen 29 februari 2027", "2027-03-03", "2027-03-04"),
        ("van 30 februari 2027 tot 3 maart", "3 maart", "30 februari 2027", "2027-03-03", "2027-03-04"),
        ("van 29 februari 1900 tot 3 maart", "3 maart", "29 februari 1900", "2027-03-03", "2027-03-04"),
        ("van 29 februari 2027 tot 3 maart 2028", "3 maart 2028", "29 februari 2027", "2028-03-03", "2028-03-04"),
        ("van 29ste februari 2027 tot 3 maart", "3 maart", "29ste februari 2027", "2027-03-03", "2027-03-04"),
    ] {
        let plan = dutch().analyze(query).unwrap();
        let doc = dutch_profile().analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let [d] = doc.filters.as_slice() else { panic!("{query}: {:?}", doc.filters) };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(&query[f.span.range()], kept, "{query}");
        assert_eq!(f.surface, kept, "{query}");
        let FilterKind::Temporal(t) = &d.kind else { panic!("{query}: {d:?}") };
        let StructuredFilterPayload::Temporal(p) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(d.surface, kept, "{query}");
        assert_eq!(t.kind, TimeKind::Date, "{query}");
        for time in [p, t] {
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (midnight(start), midnight(end)), "{query}");
        }
        assert_eq!(plan.free_text, free, "{query}");
        assert_eq!(doc.free_text, free, "{query}");
    }
}

/// A range bound on an impossible month day alone is clipped: the month
/// and its year stay free and the valid day binds, like the February
/// reservation, on both profiles.
#[test]
fn impossible_month_bound_is_clipped_in_both_profiles() {
    for (query, kept, free, start, end) in [
        ("van 31 april 2026 tot 3 mei", "3 mei", "31 april 2026", "2027-05-03", "2027-05-04"),
        ("van 3 mei tot 31 april 2026", "3 mei", "31 april 2026", "2027-05-03", "2027-05-04"),
        ("van 5 mei tot 31ste april 2026", "5 mei", "31ste april 2026", "2027-05-05", "2027-05-06"),
        ("van 5 mei tot 31e april 2026", "5 mei", "31e april 2026", "2027-05-05", "2027-05-06"),
        ("tussen 5 mei en 31ste april 2026", "5 mei", "tussen 31ste april 2026", "2027-05-05", "2027-05-06"),
        ("tussen 31 april 2026 en 3 mei", "3 mei", "tussen 31 april 2026", "2027-05-03", "2027-05-04"),
        ("van 31ste april 2026 tot 3 mei", "3 mei", "31ste april 2026", "2027-05-03", "2027-05-04"),
        ("van 31 september 2026 tot 3 oktober", "3 oktober", "31 september 2026", "2026-10-03", "2026-10-04"),
    ] {
        let plan = dutch().analyze(query).unwrap();
        let doc = dutch_profile().analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let [d] = doc.filters.as_slice() else { panic!("{query}: {:?}", doc.filters) };
        assert_eq!(&query[f.span.range()], kept, "{query}");
        assert_eq!(f.surface, kept, "{query}");
        assert_eq!(d.surface, kept, "{query}");
        let FilterKind::Temporal(t) = &d.kind else { panic!("{query}: {d:?}") };
        let StructuredFilterPayload::Temporal(p) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(t.kind, TimeKind::Date, "{query}");
        for time in [p, t] {
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (midnight(start), midnight(end)), "{query}");
        }
        assert_eq!(plan.free_text, free, "{query}");
        assert_eq!(doc.free_text, free, "{query}");
    }
}

/// Leap and century controls keep the whole range; a bare February 29
/// resolves to the next leap day.
#[test]
fn valid_leap_endpoints_bind_the_whole_range() {
    for (query, start, end) in [
        ("van 29 februari 2028 tot 3 maart", "2028-02-29", "2028-03-04"),
        ("van 29 februari 2000 tot 3 maart", "2000-02-29", "2000-03-04"),
        ("van 29 februari tot 3 maart", "2028-02-29", "2028-03-04"),
    ] {
        let plan = dutch().analyze(query).unwrap();
        let doc = dutch_profile().analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let [d] = doc.filters.as_slice() else { panic!("{query}: {:?}", doc.filters) };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(&query[f.span.range()], query, "{query}");
        assert_eq!(d.surface, query, "{query}");
        let StructuredFilterPayload::Temporal(p) = &f.payload else { panic!("{query}: {f:?}") };
        let FilterKind::Temporal(t) = &d.kind else { panic!("{query}: {d:?}") };
        for time in [p, t] {
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (midnight(start), midnight(end)), "{query}");
        }
        assert_eq!(plan.free_text, "", "{query}");
        assert_eq!(doc.free_text, "", "{query}");
    }
}

/// Bare impossible named dates stay wholly free on both profiles; the
/// range guards change nothing away from a coordination.
#[test]
fn bare_impossible_dates_stay_free_text() {
    for query in ["29 februari 2027", "30 februari 2027", "31 april 2026", "31ste april 2026"] {
        let plan = dutch().analyze(query).unwrap();
        let doc = dutch_profile().analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert!(doc.filters.is_empty(), "{query}: {:?}", doc.filters);
        assert_eq!(plan.free_text, query, "{query}");
        assert_eq!(doc.free_text, query, "{query}");
    }
}

/// The English twin of the reported shape keeps its #4711 reading:
/// only the valid endpoint binds.
#[test]
fn english_twin_keeps_only_the_valid_endpoint() {
    for (surfaces, got_free) in
        [english_surfaces("between Feb 29 2027 and Mar 3"), english_surfaces("between Feb 30 and Mar 3")]
    {
        assert_eq!(surfaces, ["Mar 3".to_owned()]);
        assert!(got_free.contains("Feb"), "{got_free}");
    }
}

fn english_surfaces(query: &str) -> (Vec<String>, String) {
    let plan = english().analyze(query).unwrap();
    (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text)
}
