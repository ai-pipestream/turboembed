//! A paragraph break (blank line or U+2029) ends a business-day range so a
//! following duration stays its own filter instead of forming a rejected mixed
//! business-day and clock range.

use turbo_analysis_layers::{Date, TimeKind};
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

fn ref_date() -> Date {
    Date::new(2026, 7, 17).unwrap()
}

fn one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(ref_date()).build().unwrap()
}

fn profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::with_reference_date(ref_date())
}

fn one_pass_temporal_summary(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, String)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query:?}");
            match &f.payload {
                StructuredFilterPayload::Temporal(t) => (f.surface.clone(), f.comparison, t.value_text.clone()),
                other => panic!("expected temporal filter for {query:?}, got {other:?}"),
            }
        })
        .collect()
}

#[test]
fn paragraph_break_keeps_business_day_range_and_following_duration() {
    use QueryComparisonOp::{Eq, Range};

    let analyzer = one_pass();
    let p = profile();

    for (query, first_surface, first_timex) in [
        ("next 2 business days\r\n\r\n1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days\n\n1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days\n  \n1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days\r\n\t\r\n1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days\u{2029}1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days\r\n\r\nand 1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("within 2 business days\r\n\r\n1 hour", "within 2 business days", "(2026-07-17,2026-07-21,P2BD)"),
        (
            "within the next 2 business days\n\n1 hour",
            "within the next 2 business days",
            "(2026-07-17,2026-07-21,P2BD)",
        ),
        ("next 2 days\r\n\r\n1 hour", "next 2 days", "(2026-07-18,2026-07-20,P2D)"),
        ("next 2 business days. 1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 business days; allow 1 hour", "next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
    ] {
        let want =
            vec![(first_surface.to_owned(), Range, first_timex.to_owned()), ("1 hour".into(), Eq, "PT1H".into())];
        assert_eq!(one_pass_temporal_summary(&analyzer, query), want, "one_pass {query:?}");

        let analysis = p.analyze(query).unwrap();
        let got_profile: Vec<_> = analysis
            .filters
            .iter()
            .map(|f| match &f.kind {
                FilterKind::Temporal(t) => (f.surface.clone(), t.kind, t.value_text.clone()),
                other => panic!("expected temporal filter in profile for {query:?}, got {other:?}"),
            })
            .collect();
        assert_eq!(
            got_profile,
            vec![
                (first_surface.to_owned(), TimeKind::DateRange, first_timex.to_owned()),
                ("1 hour".into(), TimeKind::Duration, "PT1H".into()),
            ],
            "profile {query:?}"
        );
    }
}

#[test]
fn single_line_wrap_keeps_mixed_range_behavior() {
    let analyzer = one_pass();
    for query in ["next 2 business days and 1 hour", "next 2 business days\n1 hour", "next 2 business days\r\n1 hour"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query:?}: {:?}", plan.filters);
    }

    let plan = analyzer.analyze("next 2 days\n1 hour").unwrap();
    assert_eq!(plan.filters.len(), 1);
    assert_eq!(plan.filters[0].surface, "next 2 days\n1 hour");
}
