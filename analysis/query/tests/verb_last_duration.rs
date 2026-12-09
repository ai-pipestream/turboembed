//! Verb cues before `last` (`will last 2 days and 1 hour`, `shouldn't last 2
//! hours`) keep `last` as a verb so the query yields a duration instead of a
//! past range.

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

fn one_pass_row(analyzer: &OnePassQueryAnalyzer, query: &str) -> (String, QueryComparisonOp, TimeKind, String) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query:?}: {filter:?}") };
    (filter.surface.clone(), filter.comparison, t.kind, t.value_text.clone())
}

#[test]
fn verb_cue_before_last_yields_duration_not_past_range() {
    use QueryComparisonOp::Eq;
    use TimeKind::Duration;

    let analyzer = one_pass();
    let p = profile();

    for (query, surface, timex) in [
        ("will last 2 days and 1 hour", "2 days and 1 hour", "P2DT1H"),
        ("will last 2 hours", "2 hours", "PT2H"),
        ("will last 2 business days", "2 business days", "P2BD"),
        ("will last 2 business days and 1 hour", "2 business days and 1 hour", "P2BDT1H"),
        ("it lasts 2 business days and 1 hour", "2 business days and 1 hour", "P2BDT1H"),
        ("shouldn't last 2 hours", "2 hours", "PT2H"),
        ("won't last 2 days", "2 days", "P2D"),
        ("could last 30 minutes", "30 minutes", "PT30M"),
        ("to last 2 hours", "2 hours", "PT2H"),
        ("does not last 2 hours", "2 hours", "PT2H"),
        ("meetings will last 2 hours", "2 hours", "PT2H"),
        ("will last an hour", "an hour", "PT1H"),
    ] {
        assert_eq!(
            one_pass_row(&analyzer, query),
            (surface.to_owned(), Eq, Duration, timex.to_owned()),
            "one_pass {query:?}"
        );

        let analysis = p.analyze(query).unwrap();
        let temporals: Vec<_> = analysis.temporal_filters().collect();
        assert_eq!(temporals.len(), 1, "profile {query:?}: {:?}", analysis.filters);
        assert_eq!(analysis.filters.len(), 1, "profile {query:?}: {:?}", analysis.filters);
        let (filter, t) = temporals[0];
        assert_eq!((filter.surface.as_str(), t.kind, t.value_text.as_str()), (surface, Duration, timex), "{query:?}");
        assert!(matches!(filter.kind, FilterKind::Temporal(_)));
    }
}

#[test]
fn non_verb_last_keeps_past_range_reading() {
    use QueryComparisonOp::Range;
    use TimeKind::{DateRange, DateTimeRange};

    let analyzer = one_pass();
    for (query, surface, kind, timex) in [
        (
            "last 2 days and 1 hour",
            "last 2 days and 1 hour",
            DateTimeRange,
            "(2026-07-14T23:00:00,2026-07-17T00:00:00,P2DT1H)",
        ),
        ("last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("last 2 business days", "last 2 business days", DateRange, "(2026-07-15,2026-07-17,P2BD)"),
        ("events in the last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("will. last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
    ] {
        assert_eq!(one_pass_row(&analyzer, query), (surface.to_owned(), Range, kind, timex.to_owned()), "{query:?}");
    }
}
