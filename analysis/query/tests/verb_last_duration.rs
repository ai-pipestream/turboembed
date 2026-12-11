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
    let start = query.find(filter.surface.as_str()).unwrap();
    assert_eq!(filter.span.range(), start..start + filter.surface.len(), "{query:?}");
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
        ("will last a week", "a week", "P1W"),
        ("Won't last 2 days", "2 days", "P2D"),
        ("t last 2 hours", "2 hours", "PT2H"),
        ("can't last 2 hours", "2 hours", "PT2H"),
        ("can\u{2018}t last 2 hours", "2 hours", "PT2H"),
        ("can\u{2019}t last 2 hours", "2 hours", "PT2H"),
        ("can\u{FF07}t last 2 hours", "2 hours", "PT2H"),
        // One UAX #29 token whose last lexer word is a cue.
        ("x.t last 2 hours", "2 hours", "PT2H"),
        ("can\u{B7}t last 2 hours", "2 hours", "PT2H"),
        ("re:it last 2 hours", "2 hours", "PT2H"),
        ("foo_will last 2 hours", "2 hours", "PT2H"),
        ("wouldn't last 2 hours", "2 hours", "PT2H"),
        ("didn't last 2 hours", "2 hours", "PT2H"),
        ("doesn't last 2 hours", "2 hours", "PT2H"),
        ("don't last 2 hours", "2 hours", "PT2H"),
        ("would last 2 hours", "2 hours", "PT2H"),
        ("should last 2 hours", "2 hours", "PT2H"),
        ("shall last 2 hours", "2 hours", "PT2H"),
        ("can last 2 hours", "2 hours", "PT2H"),
        ("might last 2 hours", "2 hours", "PT2H"),
        ("must last 2 hours", "2 hours", "PT2H"),
        ("will not last 2 hours", "2 hours", "PT2H"),
        ("did not last 2 hours", "2 hours", "PT2H"),
        ("do not last 2 hours", "2 hours", "PT2H"),
        ("it last 2 hours", "2 hours", "PT2H"),
        ("they last 2 hours", "2 hours", "PT2H"),
        ("which last 2 hours", "2 hours", "PT2H"),
        ("reports that last 2 days", "2 days", "P2D"),
        ("WILL LAST 2 HOURS", "2 HOURS", "PT2H"),
        ("will\nlast 2 hours", "2 hours", "PT2H"),
        ("will  last 2 hours", "2 hours", "PT2H"),
        ("will\tlast 2 hours", "2 hours", "PT2H"),
        ("will\n\nlast 2 hours", "2 hours", "PT2H"),
        ("won't last 2 business days and 1 hour", "2 business days and 1 hour", "P2BDT1H"),
        ("will last 2 business days and 30 minutes", "2 business days and 30 minutes", "P2BDT30M"),
        ("will last 2 hours and then stop", "2 hours", "PT2H"),
        // `to` is a verb cue, so the grammar drops the past-range reading.
        ("next to last 2 days", "2 days", "P2D"),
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
    use TimeKind::{Date, DateRange, DateTimeRange};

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
        ("will really last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        (
            "will not really last 2 hours",
            "last 2 hours",
            DateTimeRange,
            "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)",
        ),
        ("the meeting last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("meetings last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("budget last 2 days", "last 2 days", DateRange, "(2026-07-15,2026-07-17,P2D)"),
        ("cannot last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("it'll last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("they'll last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        // U+02BC is a letter, so the lexer does not leave the word `t`.
        (
            "shouldn\u{02BC}t last 2 hours",
            "last 2 hours",
            DateTimeRange,
            "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)",
        ),
        ("will last week", "last week", DateRange, "2026-W28"),
        ("will last night", "last night", DateTimeRange, "2026-07-16TNI"),
        ("will last Friday", "last Friday", Date, "2026-07-10"),
        ("will last year", "last year", DateRange, "2025"),
        ("that last week", "last week", DateRange, "2026-W28"),
        ("go to last Friday", "last Friday", Date, "2026-07-10"),
        // In a query a bare `do`, `does` or `did` is the main verb or opens
        // a question about a past range, and a bare `not` negates one.
        ("what did we do last 2 weeks", "last 2 weeks", DateRange, "(2026-07-03,2026-07-17,P2W)"),
        ("things to do last 3 days of trip", "last 3 days", DateRange, "(2026-07-14,2026-07-17,P3D)"),
        ("did last 2 weeks revenue beat forecast", "last 2 weeks", DateRange, "(2026-07-03,2026-07-17,P2W)"),
        ("do last 2 days logs show errors", "last 2 days", DateRange, "(2026-07-15,2026-07-17,P2D)"),
        ("does last 3 months data include returns", "last 3 months", DateRange, "(2026-04-17,2026-07-17,P3M)"),
        ("did last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("do last 2 hours", "last 2 hours", DateTimeRange, "(2026-07-16T22:00:00,2026-07-17T00:00:00,PT2H)"),
        ("not last 2 days", "last 2 days", DateRange, "(2026-07-15,2026-07-17,P2D)"),
        ("errors not last 2 days", "last 2 days", DateRange, "(2026-07-15,2026-07-17,P2D)"),
    ] {
        assert_eq!(one_pass_row(&analyzer, query), (surface.to_owned(), Range, kind, timex.to_owned()), "{query:?}");
    }
}

#[test]
fn verb_last_keeps_a_following_clause() {
    use QueryComparisonOp::{Eq, Lt, Range};
    use TimeKind::{Date, DateRange, Duration};

    let analyzer = one_pass();
    let rows = [
        (
            "will last 2 hours before Friday",
            vec![("2 hours", Eq, Duration, "PT2H"), ("before Friday", Lt, DateRange, "XXXX-WXX-5")],
        ),
        (
            "the job will last 2 days and 1 hour if approved tomorrow",
            vec![("2 days and 1 hour", Eq, Duration, "P2DT1H"), ("tomorrow", Range, Date, "2026-07-18")],
        ),
        (
            "last week will last 2 hours",
            vec![("last week", Range, DateRange, "2026-W28"), ("2 hours", Eq, Duration, "PT2H")],
        ),
    ];
    for (query, expected) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
                let start = query.find(f.surface.as_str()).unwrap();
                assert_eq!(f.span.range(), start..start + f.surface.len(), "{query:?}");
                assert_eq!(&query[f.span.range()], f.surface.as_str());
                (f.surface.as_str(), f.comparison, t.kind, t.value_text.as_str())
            })
            .collect();
        assert_eq!(got, expected, "{query:?}");
    }
}

/// `may` is a verb cue, so the amount is a duration. Another time layer may
/// also emit the month; this check locks only the duration span.
#[test]
fn may_verb_cue_yields_the_two_day_duration() {
    let analyzer = one_pass();
    let query = "may last 2 days";
    let plan = analyzer.analyze(query).unwrap();
    let durations: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            (t.kind == TimeKind::Duration).then_some((f.surface.as_str(), f.span.range(), t.value_text.as_str()))
        })
        .collect();
    let start = query.find("2 days").unwrap();
    assert_eq!(durations, vec![("2 days", start..start + "2 days".len(), "P2D")]);
}
