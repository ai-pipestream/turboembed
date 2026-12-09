//! Mixed business-day and clock range verification tests for `QueryAnalysisProfile`.

use turbo_analysis_layers::Date;
use turbo_query::{FilterKind, QueryAnalysisProfile};

#[test]
fn business_range_verification_is_isolated_across_calls_and_threads() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 17).unwrap());
    let long = format!("past 2 business days and {}1 hour; allow 1 hour", " ".repeat(150));
    let cases = [
        ("next 2 business days and 1 hour", None),
        ("allow 1 hour", Some(("1 hour", "PT1H"))),
        ("café: past 2 business days and 1 hour; meet at 3pm", Some(("3pm", "T15"))),
        ("next 2 business days", Some(("next 2 business days", "(2026-07-20,2026-07-22,P2BD)"))),
        (long.as_str(), Some(("1 hour", "PT1H"))),
    ];
    let check = |i: usize| {
        let (text, expected) = cases[i % cases.len()];
        let analysis = profile.analyze(text).unwrap();
        assert_eq!(analysis.filters.len(), usize::from(expected.is_some()), "{text}");
        if let Some((surface, value)) = expected {
            let filter = &analysis.filters[0];
            let start = text.rfind(surface).unwrap();
            assert_eq!(filter.span.range(), start..start + surface.len());
            assert_eq!(filter.surface, surface);
            assert!(matches!(&filter.kind, FilterKind::Temporal(t) if t.value_text == value));
        }
    };
    for i in 0..2 * cases.len() {
        check(i);
    }
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let barrier = &barrier;
            let check = &check;
            scope.spawn(move || {
                barrier.wait();
                for i in 0..4 * cases.len() {
                    check(i + worker);
                }
            });
        }
    });
}

#[test]
fn mixed_business_range_verification_preserves_grammar_context() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 17).unwrap());
    for (query, expected) in [
        ("will last 2 business days and 1 hour", Some("1 hour")),
        ("within the next 2 business days and 1 hour", None),
        ("within 2 business days and 1 hour", None),
        ("next2 business days and 1 hour", None),
        ("within2 business days and 1 hour", None),
        ("within 2 weekdays and 1 hour", None),
        ("next 1 weekday and 1 hour", None),
        ("next2weekdays and 1 hour", None),
        ("next 2business days and 1 hour", None),
        ("next 2working days and 1 hour; allow 1 hour", Some("1 hour")),
    ] {
        let analysis = profile.analyze(query).unwrap();
        assert_eq!(analysis.filters.len(), usize::from(expected.is_some()), "{query}");
        if let Some(surface) = expected {
            let filter = &analysis.filters[0];
            let start = query.rfind(surface).unwrap();
            assert_eq!(filter.span.range(), start..start + surface.len());
            assert_eq!(filter.surface, surface);
            // After a verb cue the grammar reads one mixed duration, not a
            // rejected range, and the query keeps the hour as a measure.
            let kept = match &filter.kind {
                FilterKind::Temporal(t) => t.value_text == "PT1H",
                FilterKind::Quantity(q) => {
                    query.starts_with("will last") && (q.decimal_text.as_str(), q.unit.as_str()) == ("1", "hour")
                }
                _ => false,
            };
            assert!(kept, "{query}: {:?}", filter.kind);
        }
    }
}
