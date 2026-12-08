use turbo_analysis_layers::Origin;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// Both the two-letter and the three-letter code turn the Dutch grammar on.
#[test]
fn dutch_end_of_tomorrow_selects_its_last_second() {
    for lang in ["nl", "nld"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let start = DateTime::parse("2026-07-15T23:59:59").unwrap().local_seconds();
        for query in ["einde van morgen", "aan het einde van morgen"] {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(filter.surface, query);
            assert_eq!(filter.comparison, QueryComparisonOp::Range);
            assert_eq!(time.start_epoch_seconds, Some(start));
            assert_eq!(time.end_epoch_seconds, Some(start + 1));
            assert_eq!(time.duration_ms, Some(1_000));
        }
    }
}

#[test]
fn dutch_relative_expressions_keep_their_origin() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    // The markers are searched by bisection: a word out of byte order
    // (`vandaag` before `vanavond`) was read as absolute.
    let queries = [
        "nu",
        "vandaag",
        "vanavond",
        "vanmiddag",
        "overmorgen",
        "deze week",
        "de komende drie dagen",
        "afgelopen zondag",
        "vorig jaar",
    ];
    for query in queries {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(time.origin, Origin::Relative, "{query}");
    }
}
