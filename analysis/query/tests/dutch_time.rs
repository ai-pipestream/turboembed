use turbo_analysis_layers::Origin;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn dutch_end_of_tomorrow_selects_its_last_second() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let start = DateTime::parse("2026-07-15T23:59:59").unwrap().local_seconds();
    for query in ["einde van morgen", "aan het einde van morgen"] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(filter.comparison, QueryComparisonOp::Range);
        assert_eq!(time.start_epoch_seconds, Some(start));
        assert_eq!(time.end_epoch_seconds, Some(start + 1));
        assert_eq!(time.duration_ms, Some(1_000));
    }
}

#[test]
fn dutch_relative_expressions_keep_their_origin() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in ["nu", "deze week", "de komende drie dagen", "afgelopen zondag", "vorig jaar"] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(time.origin, Origin::Relative, "{query}");
    }
}
