use turbo_analysis_layers::Relation;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn clock_or_earlier_includes_the_named_instant() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, bound) in [("3pm or earlier", 54_000), ("3:30pm or earlier", 55_800)] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.comparison,
                time.start_epoch_seconds,
                time.end_epoch_seconds,
                time.modifier.relation
            ),
            (query, QueryComparisonOp::Lte, None, Some(bound), Relation::Until),
        );
    }
}
