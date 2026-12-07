use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn end_of_tomorrow_covers_its_final_second() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze("end of tomorrow").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    let start = DateTime::parse("2026-07-15T23:59:59").unwrap().local_seconds();
    assert_eq!(filter.comparison, QueryComparisonOp::Range);
    assert_eq!(temporal.start_epoch_seconds, Some(start));
    assert_eq!(temporal.end_epoch_seconds, Some(start + 1));
    assert_eq!(temporal.duration_ms, Some(1_000));
}
