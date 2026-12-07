use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn a_shifted_calendar_date_covers_one_day() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let start = DateTime::parse("2026-07-28T00:00").unwrap().local_seconds();
    let end = DateTime::parse("2026-07-29T00:00").unwrap().local_seconds();
    for (query, comparison, lower, upper) in [
        ("2 weeks after today", QueryComparisonOp::Range, start, Some(end)),
        ("after 2 weeks from today", QueryComparisonOp::Gte, end, None),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds),
            (comparison, Some(lower), upper),
            "{query}"
        );
    }
}
