use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn business_day_windows_become_full_temporal_filters() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 15).unwrap()).build().unwrap();
    for (query, start, end) in [
        ("within 3 business days", "2026-07-15T00:00", "2026-07-18T00:00"),
        ("reports due within 3 working days", "2026-07-15T00:00", "2026-07-18T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        let phrase = &query[query.find("within").unwrap()..];
        assert_eq!((filter.surface.as_str(), filter.comparison), (phrase, QueryComparisonOp::Range));
        assert!(temporal.start_inclusive);
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}
