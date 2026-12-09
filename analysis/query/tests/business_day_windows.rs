use turbo_analysis_layers::Origin;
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
        assert_eq!(temporal.origin, Origin::Relative);
        assert!(temporal.start_inclusive);
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}

#[test]
fn next_and_past_business_day_ranges_require_whole_counts() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    for query in ["next 1.5 business days", "past 1.5 business days"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|filter| matches!(&filter.payload,
                StructuredFilterPayload::Temporal(t) if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some())),
            "{query}: {:?}", plan.filters
        );
    }
    for (query, start, end) in [
        ("next 2 business days", "2026-07-20T00:00", "2026-07-22T00:00"),
        ("past 6 business days", "2026-07-09T00:00", "2026-07-17T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!((filter.surface.as_str(), filter.comparison), (query, QueryComparisonOp::Range));
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}

#[test]
fn within_clock_first_working_day_conjunctions_do_not_become_filters() {
    let reference = Date::new(2026, 7, 17).unwrap();
    for (language, mixed, control) in [
        ("en", "within one hour and two business days", "within 2 days and 1 hour"),
        ("nl", "binnen een uur en twee werkdagen", "binnen 2 dagen en 1 uur"),
        ("es", "dentro de una hora y un habil", "dentro de 2 días y 1 hora"),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(reference)
            .build()
            .unwrap();
        let plan = analyzer.analyze(mixed).unwrap();
        assert!(
            !plan.filters.iter().any(|filter| matches!(&filter.payload, StructuredFilterPayload::Temporal(_))),
            "{mixed}: {:?}",
            plan.filters
        );
        let plan = analyzer.analyze(control).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{control}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!((filter.surface.as_str(), filter.comparison), (control, QueryComparisonOp::Range));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse("2026-07-19T01:00").map(DateTime::local_seconds));
    }
}
