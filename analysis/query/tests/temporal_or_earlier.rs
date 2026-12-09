use turbo_analysis_layers::Relation;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn clock_or_earlier_includes_the_named_instant() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, bound) in [("3pm or earlier", 54_000), ("3:30pm or earlier", 55_800), ("12am or earlier", 0)] {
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

#[test]
fn clock_suffix_preserves_the_datetime() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let plan = analyzer.analyze("today at 3pm or earlier").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, "today at 3pm or earlier");
    assert_eq!(filter.comparison, QueryComparisonOp::Lte);
    assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (None, Some(1_784_041_200)));
}

#[test]
fn clock_suffix_checks_the_original_clause_boundary() {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    let plan = analyzer.analyze("3pm or earlier appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "3pm");
    assert_eq!(filter.comparison, QueryComparisonOp::Range);

    let plan = analyzer.analyze("3pm or earlier; appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "3pm or earlier");
    assert_eq!(filter.comparison, QueryComparisonOp::Lte);
}

#[test]
fn a_bare_hour_requires_the_clock_cue() {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    let plan = analyzer.analyze("at 6 or earlier").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, "at 6 or earlier");
    assert_eq!(filter.comparison, QueryComparisonOp::Lte);
    assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (None, Some(21_600)));

    let plan = analyzer.analyze("6 or earlier").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))));
}

#[test]
fn a_bare_hour_or_later_mirrors_or_earlier() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for query in ["at 6 or later", "at six or later"] {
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
            (query, QueryComparisonOp::Gte, Some(21_600), None, Relation::Since),
        );
    }

    let plan = analyzer.analyze("6 or later").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))));

    let plan = analyzer.analyze("at 6 or later appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "6");
    assert_eq!(filter.comparison, QueryComparisonOp::Range);

    let plan = analyzer.analyze("at 6 or later; appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "at 6 or later");
    assert_eq!(filter.comparison, QueryComparisonOp::Gte);

    let plan = analyzer.analyze("at 6 or later today").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    assert_eq!(surfaces, [("6", QueryComparisonOp::Range), ("later today", QueryComparisonOp::Range)]);
}

#[test]
fn now_or_earlier_mirrors_now_or_later() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let row = |query: &str| {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        let surface = filter.surface.clone();
        (surface, filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds, time.modifier.relation)
    };
    let (_, _, now, _, _) = row("now or later");
    assert!(now.is_some());
    assert_eq!(row("now or later"), ("now or later".to_owned(), QueryComparisonOp::Gte, now, None, Relation::Since));
    assert_eq!(
        row("now or earlier"),
        ("now or earlier".to_owned(), QueryComparisonOp::Lte, None, now, Relation::Until),
    );
}

#[test]
fn bare_clock_suffix_checks_the_original_clause_boundary() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (clock, plain, start, end) in [
        ("today at 6", "today at 6", 1_784_008_800, 1_784_012_400),
        ("at six thirty", "six thirty", 23_400, 23_460),
        ("at 6.30", "at 6.30", 23_400, 23_460),
    ] {
        let bound = format!("{clock} or later");
        for (query, surface, op, expected_end) in [
            (format!("{bound} appointments"), plain, QueryComparisonOp::Range, Some(end)),
            (format!("{bound}; appointments"), bound.as_str(), QueryComparisonOp::Gte, None),
        ] {
            let plan = analyzer.analyze(&query).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(
                (filter.surface.as_str(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
                (surface, op, Some(start), expected_end),
                "{query}",
            );
            assert!(time.start_inclusive, "{query}");
        }
    }
}
