use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn hs_counts_hours_like_the_other_abbreviations() {
    let analyzer = analyzer();
    for (query, surface, hours, free) in [
        ("las 15 hs", "15 hs", 15, ""),
        ("15 hs", "15 hs", 15, ""),
        ("15hs", "15hs", 15, ""),
        ("15 HS", "15 HS", 15, ""),
        ("tres hs", "tres hs", 3, ""),
        ("una hs", "una hs", 1, ""),
        ("dura 3 hs", "3 hs", 3, "dura"),
        // Controls: the letter and the longer abbreviation keep their reading.
        ("las 15 h", "15 h", 15, ""),
        ("las 15 hrs", "15 hrs", 15, ""),
        ("15hrs", "15hrs", 15, ""),
        ("tres hrs", "tres hrs", 3, ""),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Eq, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(t.kind, TimeKind::Duration, "{query}");
        assert_eq!(t.duration_ms, Some(hours * 3_600_000), "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, None), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn hs_names_the_hour_after_a_las() {
    let analyzer = analyzer();
    // After `a las` the abbreviations name the hour, as `h` and the hour
    // words do. A spelled hour before an abbreviation opens no filter
    // for any of them.
    for query in ["a las 15 hs", "a las 15 hrs"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(t.kind, TimeKind::Time, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(54_000), Some(57_600)), "{query}");
    }
    let plan = analyzer.analyze("a las 15 h").unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    assert_eq!(t.kind, TimeKind::Time);
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(54_000), Some(57_600)));
    for query in ["las tres hs", "las tres hrs", "las tres horas"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}
