use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn elapsed_zero_hours_create_no_clock_filter() {
    let analyzer = analyzer();
    for unit in ["hora", "horas", "h"] {
        for tail in [
            "de nacer",
            "tras la dosis",
            "diarias",
            "luego de la cirugía",
            "antes del ingreso",
            "siguientes a la cirugía",
        ] {
            let query = format!("a las 0 {unit} {tail}");
            let plan = analyzer.analyze(&query).unwrap();
            assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
            assert!(plan.free_text.contains('0'), "{query}: {:?}", plan.free_text);
        }
    }
}

#[test]
fn midnight_and_positive_lengths_keep_their_bounds() {
    let analyzer = analyzer();
    let tuesday = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    for (query, surface, kind, start) in [
        ("a las 0 horas", "0 horas", TimeKind::Time, 0),
        ("a las 00 h", "00 h", TimeKind::Time, 0),
        ("a las 0 h del martes", "0 h del martes", TimeKind::DateTime, tuesday),
        ("reunión el martes a las 0 horas", "martes a las 0 horas", TimeKind::DateTime, tuesday),
        ("a las 0 h\ntras la dosis", "0 h", TimeKind::Time, 0),
        ("a las 0 horas\u{2028}diarias", "0 horas", TimeKind::Time, 0),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + 3600)), "{query}");
    }
    for query in ["a las 1 horas de nacer", "a las 1 hora diarias", "a las 1 h tras la dosis"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!((t.kind, t.duration_ms), (TimeKind::Duration, Some(3_600_000)), "{query}");
    }
}
