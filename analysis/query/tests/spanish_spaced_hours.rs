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
fn spaced_hour_keeps_its_unit_in_both_clock_and_date_filters() {
    let analyzer = analyzer();
    let tuesday = DateTime::parse("2026-07-14T14:00").unwrap().local_seconds();
    for (query, surface, kind, start, free) in [
        ("a las 14 h", "14 h", TimeKind::Time, 14 * 3600, ""),
        ("a las 00 h", "00 h", TimeKind::Time, 0, ""),
        ("a la 1 h", "1 h", TimeKind::Time, 3600, ""),
        ("A LAS 23\u{a0}H", "23\u{a0}H", TimeKind::Time, 23 * 3600, ""),
        ("a las 14 h luego iremos", "14 h", TimeKind::Time, 14 * 3600, "luego iremos"),
        ("a las 8 h de la noche", "8 h de la noche", TimeKind::Time, 20 * 3600, ""),
        ("el martes a las 14 h", "martes a las 14 h", TimeKind::DateTime, tuesday, ""),
        ("a las 14 h del martes", "14 h del martes", TimeKind::DateTime, tuesday, ""),
        ("reunión el martes a las 14 h", "martes a las 14 h", TimeKind::DateTime, tuesday, "reunión"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.start_epoch_seconds, Some(start), "{query}");
        assert_eq!(t.end_epoch_seconds, Some(start + 3600), "{query}");
        assert_eq!(t.duration_ms, Some(3_600_000), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn elapsed_hours_in_clock_position_are_counts() {
    let analyzer = analyzer();
    for (query, hours) in [
        ("a las 2 h de la cirugía", 2),
        ("a las 6 h tras la dosis", 6),
        ("a las 14 h diarias", 14),
        ("a las 2 h de este tratamiento", 2),
        ("a las 14 h luego de la cirugía", 14),
        ("a las 24 h", 24),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(t.kind, TimeKind::Duration, "{query}");
        assert_eq!(f.surface, format!("{hours} h"), "{query}");
        assert_eq!(t.duration_ms, Some(hours * 3_600_000), "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, None), "{query}");
    }
}

#[test]
fn a_letter_or_a_separate_clause_cannot_complete_a_clock() {
    let analyzer = analyzer();
    for query in ["código h", "a las 14,h", "a las 14-h", "las personas h"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
    let plan = analyzer.analyze("a las 14 h informe mañana").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["14 h", "mañana"]);
    assert_eq!(plan.free_text, "informe");
}

#[test]
fn a_clock_unit_on_another_line_does_not_extend_the_filter() {
    let analyzer = analyzer();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        let query = format!("a las 14{gap}h");
        for filter in analyzer.analyze(&query).unwrap().filters {
            assert!(!filter.surface.contains(gap), "{query:?}: {filter:?}");
        }
    }
}
