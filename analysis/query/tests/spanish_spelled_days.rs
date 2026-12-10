use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2024, 1, 1).unwrap())
        .build()
        .unwrap()
}

#[test]
fn a_spelled_day_keeps_the_hour_before_it() {
    let analyzer = analyzer();
    for (query, surface, value, start, seconds, free) in [
        ("a las 6 de dos de mayo", "6 de dos de mayo", "XXXX-05-02T06", "2024-05-02T06:00", 3600, ""),
        ("a las 6 del dos de mayo", "6 del dos de mayo", "XXXX-05-02T06", "2024-05-02T06:00", 3600, ""),
        (
            "reunión A LAS SEIS DEL DOS DE MAYO",
            "SEIS DEL DOS DE MAYO",
            "XXXX-05-02T06",
            "2024-05-02T06:00",
            3600,
            "reunión",
        ),
        ("a la una del quince de mayo", "una del quince de mayo", "XXXX-05-15T01", "2024-05-15T01:00", 3600, ""),
        ("a las 6 del quince", "6 del quince", "XXXX-XX-15T06", "2024-01-15T06:00", 3600, ""),
        ("a las 6 del veintidós de mayo", "6 del veintidós de mayo", "XXXX-05-22T06", "2024-05-22T06:00", 3600, ""),
        (
            "a las 6 de treinta y uno de mayo",
            "6 de treinta y uno de mayo",
            "XXXX-05-31T06",
            "2024-05-31T06:00",
            3600,
            "",
        ),
        (
            "a las 6 del treinta y uno de mayo",
            "6 del treinta y uno de mayo",
            "XXXX-05-31T06",
            "2024-05-31T06:00",
            3600,
            "",
        ),
        ("a las 6:30 del quince", "6:30 del quince", "XXXX-XX-15T06:30", "2024-01-15T06:30", 60, ""),
        ("a las 6:30 del dos de mayo", "6:30 del dos de mayo", "XXXX-05-02T06:30", "2024-05-02T06:30", 60, ""),
        ("a las 6.30 de dos de mayo", "6.30 de dos de mayo", "XXXX-05-02T06:30", "2024-05-02T06:30", 60, ""),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let start = DateTime::parse(start).unwrap().local_seconds();
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, TimeKind::DateTime, "{query}");
        assert_eq!(t.value_text, value, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn a_day_on_either_side_stays_separate_from_the_dated_clock() {
    let analyzer = analyzer();
    for query in ["hoy a las 6 del quince", "a las 6 del quince hoy"] {
        let plan = analyzer.analyze(query).unwrap();
        let mut rows: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                assert_eq!(&query[f.span.range()], f.surface);
                (f.surface.as_str(), t.kind, t.value_text.as_str())
            })
            .collect();
        rows.sort_by_key(|row| row.0);
        assert_eq!(
            rows,
            [("6 del quince", TimeKind::DateTime, "XXXX-XX-15T06"), ("hoy", TimeKind::Date, "2024-01-01")],
            "{query}"
        );
        assert!(plan.free_text.is_empty(), "{query}");
    }
}

#[test]
fn detached_hours_and_counts_do_not_date_a_clock() {
    let analyzer = analyzer();
    for query in [
        "a las 6 de una cirugía",
        "a las 6 de dos dosis",
        "a las 6 del treinta y dos",
        "a las 6 del cuarenta",
        "a las 6 del dos de\nmayo",
        "a las 6 de dos de hoy",
        "a las 6\ndel dos de mayo",
        "a las\n6 de dos de mayo",
        "a las 6 https://x.example del dos de mayo",
        "a las 6 del\nquince",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        for f in plan.filters {
            if let StructuredFilterPayload::Temporal(t) = f.payload {
                assert_ne!(t.kind, TimeKind::DateTime, "{query}");
            }
        }
    }
}
