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
fn a_spelled_hour_after_a_cached_day_keeps_its_clock() {
    let analyzer = analyzer();
    for (query, surface, start, seconds, free) in [
        ("hoy a las dos", "hoy a las dos", "2026-07-14T02:00", 3600, ""),
        ("hoy, a las dos", "hoy, a las dos", "2026-07-14T02:00", 3600, ""),
        ("hoy a las dos p. m.", "hoy a las dos p. m", "2026-07-14T14:00", 3600, ""),
        ("esta noche a las siete", "esta noche a las siete", "2026-07-14T19:00", 3600, ""),
        ("hoy a las 2", "hoy a las 2", "2026-07-14T02:00", 3600, ""),
        ("reunión HOY A LAS DOS", "HOY A LAS DOS", "2026-07-14T02:00", 3600, "reunión"),
        ("mañana a la una", "mañana a la una", "2026-07-15T01:00", 3600, ""),
        ("ayer a las doce", "ayer a las doce", "2026-07-13T12:00", 3600, ""),
        ("hoy a las dos y media", "hoy a las dos y media", "2026-07-14T02:30", 60, ""),
        ("hoy a las tres menos cuarto", "hoy a las tres menos cuarto", "2026-07-14T02:45", 60, ""),
        ("hoy a las dos de la tarde", "hoy a las dos de la tarde", "2026-07-14T14:00", 3600, ""),
        ("hoy a las dos con Ana", "hoy a las dos", "2026-07-14T02:00", 3600, "Ana"),
        ("hoy a las dos, reunión", "hoy a las dos", "2026-07-14T02:00", 3600, "reunión"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let start = DateTime::parse(start).unwrap().local_seconds();
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, TimeKind::DateTime, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn counts_and_detached_clocks_leave_the_day_intact() {
    let analyzer = analyzer();
    for query in [
        "hoy a las dos personas",
        "hoy a las dos y media personas",
        "hoy a las dos menos diez personas",
        "hoy a las tres y media personas",
        "hoy a la una persona",
        "hoy a las doce mesas",
        "hoy a las trece",
        "hoy a las\ndos",
        "hoy a las, dos",
        "hoy a las https://x.example dos",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, "hoy", "{query}");
        assert_eq!(t.kind, TimeKind::Date, "{query}");
        assert_eq!(t.duration_ms, Some(86_400_000), "{query}");
    }
}
