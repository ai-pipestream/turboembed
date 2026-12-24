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
        ("hoy a las dos p. m.", "hoy a las dos p. m.", "2026-07-14T14:00", 3600, ""),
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
        // An hour above twelve said in words is a clock as its digits are.
        ("hoy a las trece", "hoy a las trece", "2026-07-14T13:00", 3600, ""),
        ("hoy a las trece con Ana", "hoy a las trece", "2026-07-14T13:00", 3600, "Ana"),
        ("hoy a las trece y media", "hoy a las trece y media", "2026-07-14T13:30", 60, ""),
        ("hoy a las catorce menos veinte", "hoy a las catorce menos veinte", "2026-07-14T13:40", 60, ""),
        ("mañana a las quince", "mañana a las quince", "2026-07-15T15:00", 3600, ""),
        ("esta noche a las veintidós", "esta noche a las veintidós", "2026-07-14T22:00", 3600, ""),
        // A day that is not cached keeps its clock before a word that
        // counts nothing: a singular after a plural hour, or a noun the
        // grammar does not list.
        ("lunes a las tres y media reunión", "lunes a las tres y media", "2026-07-20T03:30", 60, "reunión"),
        ("lunes a las 3 y media persona", "lunes a las 3 y media", "2026-07-20T03:30", 60, "persona"),
        ("viernes a las once y media citas", "viernes a las once y media", "2026-07-17T11:30", 60, "citas"),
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
        "hoy a las trece personas",
        "hoy a las quince mesas",
        "hoy a las trece y media personas",
        "hoy a las quince primeras jornadas",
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
    for (query, surface, start, end, kind) in [
        ("mañana a las dos y media personas", "mañana", "2026-07-15T00:00", "2026-07-16T00:00", TimeKind::Date),
        // After a day that is not cached the grammar sees the noun: a
        // listed plural after the minutes counts, and the day stands alone.
        ("lunes a las tres y media personas", "lunes", "2026-07-20T00:00", "2026-07-21T00:00", TimeKind::Date),
        ("lunes a las 3 y media personas", "lunes", "2026-07-20T00:00", "2026-07-21T00:00", TimeKind::Date),
        ("lunes a las trece y media personas", "lunes", "2026-07-20T00:00", "2026-07-21T00:00", TimeKind::Date),
        ("el lunes a las dos y media personas", "lunes", "2026-07-20T00:00", "2026-07-21T00:00", TimeKind::Date),
        ("viernes a las once y media mesas", "viernes", "2026-07-17T00:00", "2026-07-18T00:00", TimeKind::Date),
        (
            "esta noche a las siete y media personas",
            "esta noche",
            "2026-07-14T20:00",
            "2026-07-15T00:00",
            TimeKind::DateTimeRange,
        ),
        (
            "esta noche a las veintidós personas",
            "esta noche",
            "2026-07-14T20:00",
            "2026-07-15T00:00",
            TimeKind::DateTimeRange,
        ),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let start = DateTime::parse(start).unwrap().local_seconds();
        let end = DateTime::parse(end).unwrap().local_seconds();
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(end)), "{query}");
    }
}

#[test]
fn detached_half_hours_keep_both_filters() {
    let analyzer = analyzer();
    for (query, day_surface, day_start) in [
        ("hoy a las\ntres y media", "hoy", "2026-07-14T00:00"),
        ("hoy a las, tres y media", "hoy", "2026-07-14T00:00"),
        ("lunes a las\ntres y media", "lunes", "2026-07-20T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [day, clock] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(day_t) = &day.payload else { panic!("{query}: {day:?}") };
        let StructuredFilterPayload::Temporal(clock_t) = &clock.payload else { panic!("{query}: {clock:?}") };
        let day_start = DateTime::parse(day_start).unwrap().local_seconds();
        assert_eq!(day.surface, day_surface, "{query}");
        assert_eq!(&query[day.span.range()], day_surface, "{query}");
        assert_eq!(day_t.kind, TimeKind::Date, "{query}");
        assert_eq!(
            (day_t.start_epoch_seconds, day_t.end_epoch_seconds),
            (Some(day_start), Some(day_start + 86_400)),
            "{query}"
        );
        assert_eq!(clock.surface, "tres y media", "{query}");
        assert_eq!(&query[clock.span.range()], "tres y media", "{query}");
        assert_eq!(clock_t.kind, TimeKind::Time, "{query}");
        assert_eq!(
            (clock_t.start_epoch_seconds, clock_t.end_epoch_seconds),
            (Some(3 * 3600 + 1800), Some(3 * 3600 + 1860)),
            "{query}"
        );
    }
}
