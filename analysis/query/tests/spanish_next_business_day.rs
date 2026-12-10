use turbo_analysis_layers::{Date, DateTime, TimeKind};
use turbo_query::QueryAnalysisProfile;

fn midnight(day: u8) -> i64 {
    DateTime::midnight(Date::new(2026, 7, day).unwrap()).local_seconds()
}

#[test]
fn spanish_query_resolves_the_next_business_day() {
    let friday = DateTime::parse("2026-07-17T00:00").unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(friday);
    let monday_at = |hour| DateTime::parse(&format!("2026-07-20T{hour:02}:00")).unwrap().local_seconds();
    for (query, kind, timex, start, end) in [
        ("el próximo día hábil", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("próximo día hábil", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("el proximo dia habil", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("el siguiente día laborable", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("siguiente día laborable", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("siguiente dia laboral", TimeKind::Date, "2026-07-20", midnight(20), midnight(21)),
        ("el próximo día hábil a las 3 de la tarde", TimeKind::DateTime, "2026-07-20T15", monday_at(15), monday_at(16)),
        ("dentro de 1 hábil", TimeKind::DateRange, "(2026-07-17,2026-07-18,P1BD)", midnight(17), midnight(18)),
    ] {
        let result = profile.analyze(query).unwrap();
        let filters: Vec<_> = result.temporal_filters().collect();
        let [(filter, bounds)] = filters.as_slice() else {
            panic!("{query}: expected one temporal filter, got {filters:?}");
        };
        assert_eq!(filter.surface, query, "{query}");
        assert_eq!(&query[filter.span.range()], query, "{query}");
        assert_eq!(bounds.value_text, timex, "{query}");
        assert_eq!(bounds.kind, kind, "{query}");
        assert_eq!(bounds.start_epoch_seconds, Some(start), "{query}");
        assert_eq!(bounds.end_epoch_seconds, Some(end), "{query}");
    }

    assert_eq!(profile.analyze("un hábil carpintero").unwrap().temporal_filters().count(), 0);
    assert_eq!(profile.analyze("el pasado día hábil").unwrap().temporal_filters().count(), 0);
    assert_eq!(profile.analyze("el anterior día laborable").unwrap().temporal_filters().count(), 0);

    for (reference, day) in [("2026-07-18T00:00", 20u8), ("2026-07-19T00:00", 20), ("2026-07-20T00:00", 21)] {
        let profile = QueryAnalysisProfile::with_reference_datetime(DateTime::parse(reference).unwrap());
        let result = profile.analyze("siguiente día hábil").unwrap();
        let filters: Vec<_> = result.temporal_filters().collect();
        let [(filter, bounds)] = filters.as_slice() else {
            panic!("{reference}: {filters:?}");
        };
        assert_eq!(filter.surface, "siguiente día hábil", "{reference}");
        assert_eq!(bounds.value_text, format!("2026-07-{day:02}"), "{reference}");
        assert_eq!(bounds.start_epoch_seconds, Some(midnight(day)), "{reference}");
        assert_eq!(bounds.end_epoch_seconds, Some(midnight(day) + 86_400), "{reference}");
    }
}
