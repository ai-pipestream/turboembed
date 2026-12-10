use turbo_analysis_layers::{Date, DateTime};
use turbo_query::QueryAnalysisProfile;

#[test]
fn spanish_query_filters_keep_business_day_qualifiers() {
    let friday = DateTime::parse("2026-07-17T00:00").unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(friday);
    for (query, surface, timex, start, end) in [
        ("dentro de 2 días hábiles", "dentro de 2 días hábiles", "(2026-07-17,2026-07-21,P2BD)", 17, 21),
        ("los próximos 4 días laborables", "próximos 4 días laborables", "(2026-07-20,2026-07-24,P4BD)", 20, 24),
        ("2 días hábiles después de hoy", "2 días hábiles después de hoy", "2026-07-21", 21, 22),
        ("dentro de 1 dia habil", "dentro de 1 dia habil", "(2026-07-17,2026-07-18,P1BD)", 17, 18),
        ("dentro de 1 día laboral", "dentro de 1 día laboral", "(2026-07-17,2026-07-18,P1BD)", 17, 18),
        ("dentro de 1 día laborable", "dentro de 1 día laborable", "(2026-07-17,2026-07-18,P1BD)", 17, 18),
        ("dentro de 2 dias laborales", "dentro de 2 dias laborales", "(2026-07-17,2026-07-21,P2BD)", 17, 21),
        ("dentro de 2 días", "dentro de 2 días", "(2026-07-17,2026-07-19,P2D)", 17, 19),
    ] {
        let result = profile.analyze(query).unwrap();
        let filters: Vec<_> = result.temporal_filters().collect();
        let [(filter, bounds)] = filters.as_slice() else {
            panic!("{query}: expected one temporal filter, got {filters:?}");
        };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(&query[filter.span.range()], surface, "{query}");
        assert_eq!(bounds.value_text, timex, "{query}");
        let midnight = |day| DateTime::midnight(Date::new(2026, 7, day).unwrap()).local_seconds();
        assert_eq!(bounds.start_epoch_seconds, Some(midnight(start)), "{query}");
        assert_eq!(bounds.end_epoch_seconds, Some(midnight(end)), "{query}");
    }

    assert_eq!(profile.analyze("un hábil carpintero").unwrap().temporal_filters().count(), 0);
}

#[test]
fn spanish_query_business_day_edges_keep_the_qualifier() {
    let cases = [
        ("hace 3 días hábiles", "2026-07-19T00:00", "hace 3 días hábiles", "2026-07-15", "2026-07-15", "2026-07-16"),
        (
            "hace 3 días ha\u{0301}biles",
            "2026-07-19T00:00",
            "hace 3 días ha\u{0301}biles",
            "2026-07-15",
            "2026-07-15",
            "2026-07-16",
        ),
        (
            "dentro de 2 días ha\u{0301}biles",
            "2026-07-17T00:00",
            "dentro de 2 días ha\u{0301}biles",
            "(2026-07-17,2026-07-21,P2BD)",
            "2026-07-17",
            "2026-07-21",
        ),
        (
            "dentro de 2 días HA\u{0301}BILES",
            "2026-07-17T00:00",
            "dentro de 2 días HA\u{0301}BILES",
            "(2026-07-17,2026-07-21,P2BD)",
            "2026-07-17",
            "2026-07-21",
        ),
        (
            "2días hábiles después de hoy",
            "2026-07-17T00:00",
            "2días hábiles después de hoy",
            "2026-07-21",
            "2026-07-21",
            "2026-07-22",
        ),
        (
            "2días laborables antes de hoy",
            "2026-07-20T00:00",
            "2días laborables antes de hoy",
            "2026-07-16",
            "2026-07-16",
            "2026-07-17",
        ),
        (
            "2di\u{0301}as ha\u{0301}biles después de hoy",
            "2026-07-17T00:00",
            "2di\u{0301}as ha\u{0301}biles después de hoy",
            "2026-07-21",
            "2026-07-21",
            "2026-07-22",
        ),
        (
            "4 días hábiles siguientes",
            "2018-08-21T10:00:00",
            "4 días hábiles siguientes",
            "(2018-08-22,2018-08-28,P4BD)",
            "2018-08-22",
            "2018-08-28",
        ),
        (
            "4 días laborables anteriores",
            "2018-08-21T10:00:00",
            "4 días laborables anteriores",
            "(2018-08-15,2018-08-21,P4BD)",
            "2018-08-15",
            "2018-08-21",
        ),
        (
            "dentro de 1 hábil",
            "2026-07-17T00:00",
            "dentro de 1 hábil",
            "(2026-07-17,2026-07-18,P1BD)",
            "2026-07-17",
            "2026-07-18",
        ),
    ];
    for (query, reference, surface, timex, start, end) in cases {
        let when = DateTime::parse(reference).unwrap();
        let profile = QueryAnalysisProfile::with_reference_datetime(when);
        let result = profile.analyze(query).unwrap();
        let filters: Vec<_> = result.temporal_filters().collect();
        let [(filter, bounds)] = filters.as_slice() else {
            panic!("{query}: expected one temporal filter, got {filters:?}");
        };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(&query[filter.span.range()], surface, "{query}");
        assert_eq!(bounds.value_text, timex, "{query}");
        let midnight = |iso: &str| {
            let mut parts = iso.split('-');
            let year: i32 = parts.next().unwrap().parse().unwrap();
            let month: u8 = parts.next().unwrap().parse().unwrap();
            let day: u8 = parts.next().unwrap().parse().unwrap();
            DateTime::midnight(Date::new(year, month, day).unwrap()).local_seconds()
        };
        assert_eq!(bounds.start_epoch_seconds, Some(midnight(start)), "{query}");
        assert_eq!(bounds.end_epoch_seconds, Some(midnight(end)), "{query}");
    }
}
