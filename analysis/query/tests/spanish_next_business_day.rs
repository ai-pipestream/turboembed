use turbo_analysis_layers::{Date, DateTime, TimeKind};
use turbo_query::QueryAnalysisProfile;

fn midnight(day: u8) -> i64 {
    DateTime::midnight(Date::new(2026, 7, day).unwrap()).local_seconds()
}

#[test]
fn spanish_query_resolves_the_next_business_day() {
    let friday = DateTime::parse("2026-07-17T00:00").unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(friday);
    for (query, surface, timex, start, end) in [
        ("el próximo día hábil", "el próximo día hábil", "2026-07-20", 20, 21),
        ("próximo día hábil", "próximo día hábil", "2026-07-20", 20, 21),
        ("el proximo dia habil", "el proximo dia habil", "2026-07-20", 20, 21),
        ("el siguiente día laborable", "el siguiente día laborable", "2026-07-20", 20, 21),
        ("siguiente día laborable", "siguiente día laborable", "2026-07-20", 20, 21),
        ("siguiente dia laboral", "siguiente dia laboral", "2026-07-20", 20, 21),
        (
            "el próximo día hábil a las 3 de la tarde",
            "el próximo día hábil a las 3 de la tarde",
            "2026-07-20T15",
            20,
            20,
        ),
        ("dentro de 1 hábil", "dentro de 1 hábil", "(2026-07-17,2026-07-18,P1BD)", 17, 18),
    ] {
        let result = profile.analyze(query).unwrap();
        let filters: Vec<_> = result.temporal_filters().collect();
        let [(filter, bounds)] = filters.as_slice() else {
            panic!("{query}: expected one temporal filter, got {filters:?}");
        };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(&query[filter.span.range()], surface, "{query}");
        assert_eq!(bounds.value_text, timex, "{query}");
        assert_eq!(
            bounds.kind,
            if timex.contains('T') {
                TimeKind::DateTime
            } else if timex.starts_with('(') {
                TimeKind::DateRange
            } else {
                TimeKind::Date
            },
            "{query}"
        );
        let start_seconds = if timex.contains('T') {
            DateTime::parse("2026-07-20T15:00").unwrap().local_seconds()
        } else {
            midnight(start)
        };
        let end_seconds = if timex.contains('T') {
            DateTime::parse("2026-07-20T16:00").unwrap().local_seconds()
        } else {
            midnight(end)
        };
        assert_eq!(bounds.start_epoch_seconds, Some(start_seconds), "{query}");
        assert_eq!(bounds.end_epoch_seconds, Some(end_seconds), "{query}");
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
