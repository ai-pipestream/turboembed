//! A fractional range that does not run forward declines to its
//! two bounds, and each bound keeps the reading main gives the
//! standalone mention: its own relation word (`vanaf`, `tot`,
//! `until`, `desde`, `hasta`, `a partir de`), a head outside the
//! range (`starting`, `na`, `uiterlijk`), or the longer time it is
//! only the last word of (`por la mañana`, the morning).

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

type ProfileRow = (String, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// A declined range whose bounds carry their own relation word
/// (`vanaf`, `tot`, `until`, `till`, `desde`, `hasta`, `through`)
/// keeps that relation on each bound, as main reads the standalone
/// mentions, instead of two bare days with the word in free text.
#[test]
fn a_declined_range_keeps_each_bounds_relation() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let cases: Vec<(&str, &str, Vec<Row>, Vec<ProfileRow>)> = vec![
        (
            "nl",
            "vanaf morgen tot 0,5 dagen na vandaag",
            vec![
                ("vanaf morgen".into(), Gte, Some(at("2026-07-15T00:00:00")), None),
                ("tot 0,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
            vec![
                ("vanaf morgen".into(), Some(at("2026-07-15T00:00:00")), None),
                ("tot 0,5 dagen na vandaag".into(), None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "nl",
            "van 1,5 weken na vandaag tot vrijdag",
            vec![
                (
                    "1,5 weken na vandaag".into(),
                    Range,
                    Some(at("2026-07-24T12:00:00")),
                    Some(at("2026-07-24T13:00:00")),
                ),
                ("tot vrijdag".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
            vec![
                ("1,5 weken na vandaag".into(), Some(at("2026-07-24T12:00:00")), Some(at("2026-07-24T13:00:00"))),
                ("tot vrijdag".into(), None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "nl",
            "van volgende maandag tot 1,5 dagen na vandaag",
            vec![
                ("volgende maandag".into(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("tot 1,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("volgende maandag".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("tot 1,5 dagen na vandaag".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "Monday through 1.5 days ago",
            vec![
                ("Monday".into(), Range, Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("through 1.5 days ago".into(), Lte, None, Some(at("2026-07-12T12:00:00"))),
            ],
            vec![
                ("Monday".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("through 1.5 days ago".into(), None, Some(at("2026-07-12T12:00:00"))),
            ],
        ),
        (
            "en",
            "from next Monday until 1.5 days after today",
            vec![
                ("from next Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("until 1.5 days after today".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("next Monday".into(), Some(at("2026-07-20T00:00:00")), Some(at("2026-07-21T00:00:00"))),
                ("until 1.5 days after today".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "from 1.5 weeks after today until Friday",
            vec![
                ("from 1.5 weeks after today".into(), Gte, Some(at("2026-07-24T12:00:00")), None),
                ("until Friday".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
            vec![
                ("1.5 weeks after today".into(), Some(at("2026-07-24T12:00:00")), Some(at("2026-07-24T13:00:00"))),
                ("until Friday".into(), None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "en",
            "tomorrow till 0.5 days after today",
            vec![
                ("tomorrow".into(), Range, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                ("till 0.5 days after today".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
            vec![
                ("tomorrow".into(), Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                ("till 0.5 days after today".into(), None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "es",
            "desde el próximo lunes hasta 1,5 días después de hoy",
            vec![
                ("desde el próximo lunes".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("hasta 1,5 días después de hoy".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
            vec![
                ("desde el próximo lunes".into(), Some(at("2026-07-20T00:00:00")), None),
                ("hasta 1,5 días después de hoy".into(), None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
    ];
    let mut failures = Vec::new();
    for (language, query, want_one, want_prof) in cases {
        let (got, free) = rows(&analyzer(language), query);
        if got != want_one || !free.is_empty() {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?} free={free:?}\n  want {want_one:?}"));
        }
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let prof: Vec<_> = result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        if prof != want_prof {
            failures.push(format!("{language} {query:?} profile:\n   got {prof:?}\n  want {want_prof:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Spanish ranges whose preposition is the range's first child,
    // heads outside the range (`starting`, `beginning`, `na`, `tot`,
    // `uiterlijk`), and a plain bound that is the last word of a
    // longer time (`por la mañana`, the morning) keep main's readings.
    let more: Vec<(&str, &str, Vec<Row>)> = vec![
        (
            "es",
            "a partir de mañana hasta 0,5 días después de hoy",
            vec![
                ("a partir de mañana".into(), Gte, Some(at("2026-07-15T00:00:00")), None),
                ("hasta 0,5 días después de hoy".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "es",
            "a partir del próximo lunes hasta 1,5 días después de hoy",
            vec![
                ("a partir del próximo lunes".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("hasta 1,5 días después de hoy".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "es",
            "a partir de 1,5 semanas después de hoy hasta el viernes",
            vec![
                ("a partir de 1,5 semanas después de hoy".into(), Gte, Some(at("2026-07-24T12:00:00")), None),
                ("hasta el viernes".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "es",
            "de mañana hasta 0,5 días después de hoy",
            vec![
                ("mañana".into(), Range, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                ("hasta 0,5 días después de hoy".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "es",
            "de mañana a 1,5 días antes de hoy",
            vec![
                ("mañana".into(), Range, Some(at("2026-07-15T00:00:00")), Some(at("2026-07-16T00:00:00"))),
                (
                    "1,5 días antes de hoy".into(),
                    Range,
                    Some(at("2026-07-12T12:00:00")),
                    Some(at("2026-07-12T13:00:00")),
                ),
            ],
        ),
        (
            "es",
            "por la mañana hasta 1,5 días antes de hoy",
            vec![
                ("por la mañana".into(), Range, Some(28_800), Some(43_200)),
                ("hasta 1,5 días antes de hoy".into(), Lte, None, Some(at("2026-07-12T12:00:00"))),
            ],
        ),
        (
            "en",
            "starting tomorrow until 0.5 days after today",
            vec![
                ("starting tomorrow".into(), Gte, Some(at("2026-07-15T00:00:00")), None),
                ("until 0.5 days after today".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "en",
            "starting next Monday until 1.5 days after today",
            vec![
                ("starting next Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("until 1.5 days after today".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "beginning next Monday until 1.5 days after today",
            vec![
                ("beginning next Monday".into(), Gte, Some(at("2026-07-20T00:00:00")), None),
                ("until 1.5 days after today".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "en",
            "starting 1.5 weeks after today until Friday",
            vec![
                ("starting 1.5 weeks after today".into(), Gte, Some(at("2026-07-24T12:00:00")), None),
                ("until Friday".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
        (
            "nl",
            "na morgen tot 0,5 dagen na vandaag",
            vec![
                ("na morgen".into(), Gte, Some(at("2026-07-16T00:00:00")), None),
                ("tot 0,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "nl",
            "na gisteren tot 1,5 dagen na vandaag",
            vec![
                ("na gisteren".into(), Gte, Some(at("2026-07-14T00:00:00")), None),
                ("tot 1,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-15T12:00:00"))),
            ],
        ),
        (
            "nl",
            "uiterlijk morgen tot 0,5 dagen na vandaag",
            vec![
                ("uiterlijk morgen".into(), Lt, None, Some(at("2026-07-15T00:00:00"))),
                ("tot 0,5 dagen na vandaag".into(), Lte, None, Some(at("2026-07-14T12:00:00"))),
            ],
        ),
        (
            "nl",
            "tot 1,5 weken na vandaag tot vrijdag",
            vec![
                ("tot 1,5 weken na vandaag".into(), Lte, None, Some(at("2026-07-24T12:00:00"))),
                ("tot vrijdag".into(), Lt, None, Some(at("2026-07-18T00:00:00"))),
            ],
        ),
    ];
    for (language, query, want_one) in more {
        let (got, free) = rows(&analyzer(language), query);
        if got != want_one || !free.is_empty() {
            failures.push(format!("{language} {query:?} one pass:\n   got {got:?} free={free:?}\n  want {want_one:?}"));
        }
        let profile = QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let prof: Vec<_> = result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        let want_prof: Vec<ProfileRow> = want_one.iter().map(|(s, _, a, b)| (s.clone(), *a, *b)).collect();
        if prof != want_prof {
            failures.push(format!("{language} {query:?} profile:\n   got {prof:?}\n  want {want_prof:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // Control: main loses the moved point here; both bounds with their
    // relations is the better reading and must not regress.
    let (got, free) = rows(&analyzer("en"), "from 1.5 days after today until yesterday");
    assert_eq!(
        (got, free),
        (
            vec![
                ("from 1.5 days after today".into(), Gte, Some(at("2026-07-15T12:00:00")), None),
                ("until yesterday".into(), Lt, None, Some(at("2026-07-14T00:00:00"))),
            ],
            String::new()
        )
    );
}
