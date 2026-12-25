//! A clock before an offset is read on the day the offset lands on, and
//! words that belong to the clock do not part the two: a time zone (`at
//! 5pm EST a week ago`), `local time` or a region before `time`, or
//! `sharp`. Another word in between leaves the offset its period. Read
//! on Tuesday 2026-07-14.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryProfileBuilder, StructuredFilterPayload, TimeGrain, TimeKind,
};

fn local(day: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{day}T00:00")).unwrap().local_seconds())
}

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

/// The kind, bounds and grain of the filter with this surface, through
/// the one-pass analyzer and, for English, the query profile.
fn offset(language: &str, query: &str, surface: &str) -> (TimeKind, Option<i64>, Option<i64>, TimeGrain) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(reference())
        .with_default_language(language)
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let found = plan
        .filters
        .iter()
        .find_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) if f.surface == surface => {
                Some((t.kind, t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("{language} {query}: no {surface}"));
    if language == "en" {
        let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
        let analysis = profile.analyze(query).unwrap();
        let listed = analysis
            .temporal_filters()
            .find(|(f, _)| f.surface == surface)
            .map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds, t.grain))
            .unwrap_or_else(|| panic!("profile {query}: no {surface}"));
        assert_eq!(listed, (found.1, found.2, found.3), "profile {query}");
    }
    found
}

#[test]
fn a_zone_after_the_clock_keeps_the_day_of_the_offset() {
    for (language, query, surface, day) in [
        ("en", "at 5pm EST a week ago", "a week ago", "2026-07-07"),
        ("en", "5pm UTC a month ago", "a month ago", "2026-06-14"),
        ("en", "at 17:00 GMT a month ago", "a month ago", "2026-06-14"),
        ("en", "at 9am Pacific time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm local time a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm sharp a week ago", "a week ago", "2026-07-07"),
        ("en", "at 5pm EST 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "5pm UTC 3 months ago", "3 months ago", "2026-04-14"),
        ("en", "at 5pm local time 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("es", "a las 17:00 UTC hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 CET hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 UTC hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "om 17:00 UTC een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 5 uur CET een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 UTC 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

/// Every spelling of a zone, and a word on how exact the clock is.
#[test]
fn a_zone_in_any_spelling_or_an_exactness_word_keeps_the_day() {
    let week = [
        "at 5pm utc a week ago",
        "at 5pm ET a week ago",
        "at 5pm CT a week ago",
        "at 5pm MT a week ago",
        "at 5pm JST a week ago",
        "at 5pm AEST a week ago",
        "at 5pm SGT a week ago",
        "at 5pm HKT a week ago",
        "at 5pm BST a week ago",
        "at 5pm NASA a week ago",
        "at 5pm est a week ago",
        "5pm UTC+2 a week ago",
        "at 5pm GMT-5 a week ago",
        "at 5pm Central European time a week ago",
        "at 5pm EST/EDT a week ago",
        "at 5pm EST, a week ago",
        "at 5pm, EST, a week ago",
        "at 5pm (EST) a week ago",
        "at 5pm [UTC] a week ago",
        "at 5pm British Summer Time a week ago",
        "at 5pm Z a week ago",
        "at 5 o'clock a week ago",
        "at 5pm exactly a week ago",
        "at 5pm approx a week ago",
        "at 5pm or so a week ago",
        "at 5pm-ish a week ago",
        "at 5pm on the dot a week ago",
        "at 17:00 hrs a week ago",
    ];
    for query in week {
        let end = local("2026-07-07").map(|s| s + 86_400);
        let found = offset("en", query, "a week ago");
        assert_eq!(found, (TimeKind::Date, local("2026-07-07"), end, TimeGrain::Day), "{query}");
    }
    for (language, query, surface, day) in [
        ("en", "at 5pm utc 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "at 9am ET 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("es", "a las 17:00 hora peninsular hace un mes", "hace un mes", "2026-06-14"),
        ("en", "at 5pm (EST) 3 weeks ago", "3 weeks ago", "2026-06-23"),
        ("en", "at 5pm exactly 3 months ago", "3 months ago", "2026-04-14"),
        ("es", "a las 17:00 (UTC) hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora local hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora local hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("nl", "om 17:00 (CET) een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 lokale tijd een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 5 uur precies een maand geleden", "een maand geleden", "2026-06-14"),
        ("nl", "om 17:00 (CET) 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
}

#[test]
fn another_word_after_the_clock_leaves_the_period() {
    for (query, surface, start, end) in [
        ("at 5pm meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm response time 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm EST meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm est. sales 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
        ("5pm or EST 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm (meeting) 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm CEO meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm art class 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm exactly one meeting 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
        ("at 5pm on the agenda 3 weeks ago", "3 weeks ago", "2026-06-22", "2026-06-29"),
    ] {
        let found = offset("en", query, surface);
        assert_eq!((found.0, found.1, found.2), (TimeKind::DateRange, local(start), local(end)), "{query}");
    }
}

/// A Spanish clock with no minutes takes `hora` in and leaves the word
/// after it, and a zone may be named by a country or its side.
#[test]
fn a_zone_named_in_spanish_or_dutch_keeps_the_day() {
    for (language, query, surface, day) in [
        ("es", "a las 5 hora local hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 hora local, hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 (hora local) hace 3 meses", "hace 3 meses", "2026-04-14"),
        ("es", "a las 5 hora peninsular hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 hora canaria hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 5 de la tarde hora local hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora española hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de España hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de Madrid hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora del este hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora del pacífico hace un mes", "hace un mes", "2026-06-14"),
        ("es", "a las 17:00 hora de verano hace un mes", "hace un mes", "2026-06-14"),
        ("nl", "om 17:00 Nederlandse tijd 3 maanden geleden", "3 maanden geleden", "2026-04-14"),
        ("nl", "om 17:00 plaatselijke tijd een maand geleden", "een maand geleden", "2026-06-14"),
        ("en", "at 5pm local 3 months ago", "3 months ago", "2026-04-14"),
    ] {
        let end = local(day).map(|s| s + 86_400);
        let found = offset(language, query, surface);
        assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{language} {query}");
    }
    for (language, query, surface, start, end) in [
        ("es", "a las 5 hora punta hace un mes", "hace un mes", "2026-06-01", "2026-07-01"),
        ("es", "a las 5 hora local noticias hace un mes", "hace un mes", "2026-06-01", "2026-07-01"),
        ("es", "a las 5 argentina hace un mes", "hace un mes", "2026-06-01", "2026-07-01"),
        ("en", "5pm local news 3 months ago", "3 months ago", "2026-04-01", "2026-05-01"),
    ] {
        let found = offset(language, query, surface);
        assert_eq!((found.0, found.1, found.2), (TimeKind::DateRange, local(start), local(end)), "{language} {query}");
    }
}

/// `5 hora de` reads as a length of time in the grammar, so an hour
/// with its zone is found in the words beside the offset, on either
/// side, whatever the zone is called.
#[test]
fn a_bare_spanish_hour_with_any_zone_keeps_the_day() {
    for clock in [
        "a las 5 hora de Madrid",
        "a las 5 hora de España",
        "a las 5 hora de españa",
        "a las 5 hora del este",
        "a las 5 hora de verano",
        "a las 5 hora de Canarias",
        "a las 5 hora de Buenos Aires",
        "a las 5 hora del Pacífico",
        "a las 5 hora del centro",
        "a las 5 hora de la Ciudad de México",
        "a las 5 hora de la costa este",
        "a las 17:00 hora de la costa este",
        "a las 17.00 hora de Madrid",
        "a las 17.30 hora del este",
        "a las 5 hora central europea",
        "a las 5 hora central de México",
        "a las 5 hora estándar del este",
        "a las 5 hora Madrid",
        "a las 5 hora de la India",
        "a las 5 hora de Nueva York",
        "a las 5 hora de nueva york",
        "a las 5 hora de Ciudad de México",
        "a las 5 hora de cierre",
        "a las 5 horas de Madrid",
        "a las 5 hora local",
        "a la 1 hora de Madrid",
        "a las 17 hora de Madrid",
        "a las cinco hora de Madrid",
        "a las quince hora de Madrid",
        "a las 5 y media hora de Madrid",
        "a las 5 de la tarde hora de Madrid",
        "a las 17:00 hora de Nueva York",
        "a las 17:00 hora de cierre",
        "A LAS 5 HORA DE MADRID",
    ] {
        for (query, surface, day) in [
            (format!("{clock} hace un mes"), "hace un mes", "2026-06-14"),
            (format!("{clock} hace 2 semanas"), "hace 2 semanas", "2026-06-30"),
            (format!("{clock} hace 3 años"), "hace 3 años", "2023-07-14"),
            (format!("{clock}, hace 3 meses"), "hace 3 meses", "2026-04-14"),
            (format!("hace un mes {clock}"), "hace un mes", "2026-06-14"),
            (format!("hace 3 meses, {clock}"), "hace 3 meses", "2026-04-14"),
        ] {
            let end = local(day).map(|s| s + 86_400);
            let found = offset("es", &query, surface);
            assert_eq!(found, (TimeKind::Date, local(day), end, TimeGrain::Day), "{query}");
        }
    }
    for query in [
        "5 horas de trabajo hace un mes",
        "llamadas de 5 horas hace un mes",
        "a las 5 horas de vuelo hace un mes",
        "hace un mes a las 5 horas de vuelo",
        "a las 5 hora de Madrid reunión hace un mes",
        "hora de cierre hace un mes",
    ] {
        let found = offset("es", query, "hace un mes");
        assert_eq!(
            (found.0, found.1, found.2),
            (TimeKind::DateRange, local("2026-06-01"), local("2026-07-01")),
            "{query}"
        );
    }
}
