//! Spanish `el día` or `del día` before a name (`el día de la madre`)
//! must not turn the name into a filter on the reference day.
//! A name the grammar does not know stays free text. Reference date
//! Tuesday 2026-07-14.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

/// The temporal filters of `query` as (surface, start, end), after checking
/// that no two filters overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

#[test]
fn a_day_of_an_unknown_name_is_not_today() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for query in [
            "regalos del día de la madre",
            "regalos el día de la madre",
            "el día de la madre",
            "Regalos Del Día De La Madre",
            "regalos del dia de la madre",
            "ofertas del día del padre",
            "el día del niño",
            "fotos del día de una boda",
            "el día de un partido",
            "el día de unas elecciones",
            "el día de unos amigos",
            "el día de",
            "el día del",
            "el día de la",
            "el día de mil://example.org",
            "el día de año nuevo chino",
            "regalos del día de\nla madre",
        ] {
            let got = temporal(&analyzer, query);
            if !got.is_empty() {
                misses.push(format!("{lang} {query:?}: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn neighbouring_day_phrases_keep_their_reading() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("periódico del día de hoy", "del día de hoy", "2026-07-14", "2026-07-15"),
            ("el día de mañana", "el día de mañana", "2026-07-15", "2026-07-16"),
            ("el día de ayer", "el día de ayer", "2026-07-13", "2026-07-14"),
            ("el día de mil horas", "el día", "2026-07-14", "2026-07-15"),
            ("el día de mil novecientos", "el día", "2026-07-14", "2026-07-15"),
            ("el día de primera hora", "el día", "2026-07-14", "2026-07-15"),
            ("el día de primero", "el día", "2026-07-14", "2026-07-15"),
            ("el día de mil", "el día", "2026-07-14", "2026-07-15"),
            ("el día de tres", "el día", "2026-07-14", "2026-07-15"),
            ("DEL DIA DE LOS PRIMEROS", "DEL DIA", "2026-07-14", "2026-07-15"),
            ("noticias del día", "del día", "2026-07-14", "2026-07-15"),
            ("el menú del día", "del día", "2026-07-14", "2026-07-15"),
            ("pasado mañana", "pasado mañana", "2026-07-16", "2026-07-17"),
            ("viernes", "viernes", "2026-07-17", "2026-07-18"),
        ] {
            let want = vec![(surface.to_owned(), day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_multiword_name_never_adds_today() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        // A name outside the window can stay free text. Only the complete
        // holiday, on its own date, is a valid filter for the name.
        for (query, name, start, end) in [
            ("el día de año nuevo", "día de año nuevo", "2027-01-01", "2027-01-02"),
            ("el día de la tierra", "día de la tierra", "2027-04-22", "2027-04-23"),
            ("el día del trabajo", "día del trabajo", "2027-05-01", "2027-05-02"),
            ("el día de san valentín", "día de san valentín", "2027-02-14", "2027-02-15"),
        ] {
            let got = temporal(&analyzer, query);
            if !got.is_empty() {
                assert_eq!(got, [(name.to_owned(), day(start), day(end))], "{lang} {query}");
            }
        }
    }
}

#[test]
fn calendar_names_keep_only_the_named_date() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("el día de navidad", "navidad", "2026-12-25", "2026-12-26"),
            ("el día de pascua", "pascua", "2027-03-28", "2027-03-29"),
            ("el día de nochebuena", "nochebuena", "2026-12-24", "2026-12-25"),
            ("el día de nochevieja", "nochevieja", "2026-12-31", "2027-01-01"),
            ("el día de julio", "julio", "2026-07-01", "2026-08-01"),
            ("noticias del día del lunes", "lunes", "2026-07-20", "2026-07-21"),
            ("el día del mes", "mes", "2026-07-01", "2026-08-01"),
            ("el día de la semana", "semana", "2026-07-13", "2026-07-20"),
        ] {
            let want = vec![(surface.to_owned(), day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_numeric_follower_and_a_day_part_keep_the_reference_day() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        let today = |s: &str| (s.to_owned(), day("2026-07-14"), day("2026-07-15"));
        assert_eq!(
            temporal(&analyzer, "el día de 2026"),
            [today("el día"), ("2026".to_owned(), day("2026-01-01"), day("2027-01-01"))],
        );
        assert_eq!(temporal(&analyzer, "del día de 3 horas"), [today("del día"), ("3 horas".to_owned(), None, None)]);
        let at = |h| Some(DateTime::parse(&format!("2026-07-14T{h:02}:00")).unwrap().local_seconds());
        assert_eq!(temporal(&analyzer, "el día de la mañana"), [("el día de la mañana".to_owned(), at(8), at(12))]);
    }
}

#[test]
fn documents_distinguish_days_from_names() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let mentions = |query: &str| {
        let times = TimeAnnotator::spanish().find(query, ViewId::SOURCE, Some(reference));
        times.spans.iter().map(|(i, s)| (query[s.range()].to_owned(), times.get(i).start)).collect::<Vec<_>>()
    };
    for query in ["el día de la madre", "fotos del día de una boda", "el día de un partido"] {
        assert!(mentions(query).is_empty(), "{query}");
    }
    for (query, name, start) in [
        ("el día de navidad", "navidad", "2026-12-25"),
        ("el día de halloween", "halloween", "2026-10-31"),
        ("el día de año nuevo", "día de año nuevo", "2027-01-01"),
        ("el día de la tierra", "día de la tierra", "2027-04-22"),
        ("el día del trabajo", "día del trabajo", "2027-05-01"),
        ("el día de san valentín", "día de san valentín", "2027-02-14"),
        ("el día de primero", "el día", "2026-07-14"),
    ] {
        assert_eq!(mentions(query), [(name.to_owned(), day(start))], "{query}");
    }
}

#[test]
fn a_new_paragraph_does_not_qualify_the_previous_day() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let analyzer = analyzer("es");
    for gap in ["\n\n", "\r\n \r\n", "\u{2029}"] {
        let query = format!("Noticias del día{gap}De lunes a viernes");
        assert_eq!(
            temporal(&analyzer, &query),
            [
                ("del día".to_owned(), day("2026-07-14"), day("2026-07-15")),
                ("De lunes a viernes".to_owned(), day("2026-07-13"), day("2026-07-18")),
            ],
            "{query:?}",
        );
        let times = TimeAnnotator::spanish().find(&query, ViewId::SOURCE, Some(reference));
        let spans: Vec<_> = times.spans.iter().map(|(_, span)| &query[span.range()]).collect();
        assert_eq!(spans, ["del día", "De lunes a viernes"], "{query:?}");
    }
}
