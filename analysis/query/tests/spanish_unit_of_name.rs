//! A Spanish `el año`, `el mes` or `la semana` followed by `de` or `del`
//! is the year, month or week of what follows (`el año de la pandemia`,
//! `la semana de la moda`, `el mes de julio`), not the reference's own.
//! Unknown names remain free text. Only `de hoy` identifies the reference period.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str, reference: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::parse(reference).unwrap())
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
fn an_unknown_name_has_no_reference_period() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang, "2026-07-14");
        for query in [
            "el año de la pandemia",
            "la semana de la moda",
            "El Año de la Pandemia",
            "el ano de la pandemia",
            "el mes de la patria",
            "el mes del orgullo",
            "el año del dragón",
            "la semana del libro",
            "fotos del año de la pandemia",
            "la semana de\nla moda",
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
fn a_unit_of_a_known_time_reads_the_time_alone() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang, "2026-07-14");
        for (query, surface, start, end) in [
            ("el mes de julio", "julio", "2026-07-01", "2026-08-01"),
            ("el mes de mayo", "mayo", "2027-05-01", "2027-06-01"),
            ("el mes de marzo de 2027", "marzo de 2027", "2027-03-01", "2027-04-01"),
            ("el año de 2020", "2020", "2020-01-01", "2021-01-01"),
            ("el año del 2020", "2020", "2020-01-01", "2021-01-01"),
            // Neighbours keep their reading.
            ("el año", "año", "2026-01-01", "2027-01-01"),
            ("la semana", "semana", "2026-07-13", "2026-07-20"),
            ("el año pasado", "el año pasado", "2025-01-01", "2026-01-01"),
            ("la semana del 5 de julio", "la semana del 5 de julio", "2027-07-05", "2027-07-12"),
            ("mes de julio", "julio", "2026-07-01", "2026-08-01"),
            ("el día de mañana", "el día de mañana", "2026-07-15", "2026-07-16"),
        ] {
            let want = [(surface.to_owned(), day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn today_names_the_period_and_a_shifted_day_reads_alone() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang, "2026-07-14");
        for (query, surface, start, end) in [
            ("la semana de hoy", "semana de hoy", "2026-07-13", "2026-07-20"),
            ("La Semana De Hoy", "Semana De Hoy", "2026-07-13", "2026-07-20"),
            ("noticias de la semana de hoy", "semana de hoy", "2026-07-13", "2026-07-20"),
            ("el mes de hoy", "mes de hoy", "2026-07-01", "2026-08-01"),
            ("el año de hoy", "año de hoy", "2026-01-01", "2027-01-01"),
            ("del año de hoy", "año de hoy", "2026-01-01", "2027-01-01"),
            ("semana de hoy", "hoy", "2026-07-14", "2026-07-15"),
            ("la semana de mañana", "mañana", "2026-07-15", "2026-07-16"),
            ("la semana de ayer", "ayer", "2026-07-13", "2026-07-14"),
            ("el mes de pasado mañana", "pasado mañana", "2026-07-16", "2026-07-17"),
            ("la semana del 20 de julio", "la semana del 20 de julio", "2026-07-20", "2026-07-27"),
            ("la semana de hoy hasta el viernes", "de hoy hasta el viernes", "2026-07-14", "2026-07-18"),
        ] {
            let want = [(surface.to_owned(), day(start), day(end))];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Near a boundary, a second filter on the reference period can exclude
/// the date named in the query.
#[test]
fn relative_days_across_week_month_and_year_boundaries() {
    let mut misses = Vec::new();
    for (reference, query, surface, start, end) in [
        ("2026-07-19", "la semana de mañana", "mañana", "2026-07-20", "2026-07-21"),
        ("2026-07-19", "la semana de hoy", "semana de hoy", "2026-07-13", "2026-07-20"),
        ("2026-07-20", "la semana de ayer", "ayer", "2026-07-19", "2026-07-20"),
        ("2026-07-14", "la semana de anteayer", "anteayer", "2026-07-12", "2026-07-13"),
        ("2026-07-31", "el mes de mañana", "mañana", "2026-08-01", "2026-08-02"),
        ("2026-07-31", "el mes de hoy", "mes de hoy", "2026-07-01", "2026-08-01"),
        ("2026-12-31", "el mes de mañana", "mañana", "2027-01-01", "2027-01-02"),
        ("2026-12-31", "el año de mañana", "mañana", "2027-01-01", "2027-01-02"),
        ("2026-12-31", "el año de hoy", "año de hoy", "2026-01-01", "2027-01-01"),
        ("2027-01-01", "el año de ayer", "ayer", "2026-12-31", "2027-01-01"),
    ] {
        for lang in ["en", "es"] {
            let got = temporal(&analyzer(lang, reference), query);
            let want = [(surface.to_owned(), day(start), day(end))];
            if got != want {
                misses.push(format!("{reference} {lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        let at = DateTime::midnight(Date::parse(reference).unwrap());
        let times = TimeAnnotator::spanish().find(query, ViewId::SOURCE, Some(at));
        let got: Vec<_> = times.spans.iter().map(|(i, span)| (&query[span.range()], times.get(i).start)).collect();
        if got != [(surface, day(start))] {
            misses.push(format!("{reference} document {query:?}: got {got:?}, want {surface} at {start}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn a_range_from_today_starts_today() {
    let analyzer = analyzer("es", "2026-07-14");
    let at = DateTime::midnight(Date::parse("2026-07-14").unwrap());
    for (range, end) in [
        ("de hoy al viernes", "2026-07-18"),
        ("de hoy a mañana", "2026-07-16"),
        ("de hoy hasta el viernes", "2026-07-18"),
        ("de hoy - viernes", "2026-07-18"),
        ("de hoy ~ viernes", "2026-07-18"),
    ] {
        let query = format!("la semana {range}");
        let got = temporal(&analyzer, &query);
        assert_eq!(got, [(range.to_owned(), day("2026-07-14"), day(end))], "{query}");
        let times = TimeAnnotator::spanish().find(&query, ViewId::SOURCE, Some(at));
        let got: Vec<_> = times.spans.iter().map(|(i, span)| (&query[span.range()], times.get(i).start)).collect();
        assert_eq!(got, [(range, day("2026-07-14"))], "{query}");
    }
}

#[test]
fn a_new_paragraph_does_not_qualify_the_previous_week() {
    let analyzer = analyzer("es", "2026-07-14");
    let at = DateTime::midnight(Date::parse("2026-07-14").unwrap());
    for gap in ["\n\n", "\r\n \r\n", "\u{2029}"] {
        let query = format!("Noticias de la semana{gap}De lunes a viernes");
        assert_eq!(
            temporal(&analyzer, &query),
            [
                ("semana".to_owned(), day("2026-07-13"), day("2026-07-20")),
                ("De lunes a viernes".to_owned(), day("2026-07-13"), day("2026-07-18")),
            ],
            "{query:?}",
        );
        let times = TimeAnnotator::spanish().find(&query, ViewId::SOURCE, Some(at));
        let spans: Vec<_> = times.spans.iter().map(|(_, span)| &query[span.range()]).collect();
        assert_eq!(spans, ["semana", "De lunes a viernes"], "{query:?}");
    }
}
