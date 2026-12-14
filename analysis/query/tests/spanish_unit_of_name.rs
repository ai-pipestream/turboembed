//! A Spanish `el año`, `el mes` or `la semana` followed by `de` or `del`
//! is the year, month or week of what follows (`el año de la pandemia`,
//! `la semana de la moda`, `el mes de julio`), not the reference's own.
//! A name the grammar does not know stays free text; one it knows reads on
//! its own. Reference date Tuesday 2026-07-14.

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
fn a_unit_of_an_unknown_name_is_not_the_reference_s() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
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
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("el mes de julio", "julio", "2026-07-01", "2026-08-01"),
            ("el mes de mayo", "mayo", "2027-05-01", "2027-06-01"),
            ("el mes de marzo de 2027", "marzo de 2027", "2027-03-01", "2027-04-01"),
            ("el año de 2020", "2020", "2020-01-01", "2021-01-01"),
            // Neighbours keep their reading.
            ("el año", "año", "2026-01-01", "2027-01-01"),
            ("la semana", "semana", "2026-07-13", "2026-07-20"),
            ("el año pasado", "el año pasado", "2025-01-01", "2026-01-01"),
            ("la semana del 5 de julio", "la semana del 5 de julio", "2027-07-05", "2027-07-12"),
            ("mes de julio", "julio", "2026-07-01", "2026-08-01"),
            ("el día de mañana", "el día de mañana", "2026-07-15", "2026-07-16"),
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

/// `la semana de hoy` is this week: before `hoy` the unit is the reference's
/// own, read as one filter. Before another day word the unit keeps its
/// reading beside the day's (`la semana de mañana`).
#[test]
fn a_unit_of_a_day_word_keeps_the_reference_s() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("la semana de hoy", vec![("semana de hoy", "2026-07-13", "2026-07-20")]),
            ("La Semana De Hoy", vec![("Semana De Hoy", "2026-07-13", "2026-07-20")]),
            ("noticias de la semana de hoy", vec![("semana de hoy", "2026-07-13", "2026-07-20")]),
            ("el mes de hoy", vec![("mes de hoy", "2026-07-01", "2026-08-01")]),
            ("el año de hoy", vec![("año de hoy", "2026-01-01", "2027-01-01")]),
            (
                "la semana de mañana",
                vec![("semana", "2026-07-13", "2026-07-20"), ("mañana", "2026-07-15", "2026-07-16")],
            ),
            ("la semana de ayer", vec![("semana", "2026-07-13", "2026-07-20"), ("ayer", "2026-07-13", "2026-07-14")]),
            (
                "el mes de pasado mañana",
                vec![("mes", "2026-07-01", "2026-08-01"), ("pasado mañana", "2026-07-16", "2026-07-17")],
            ),
            // A date after `de` keeps its own reading.
            ("la semana del 20 de julio", vec![("la semana del 20 de julio", "2026-07-20", "2026-07-27")]),
        ] {
            let want: Vec<_> = want.into_iter().map(|(s, a, b)| (s.to_owned(), day(a), day(b))).collect();
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
