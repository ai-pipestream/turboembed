//! A Spanish `el día` or `del día` followed by `de` or `del` and a word
//! names a day of its own (`el día de la madre`), not the reference day.
//! A name the grammar does not know stays free text. Reference date
//! Tuesday 2026-07-14.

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
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for query in [
            "regalos del día de la madre",
            "regalos el día de la madre",
            "el día de la madre",
            "Regalos Del Día De La Madre",
            "regalos del dia de la madre",
            "ofertas del día del padre",
            "el día del niño",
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
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("periódico del día de hoy", "del día de hoy", "2026-07-14", "2026-07-15"),
            ("el día de mañana", "el día de mañana", "2026-07-15", "2026-07-16"),
            ("el día de ayer", "el día de ayer", "2026-07-13", "2026-07-14"),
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
