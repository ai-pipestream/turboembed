//! A holiday with a relative word names its last or next date, in Spanish
//! as in English `last christmas`: `la navidad pasada` is the last
//! Christmas. Reference date Tuesday 2026-07-14; Easter 2026 is April 5 and
//! Easter 2027 March 28.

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

fn check(langs: &[&str], cases: &[(&str, &str, &str, &str)]) {
    let mut misses = Vec::new();
    for lang in langs {
        let analyzer = analyzer(lang);
        for &(query, surface, start, end) in cases {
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
fn spanish_holiday_with_a_past_word_is_the_last_one() {
    check(
        &["en", "es", "nl"],
        &[
            ("la navidad pasada", "navidad pasada", "2025-12-25", "2025-12-26"),
            ("La Navidad Pasada", "Navidad Pasada", "2025-12-25", "2025-12-26"),
            ("la navidad\npasada", "navidad\npasada", "2025-12-25", "2025-12-26"),
            ("la pasada navidad", "pasada navidad", "2025-12-25", "2025-12-26"),
            ("la navidad anterior", "navidad anterior", "2025-12-25", "2025-12-26"),
            ("la pascua pasada", "pascua pasada", "2026-04-05", "2026-04-06"),
            ("el viernes santo pasado", "viernes santo pasado", "2026-04-03", "2026-04-04"),
            ("el jueves santo pasado", "jueves santo pasado", "2026-04-02", "2026-04-03"),
            ("el día de año nuevo pasado", "día de año nuevo pasado", "2026-01-01", "2026-01-02"),
            ("el lunes de pascua pasado", "lunes de pascua pasado", "2026-04-06", "2026-04-07"),
            ("la última semana santa", "última semana santa", "2026-03-29", "2026-04-06"),
            ("semana santa pasada", "semana santa pasada", "2026-03-29", "2026-04-06"),
            ("la semana santa pasada", "semana santa pasada", "2026-03-29", "2026-04-06"),
        ],
    );
}

#[test]
fn spanish_holiday_with_a_next_word_is_the_next_one() {
    check(
        &["en", "es", "nl"],
        &[
            ("la próxima navidad", "próxima navidad", "2026-12-25", "2026-12-26"),
            ("la navidad que viene", "navidad que viene", "2026-12-25", "2026-12-26"),
            ("la navidad siguiente", "navidad siguiente", "2026-12-25", "2026-12-26"),
            ("el próximo viernes santo", "próximo viernes santo", "2027-03-26", "2027-03-27"),
            ("el viernes santo que viene", "viernes santo que viene", "2027-03-26", "2027-03-27"),
            ("la próxima semana santa", "próxima semana santa", "2027-03-21", "2027-03-29"),
            ("la semana santa que viene", "semana santa que viene", "2027-03-21", "2027-03-29"),
            // Neighbours keep their reading.
            ("la navidad", "navidad", "2026-12-25", "2026-12-26"),
            ("semana santa", "semana santa", "2027-03-21", "2027-03-29"),
            ("la navidad del año pasado", "navidad del año pasado", "2025-12-25", "2025-12-26"),
            ("el lunes pasado", "lunes pasado", "2026-07-06", "2026-07-07"),
            ("la semana pasada", "la semana pasada", "2026-07-06", "2026-07-13"),
        ],
    );
}

#[test]
fn dutch_and_english_holiday_with_a_relative_word() {
    check(
        &["nl"],
        &[
            ("vorige kerst", "vorige kerst", "2025-12-25", "2025-12-26"),
            ("volgende kerst", "volgende kerst", "2026-12-25", "2026-12-26"),
            ("vorige pasen", "vorige pasen", "2026-04-05", "2026-04-06"),
        ],
    );
    check(
        &["en"],
        &[
            ("last christmas", "last christmas", "2025-12-25", "2025-12-26"),
            ("next easter", "next easter", "2027-03-28", "2027-03-29"),
        ],
    );
}
