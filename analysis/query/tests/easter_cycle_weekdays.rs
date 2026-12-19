//! A weekday that heads the name of a day of the Easter cycle (`jueves
//! santo`, `miércoles de ceniza`, Dutch `witte donderdag`) names that day,
//! not this week's weekday. Reference date Tuesday 2026-07-14; Easter 2027
//! is March 28 and Easter 2028 April 16.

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
fn spanish_easter_cycle_days_read_their_dates() {
    check(
        &["en", "es", "nl"],
        &[
            ("miércoles de ceniza", "miércoles de ceniza", "2027-02-10", "2027-02-11"),
            ("Miércoles de Ceniza", "Miércoles de Ceniza", "2027-02-10", "2027-02-11"),
            ("miercoles de ceniza", "miercoles de ceniza", "2027-02-10", "2027-02-11"),
            ("martes de carnaval", "martes de carnaval", "2027-02-09", "2027-02-10"),
            ("domingo de ramos", "domingo de ramos", "2027-03-21", "2027-03-22"),
            ("el jueves santo", "jueves santo", "2027-03-25", "2027-03-26"),
            ("sábado santo", "sábado santo", "2027-03-27", "2027-03-28"),
            ("domingo de resurrección", "domingo de resurrección", "2027-03-28", "2027-03-29"),
            ("domingo de pascua", "domingo de pascua", "2027-03-28", "2027-03-29"),
            ("lunes de pascua", "lunes de pascua", "2027-03-29", "2027-03-30"),
            ("misa del jueves\nsanto", "jueves\nsanto", "2027-03-25", "2027-03-26"),
            ("jueves santo 2028", "jueves santo 2028", "2028-04-13", "2028-04-14"),
            ("miércoles de ceniza de 2028", "miércoles de ceniza de 2028", "2028-03-01", "2028-03-02"),
            ("el próximo jueves santo", "próximo jueves santo", "2027-03-25", "2027-03-26"),
            // Neighbours keep their reading.
            ("viernes santo", "viernes santo", "2027-03-26", "2027-03-27"),
            ("el jueves", "jueves", "2026-07-16", "2026-07-17"),
            ("el lunes", "lunes", "2026-07-20", "2026-07-21"),
        ],
    );
}

#[test]
fn dutch_easter_cycle_days_read_their_dates() {
    check(
        &["nl"],
        &[
            ("witte donderdag", "witte donderdag", "2027-03-25", "2027-03-26"),
            ("Witte Donderdag", "Witte Donderdag", "2027-03-25", "2027-03-26"),
            ("stille zaterdag", "stille zaterdag", "2027-03-27", "2027-03-28"),
            ("witte donderdag 2028", "witte donderdag 2028", "2028-04-13", "2028-04-14"),
            // Neighbours keep their reading.
            ("goede vrijdag", "goede vrijdag", "2027-03-26", "2027-03-27"),
            ("donderdag", "donderdag", "2026-07-16", "2026-07-17"),
            ("zaterdag", "zaterdag", "2026-07-18", "2026-07-19"),
        ],
    );
}
