//! A holiday with a relative word names its last or next date, in Spanish
//! as in English `last christmas`: `la navidad pasada` is the last
//! Christmas. Reference date Tuesday 2026-07-14; Easter 2026 is April 5 and
//! Easter 2027 March 28.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    analyzer_at(lang, Date::new(2026, 7, 14).unwrap())
}

fn analyzer_at(lang: &str, reference: Date) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap()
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

/// A year said after the holiday names it: the relative word joins the
/// filter and moves nothing, so `la próxima navidad de 2027` is Christmas
/// 2027 and never Christmas 2026 beside the year 2027.
#[test]
fn a_year_after_a_relative_holiday_names_it() {
    check(
        &["en", "es"],
        &[
            ("la próxima navidad de 2027", "próxima navidad de 2027", "2027-12-25", "2027-12-26"),
            ("la próxima navidad 2027", "próxima navidad 2027", "2027-12-25", "2027-12-26"),
            ("próxima navidad, 2027", "próxima navidad, 2027", "2027-12-25", "2027-12-26"),
            ("la pasada navidad de 2024", "pasada navidad de 2024", "2024-12-25", "2024-12-26"),
            ("el próximo halloween de 2028", "próximo halloween de 2028", "2028-10-31", "2028-11-01"),
            ("el próximo viernes santo de 2028", "próximo viernes santo de 2028", "2028-04-14", "2028-04-15"),
            ("próximo año nuevo 2028", "próximo año nuevo 2028", "2028-01-01", "2028-01-02"),
            // With no relative word the year reads as before.
            ("la navidad de 2027", "navidad de 2027", "2027-12-25", "2027-12-26"),
        ],
    );
    check(
        &["en", "es", "nl"],
        &[
            ("la próxima semana santa de 2028", "próxima semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("próxima semana santa 2028", "próxima semana santa 2028", "2028-04-09", "2028-04-17"),
            ("proxima semana santa de 2028", "proxima semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("ultima semana santa de 2028", "ultima semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("anterior semana santa de 2020", "anterior semana santa de 2020", "2020-04-05", "2020-04-13"),
            ("siguiente semana santa de 2028", "siguiente semana santa de 2028", "2028-04-09", "2028-04-17"),
        ],
    );
}

/// Only a next or last word before Holy Week joins its year. `esta` stays
/// outside, the word after the week keeps its own reading beside a year
/// (as `la navidad pasada de 2028` does), and a comma or a full stop ends
/// the name.
#[test]
fn holy_week_takes_its_year_only_with_a_next_or_last_word_before_it() {
    check(
        &["en", "es", "nl"],
        &[
            ("La Próxima Semana Santa De 2028", "Próxima Semana Santa De 2028", "2028-04-09", "2028-04-17"),
            ("la pasada semana santa de 2024", "pasada semana santa de 2024", "2024-03-24", "2024-04-01"),
            ("la última semana santa de 2025", "última semana santa de 2025", "2025-04-13", "2025-04-21"),
            ("esta semana santa de 2028", "semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("la semana santa de 2028", "semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("la próxima, semana santa de 2028", "semana santa de 2028", "2028-04-09", "2028-04-17"),
            ("la próxima semana santa", "próxima semana santa", "2027-03-21", "2027-03-29"),
        ],
    );
    let year = || row("2028", "2028-01-01", "2029-01-01");
    let next = |surface| row(surface, "2027-03-21", "2027-03-29");
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("la semana santa pasada de 2028", vec![row("semana santa pasada", "2026-03-29", "2026-04-06"), year()]),
            ("la semana santa que viene de 2028", vec![next("semana santa que viene"), year()]),
            ("la próxima semana santa. De 2028", vec![next("próxima semana santa"), year()]),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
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

/// English `past` before a holiday is most often the preposition, as in
/// `stay past easter`, so it stays outside and the holiday keeps its bare
/// reading; only Dutch `afgelopen` names the last one.
#[test]
fn english_past_before_a_holiday_is_the_preposition() {
    check(
        &["en"],
        &[
            ("past christmas", "christmas", "2026-12-25", "2026-12-26"),
            ("open past christmas", "christmas", "2026-12-25", "2026-12-26"),
            ("deadline extended past christmas", "christmas", "2026-12-25", "2026-12-26"),
            ("stay past easter", "easter", "2027-03-28", "2027-03-29"),
        ],
    );
}

type Rows = Vec<(String, Option<i64>, Option<i64>)>;

fn row(surface: &str, start: &str, end: &str) -> (String, Option<i64>, Option<i64>) {
    (surface.to_owned(), day(start), day(end))
}

/// `anterior a` and `siguiente a` relate the holiday to what follows, as
/// they relate a period (`el año anterior a la boda`): the holiday keeps
/// its bare reading, the word stays outside, and no two filters share it.
#[test]
fn a_relative_word_with_a_complement_stays_outside_the_holiday() {
    let christmas = || vec![row("navidad", "2026-12-25", "2026-12-26")];
    let holy_week = || row("semana santa", "2027-03-21", "2027-03-29");
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("la navidad anterior a la boda", christmas()),
            ("la navidad anterior al viaje", christmas()),
            ("la navidad siguiente a la boda", christmas()),
            ("la semana santa anterior a la boda", vec![holy_week()]),
            ("el viernes santo anterior a la boda", vec![row("viernes santo", "2027-03-26", "2027-03-27")]),
            (
                "la semana santa anterior de 2020",
                vec![holy_week(), ("anterior de 2020".to_owned(), None, day("2020-01-01"))],
            ),
            // With no complement the word names the last or next one.
            ("la navidad anterior", vec![row("navidad anterior", "2025-12-25", "2025-12-26")]),
            ("la navidad siguiente", vec![row("navidad siguiente", "2026-12-25", "2026-12-26")]),
            (
                "la navidad pasada de 2028",
                vec![row("navidad pasada", "2025-12-25", "2025-12-26"), row("2028", "2028-01-01", "2029-01-01")],
            ),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `que viene` reaches the grammar with a holiday whose name is no trigger
/// (`halloween`) or is longer than a window's reach (`día de san
/// valentín`), so on the holiday itself the query reads next year's, as
/// the grammar does. `viene` as a plain verb opens no filter.
#[test]
fn que_viene_reaches_a_holiday_that_is_no_trigger_or_long() {
    let july = Date::new(2026, 7, 14).unwrap();
    let cases: [(Date, &str, Rows); 12] = [
        (
            Date::new(2026, 10, 31).unwrap(),
            "halloween que viene",
            vec![row("halloween que viene", "2027-10-31", "2027-11-01")],
        ),
        (july, "halloween que viene", vec![row("halloween que viene", "2026-10-31", "2026-11-01")]),
        (july, "fiesta de halloween que viene", vec![row("halloween que viene", "2026-10-31", "2026-11-01")]),
        (
            Date::new(2027, 2, 14).unwrap(),
            "el día de san valentín que viene",
            vec![row("día de san valentín que viene", "2028-02-14", "2028-02-15")],
        ),
        (
            Date::new(2027, 5, 1).unwrap(),
            "día internacional de los trabajadores que viene",
            vec![row("día internacional de los trabajadores que viene", "2028-05-01", "2028-05-02")],
        ),
        (july, "día de san patricio que viene", vec![row("día de san patricio que viene", "2027-03-17", "2027-03-18")]),
        (july, "día de la tierra que viene", vec![row("día de la tierra que viene", "2027-04-22", "2027-04-23")]),
        (
            july,
            "día de la independencia que viene",
            vec![row("día de la independencia que viene", "2027-07-04", "2027-07-05")],
        ),
        // Neighbours keep their reading.
        (july, "la semana que viene", vec![row("la semana que viene", "2026-07-20", "2026-07-27")]),
        (july, "el tren que viene de madrid", vec![]),
        (july, "viene mañana", vec![row("mañana", "2026-07-15", "2026-07-16")]),
        (july, "halloween", vec![row("halloween", "2026-10-31", "2026-11-01")]),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        for (reference, query, want) in &cases {
            let got = temporal(&analyzer_at(lang, *reference), query);
            if got != *want {
                misses.push(format!("{lang} at {reference:?} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Next to a relative word `año nuevo` is New Year's Day, last or next,
/// as the grammar reads it, and not a whole year with `nuevo` left over.
/// Alone it stays out of a query, and another calendar's new year is none
/// of ours.
#[test]
fn a_relative_word_makes_ano_nuevo_the_day() {
    let (last, next) = (("2026-01-01", "2026-01-02"), ("2027-01-01", "2027-01-02"));
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("el próximo año nuevo", vec![row("próximo año nuevo", next.0, next.1)]),
            ("próximo año nuevo", vec![row("próximo año nuevo", next.0, next.1)]),
            ("año nuevo que viene", vec![row("año nuevo que viene", next.0, next.1)]),
            ("año nuevo próximo", vec![row("año nuevo próximo", next.0, next.1)]),
            ("el año nuevo pasado", vec![row("año nuevo pasado", last.0, last.1)]),
            ("año nuevo pasado", vec![row("año nuevo pasado", last.0, last.1)]),
            ("el pasado año nuevo", vec![row("pasado año nuevo", last.0, last.1)]),
            ("último año nuevo", vec![row("último año nuevo", last.0, last.1)]),
            ("Año Nuevo Pasado", vec![row("Año Nuevo Pasado", last.0, last.1)]),
            // Neighbours keep their reading.
            ("año nuevo", vec![]),
            ("feliz año nuevo", vec![]),
            ("año nuevo chino pasado", vec![]),
            ("el próximo año", vec![row("el próximo año", "2027-01-01", "2028-01-01")]),
            ("el próximo año nuevo chino", vec![row("el próximo año", "2027-01-01", "2028-01-01")]),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        // A relative word with a complement relates the name to what
        // follows and changes nothing about it.
        let (related, alone) = ("el año nuevo anterior a la boda", "el año nuevo");
        if temporal(&analyzer, related) != temporal(&analyzer, alone) {
            misses.push(format!("{lang} {related:?}: got {:?}, want as {alone:?}", temporal(&analyzer, related)));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn dutch_past_and_coming_words_before_a_holiday() {
    check(
        &["nl"],
        &[
            ("afgelopen kerst", "afgelopen kerst", "2025-12-25", "2025-12-26"),
            ("Afgelopen Kerst", "Afgelopen Kerst", "2025-12-25", "2025-12-26"),
            ("afgelopen\nkerst", "afgelopen\nkerst", "2025-12-25", "2025-12-26"),
            ("afgelopen pasen", "afgelopen pasen", "2026-04-05", "2026-04-06"),
            ("komende kerst", "komende kerst", "2026-12-25", "2026-12-26"),
            ("aankomende kerst", "aankomende kerst", "2026-12-25", "2026-12-26"),
            ("aanstaande pasen", "aanstaande pasen", "2027-03-28", "2027-03-29"),
        ],
    );
}

#[test]
fn english_past_and_coming_words_before_a_holiday() {
    check(
        &["en"],
        &[
            ("coming christmas", "coming christmas", "2026-12-25", "2026-12-26"),
            ("upcoming easter", "upcoming easter", "2027-03-28", "2027-03-29"),
        ],
    );
}

/// A year said after the holiday names it in Dutch and English too, as in
/// Spanish: `afgelopen kerst 2024` is Christmas 2024 with the word inside
/// the filter, never Christmas 2025 beside the whole year 2024.
#[test]
fn a_year_after_a_dutch_or_english_relative_holiday_names_it() {
    check(
        &["nl"],
        &[
            ("afgelopen kerst 2024", "afgelopen kerst 2024", "2024-12-25", "2024-12-26"),
            ("de afgelopen kerst van 2024", "afgelopen kerst van 2024", "2024-12-25", "2024-12-26"),
            ("komende pasen 2028", "komende pasen 2028", "2028-04-16", "2028-04-17"),
            ("komende kerst, 2027", "komende kerst, 2027", "2027-12-25", "2027-12-26"),
            ("aanstaande kerst 2027", "aanstaande kerst 2027", "2027-12-25", "2027-12-26"),
            ("vorige pasen 2020", "vorige pasen 2020", "2020-04-12", "2020-04-13"),
            ("volgende kerst 2028", "volgende kerst 2028", "2028-12-25", "2028-12-26"),
            // `deze` moves nothing and stays outside; with no year the
            // word moves the holiday as before.
            ("deze kerst 2024", "kerst 2024", "2024-12-25", "2024-12-26"),
            ("kerst 2024", "kerst 2024", "2024-12-25", "2024-12-26"),
            ("afgelopen kerst", "afgelopen kerst", "2025-12-25", "2025-12-26"),
        ],
    );
    check(
        &["en"],
        &[
            ("last christmas 2024", "last christmas 2024", "2024-12-25", "2024-12-26"),
            ("past christmas 2024", "christmas 2024", "2024-12-25", "2024-12-26"),
            ("next easter 2028", "next easter 2028", "2028-04-16", "2028-04-17"),
            ("upcoming easter 2028", "upcoming easter 2028", "2028-04-16", "2028-04-17"),
            ("next christmas of 2027", "next christmas of 2027", "2027-12-25", "2027-12-26"),
            ("last halloween, 2024", "last halloween, 2024", "2024-10-31", "2024-11-01"),
            ("this christmas 2024", "christmas 2024", "2024-12-25", "2024-12-26"),
            ("last christmas", "last christmas", "2025-12-25", "2025-12-26"),
        ],
    );
    // In Spanish a holiday that has its year takes no word after it.
    check(
        &["en", "es", "nl"],
        &[
            ("la navidad de 2028 pasada", "navidad de 2028", "2028-12-25", "2028-12-26"),
            ("la navidad de 2028 que viene", "navidad de 2028", "2028-12-25", "2028-12-26"),
            ("el viernes santo de 2028 pasado", "viernes santo de 2028", "2028-04-14", "2028-04-15"),
        ],
    );
}

/// The plural relative words count as the singular ones do, as in the
/// grammar. A relative word across a comma or a full stop is another
/// clause's: it does not make a bare `año nuevo` the day, and a complement
/// after the stop relates nothing.
#[test]
fn ano_nuevo_takes_plural_words_and_stops_at_punctuation() {
    let (last, next) = (("2026-01-01", "2026-01-02"), ("2027-01-01", "2027-01-02"));
    let one = |surface: &str, days: (&str, &str)| vec![row(surface, days.0, days.1)];
    let last_year = || vec![row("el año pasado", "2025-01-01", "2026-01-01")];
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("el año nuevo pasados", one("año nuevo pasados", last)),
            ("el año nuevo pasadas", one("año nuevo pasadas", last)),
            ("los próximos año nuevo", one("próximos año nuevo", next)),
            ("los anteriores año nuevo", one("anteriores año nuevo", last)),
            ("año nuevo próximos", one("año nuevo próximos", next)),
            ("año nuevo próximas", one("año nuevo próximas", next)),
            ("año nuevo últimos", one("año nuevo últimos", last)),
            ("año nuevo últimas", one("año nuevo últimas", last)),
            ("año nuevo siguientes", one("año nuevo siguientes", next)),
            ("año nuevo anteriores", one("año nuevo anteriores", last)),
            // Another clause's word admits nothing.
            ("el año pasado, año nuevo", last_year()),
            ("el año pasado. Año nuevo", last_year()),
            ("la semana pasada. año nuevo", vec![row("la semana pasada", "2026-07-06", "2026-07-13")]),
            ("feliz año nuevo. pasado mañana viajamos", vec![row("pasado mañana", "2026-07-16", "2026-07-17")]),
            ("el próximo, año nuevo", vec![]),
            ("año nuevo, que viene", vec![]),
            ("año nuevo que, viene", vec![]),
            // After a stop the next words are no complement of the word.
            ("el año nuevo anterior. a la boda fuimos", one("año nuevo anterior", last)),
            ("el año nuevo anterior, a la boda fuimos", one("año nuevo anterior", last)),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        // A plural word with a complement relates the name as the singular does.
        let (related, alone) = ("el año nuevo anteriores a la boda", "el año nuevo");
        if temporal(&analyzer, related) != temporal(&analyzer, alone) {
            misses.push(format!("{lang} {related:?}: got {:?}, want as {alone:?}", temporal(&analyzer, related)));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A relative word after a holiday that heads a unit, weekday or day word
/// (`navidad próximo año`, `el viernes santo pasado mañana`) opens the next
/// time phrase, so the holiday stays as it reads alone.
#[test]
fn a_relative_word_before_a_unit_opens_the_next_phrase() {
    let analyzer = analyzer("es");
    let next_week = || row("próxima semana", "2026-07-20", "2026-07-27");
    let mut misses = Vec::new();
    for (query, want) in [
        (
            "navidad próximo año",
            vec![row("navidad", "2026-12-25", "2026-12-26"), row("próximo año", "2027-01-01", "2028-01-01")],
        ),
        ("halloween próxima semana", vec![row("halloween", "2026-10-31", "2026-11-01"), next_week()]),
        (
            "navidad siguiente semana",
            vec![row("navidad", "2026-12-25", "2026-12-26"), row("siguiente semana", "2026-07-20", "2026-07-27")],
        ),
        (
            "navidad pasada semana",
            vec![row("navidad", "2026-12-25", "2026-12-26"), row("pasada semana", "2026-07-06", "2026-07-13")],
        ),
        (
            "semana santa próximo año",
            vec![row("semana santa", "2027-03-21", "2027-03-29"), row("próximo año", "2027-01-01", "2028-01-01")],
        ),
        (
            "el viernes santo pasado mañana",
            vec![row("viernes santo", "2027-03-26", "2027-03-27"), row("pasado mañana", "2026-07-16", "2026-07-17")],
        ),
    ] {
        let got = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("es {query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The relative word stays the holiday's when the unit or weekday after it
/// is in the next paragraph, or does not agree with it, so nothing else can
/// take it: `la navidad pasada día 3` is last Christmas with `día 3` free.
#[test]
fn a_relative_word_keeps_its_holiday_past_a_paragraph_or_before_a_disagreeing_unit() {
    let analyzer = analyzer("es");
    let last_christmas = || row("navidad pasada", "2025-12-25", "2025-12-26");
    let mut misses = Vec::new();
    for (query, want) in [
        ("la navidad pasada\n\nsemana de ofertas", vec![last_christmas()]),
        ("la navidad pasada\n\nlunes", vec![last_christmas(), row("lunes", "2026-07-20", "2026-07-21")]),
        (
            "halloween próximo\n\nviernes",
            vec![row("halloween próximo", "2026-10-31", "2026-11-01"), row("viernes", "2026-07-17", "2026-07-18")],
        ),
        (
            "el viernes santo pasado\n\nmañana",
            vec![row("viernes santo pasado", "2026-04-03", "2026-04-04"), row("mañana", "2026-07-15", "2026-07-16")],
        ),
        ("la semana santa pasada\n\naño de crisis", vec![row("semana santa pasada", "2026-03-29", "2026-04-06")]),
        ("la navidad pasada día 3", vec![last_christmas()]),
        ("la navidad pasada días después", vec![last_christmas()]),
        ("la navidad pasada semanas después", vec![last_christmas()]),
        ("la Navidad Pasada Año", vec![row("Navidad Pasada", "2025-12-25", "2025-12-26")]),
        ("la navidad pasada lunes", vec![last_christmas(), row("lunes", "2026-07-20", "2026-07-21")]),
        ("la semana santa pasada año de crisis", vec![row("semana santa pasada", "2026-03-29", "2026-04-06")]),
        // Agreeing words in one paragraph still open the next phrase, so
        // `próximos` is not the holiday's.
        ("navidad próximos meses", vec![row("navidad", "2026-12-25", "2026-12-26")]),
        (
            "navidad próximos lunes",
            vec![row("navidad", "2026-12-25", "2026-12-26"), row("próximos lunes", "2026-07-20", "2026-07-21")],
        ),
    ] {
        let got = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("es {query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
