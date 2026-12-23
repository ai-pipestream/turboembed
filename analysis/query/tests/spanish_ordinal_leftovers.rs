//! Spanish ordinals in queries: a feminine `<digits>a` is the ordinal,
//! never an a.m. clock (`1a edición`, `la 5a`); a dotted abbreviation
//! reads like its plain form (`1.º de julio`, `1.ª de julio`); a
//! compound ordinal day reads whole (`el trigésimo primero de julio`);
//! a bare half names the next one, as a bare quarter does; and a quarter
//! before `de` or `del` with no year stays unread.
//! Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn day(d: &str) -> (Option<i64>, Option<i64>) {
    let start = local(&format!("{d}T00:00"));
    (Some(start), Some(start + 86_400))
}

type TemporalRows = Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)>;

/// Every temporal filter of `query` and its free text.
fn read(analyzer: &OnePassQueryAnalyzer, query: &str) -> (TemporalRows, String) {
    let plan = analyzer.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (filters, plan.free_text)
}

#[test]
fn spanish_years_and_quarters_form_one_inclusive_range() {
    for lang in ["es", "en", "nl"] {
        let analyzer = analyzer(lang);
        for (phrase, start, end) in [
            ("del 2019 al 2020", "2019-01-01", "2021-01-01"),
            ("de 2019 a 2020", "2019-01-01", "2021-01-01"),
            ("entre 2019 y 2020", "2019-01-01", "2021-01-01"),
            ("desde 2019 hasta 2020", "2019-01-01", "2021-01-01"),
            ("del T1 2020 al T2 2020", "2020-01-01", "2020-07-01"),
            ("entre t4 2019 y t1 2020", "2019-10-01", "2020-04-01"),
            ("T3 2020", "2020-07-01", "2020-10-01"),
            ("2020 T3", "2020-07-01", "2020-10-01"),
        ] {
            for prefix in ["", "informes "] {
                let query = format!("{prefix}{phrase}");
                let want = vec![(phrase.to_owned(), QueryComparisonOp::Range, day(start).0, day(end).0)];
                assert_eq!(read(&analyzer, &query), (want, prefix.trim().into()), "{lang} {query}");
            }
        }
        for query in ["2019 y 2020", "de 2019 a\n\n2020"] {
            assert_eq!(read(&analyzer, query).0.len(), 2, "{lang} {query}");
        }
    }
}

#[test]
fn digit_a_is_the_ordinal_never_a_clock() {
    use QueryComparisonOp::Range;
    let es = analyzer("es");
    let mayo = (Some(local("2027-05-01T00:00")), Some(local("2027-06-01T00:00")));
    let julio = (Some(local("2026-07-01T00:00")), Some(local("2026-08-01T00:00")));
    let mut misses = Vec::new();
    for (query, filters, free) in [
        ("1a edición", vec![], "1a edición".to_owned()),
        ("2a quincena de mayo", vec![("mayo".to_owned(), Range, mayo.0, mayo.1)], "2a quincena".to_owned()),
        ("la 1a edición de julio", vec![("julio".to_owned(), Range, julio.0, julio.1)], "1a edición".to_owned()),
        ("la 5a", vec![], "5a".to_owned()),
        ("1a", vec![], "1a".to_owned()),
        (
            "1a semana de julio",
            vec![(
                "1a semana de julio".to_owned(),
                Range,
                Some(local("2026-06-29T00:00")),
                Some(local("2026-07-06T00:00")),
            )],
            "".to_owned(),
        ),
        ("1a de julio", vec![("julio".to_owned(), Range, julio.0, julio.1)], "1a".to_owned()),
        ("5a de mayo", vec![("mayo".to_owned(), Range, mayo.0, mayo.1)], "5a".to_owned()),
    ] {
        let (got, free_got) = read(&es, query);
        if got != filters || free_got != free {
            misses.push(format!("{query}: got ({got:?}, {free_got:?}), want ({filters:?}, {free:?})"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `1p` is no Spanish ordinal, so the English p.m. clock still stands.
#[test]
fn digit_p_keeps_its_clock() {
    let es = analyzer("es");
    let (got, free) = read(&es, "1p");
    assert_eq!(
        got,
        vec![(
            "1p".to_owned(),
            QueryComparisonOp::Range,
            Some(local("1970-01-01T13:00")),
            Some(local("1970-01-01T14:00"))
        )]
    );
    assert_eq!(free, "");
}

#[test]
fn dotted_ordinal_abbreviation_reads_like_the_plain_form() {
    use QueryComparisonOp::Range;
    let es = analyzer("es");
    let first = day("2027-07-01");
    let julio = (Some(local("2026-07-01T00:00")), Some(local("2026-08-01T00:00")));
    let mut misses = Vec::new();
    for (query, surface) in [
        ("1.º de julio", "1.º de julio"),
        ("el 1.º de julio", "1.º de julio"),
        ("1º de julio", "1º de julio"),
        ("1o de julio", "1o de julio"),
    ] {
        let (got, free) = read(&es, query);
        let want = vec![(surface.to_owned(), Range, first.0, first.1)];
        if got != want || !free.is_empty() {
            misses.push(format!("{query}: got ({got:?}, {free:?}), want ({want:?}, \"\")"));
        }
    }
    // Feminine ordinals name no day: dotted and plain forms alike read the
    // month alone and leave the ordinal in free text.
    for (query, free_want) in [("1.ª de julio", "1 ª"), ("1ª de julio", "1ª"), ("1ra de julio", "1ra")] {
        let (got, free) = read(&es, query);
        let want = vec![("julio".to_owned(), Range, julio.0, julio.1)];
        if got != want || free != free_want {
            misses.push(format!("{query}: got ({got:?}, {free:?}), want ({want:?}, {free_want:?})"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The digits of a dotted ordinal are never an hour, though `la <n>`
/// beside a time word reads as one: the reading is the plain twin's
/// (`la 2ª quincena de mayo`), in the Spanish and the default profile.
#[test]
fn dotted_ordinal_before_a_time_word_is_no_hour() {
    use QueryComparisonOp::Range;
    let mayo = (Some(local("2027-05-01T00:00")), Some(local("2027-06-01T00:00")));
    let julio = (Some(local("2026-07-01T00:00")), Some(local("2026-08-01T00:00")));
    let y2025 = (Some(local("2025-01-01T00:00")), Some(local("2026-01-01T00:00")));
    let mut misses = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, filters) in [
            ("la 2.ª quincena de mayo", vec![("mayo".to_owned(), Range, mayo.0, mayo.1)]),
            ("la 2ª quincena de mayo", vec![("mayo".to_owned(), Range, mayo.0, mayo.1)]),
            ("en la 2.ª quincena de mayo", vec![("mayo".to_owned(), Range, mayo.0, mayo.1)]),
            ("la 1.ª quincena de julio", vec![("julio".to_owned(), Range, julio.0, julio.1)]),
            ("la 2.ª tarde de julio", vec![("julio".to_owned(), Range, julio.0, julio.1)]),
            ("la 7.ª noche de julio", vec![("julio".to_owned(), Range, julio.0, julio.1)]),
            ("la 11.ª semana de 2025", vec![("2025".to_owned(), Range, y2025.0, y2025.1)]),
            ("la 2.ª semana", vec![]),
            ("la 12.ª semana", vec![]),
            ("la 1.ª hora", vec![]),
            ("la 2.ª hora de la tarde", vec![]),
            ("la 3.ª noche", vec![]),
            ("la 2.ª década", vec![]),
            ("las 3.º horas", vec![]),
        ] {
            let (got, _) = read(&analyzer, query);
            if got != filters {
                misses.push(format!("[{lang}] {query}: got {got:?}, want {filters:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The hour guard leaves alone a real clock, a dotted ordinal that heads
/// a date, and a day whose figure carries the mark (`julio 1.º`).
#[test]
fn dotted_ordinal_guard_keeps_clocks_and_dates() {
    use QueryComparisonOp::Range;
    let week = (Some(local("2027-05-10T00:00")), Some(local("2027-05-17T00:00")));
    let half = (Some(local("2020-07-01T00:00")), Some(local("2021-01-01T00:00")));
    let five_pm = (Some(local("1970-01-01T17:00")), Some(local("1970-01-01T18:00")));
    let first = day("2027-07-01");
    let mut misses = Vec::new();
    for lang in ["es", "en"] {
        let analyzer = analyzer(lang);
        for (query, filters) in [
            ("la 2.ª semana de mayo", vec![("la 2.ª semana de mayo".to_owned(), Range, week.0, week.1)]),
            ("el 2.º semestre de 2020", vec![("el 2.º semestre de 2020".to_owned(), Range, half.0, half.1)]),
            ("reunión a las 5 p.m.", vec![("5 p.m.".to_owned(), Range, five_pm.0, five_pm.1)]),
            ("julio 1.º", vec![("julio 1".to_owned(), Range, first.0, first.1)]),
        ] {
            let (got, _) = read(&analyzer, query);
            if got != filters {
                misses.push(format!("[{lang}] {query}: got {got:?}, want {filters:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn compound_ordinal_day_reads_whole() {
    use QueryComparisonOp::Range;
    let es = analyzer("es");
    let mut misses = Vec::new();
    for (query, surface, date) in [
        ("el trigésimo primero de julio", "trigésimo primero de julio", "2026-07-31"),
        ("el vigésimo segundo de julio", "vigésimo segundo de julio", "2026-07-22"),
        ("el décimo segundo de julio", "décimo segundo de julio", "2027-07-12"),
        ("el quinto de julio", "quinto de julio", "2027-07-05"),
        ("el sexto de julio", "sexto de julio", "2027-07-06"),
        ("el séptimo de julio", "séptimo de julio", "2027-07-07"),
        ("el octavo de julio", "octavo de julio", "2027-07-08"),
        ("el noveno de julio", "noveno de julio", "2027-07-09"),
        ("el décimo de julio", "décimo de julio", "2027-07-10"),
        ("el undécimo de julio", "undécimo de julio", "2027-07-11"),
        ("el duodécimo de julio", "duodécimo de julio", "2027-07-12"),
        ("el decimoctavo de julio", "decimoctavo de julio", "2026-07-18"),
        ("el vigésimo de julio", "vigésimo de julio", "2026-07-20"),
        ("el trigésimo de julio", "trigésimo de julio", "2026-07-30"),
        ("el cuarto de julio", "cuarto de julio", "2027-07-04"),
    ] {
        let (got, free) = read(&es, query);
        let (start, end) = day(date);
        let want = vec![(surface.to_owned(), Range, start, end)];
        if got != want || !free.is_empty() {
            misses.push(format!("{query}: got ({got:?}, {free:?}), want ({want:?}, \"\")"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn bare_half_names_the_next_one_like_a_bare_quarter() {
    use QueryComparisonOp::Range;
    let es = analyzer("es");
    let q1 = (Some(local("2027-01-01T00:00")), Some(local("2027-04-01T00:00")));
    let h1 = (Some(local("2027-01-01T00:00")), Some(local("2027-07-01T00:00")));
    let h1_2026 = (Some(local("2026-01-01T00:00")), Some(local("2026-07-01T00:00")));
    let h2_2026 = (Some(local("2026-07-01T00:00")), Some(local("2027-01-01T00:00")));
    let mut misses = Vec::new();
    for (query, filters, free) in [
        ("el primer trimestre", vec![("primer trimestre".to_owned(), Range, q1.0, q1.1)], "".to_owned()),
        ("primer semestre", vec![("primer semestre".to_owned(), Range, h1.0, h1.1)], "".to_owned()),
        ("el primer semestre", vec![("primer semestre".to_owned(), Range, h1.0, h1.1)], "".to_owned()),
        ("el segundo semestre", vec![("segundo semestre".to_owned(), Range, h2_2026.0, h2_2026.1)], "".to_owned()),
        (
            "el primer semestre del año",
            vec![("el primer semestre del año".to_owned(), Range, h1_2026.0, h1_2026.1)],
            "".to_owned(),
        ),
        (
            "el primer trimestre del año",
            vec![("el primer trimestre del año".to_owned(), Range, q1.0, q1.1)],
            "".to_owned(),
        ),
        ("primer trimestre", vec![("primer trimestre".to_owned(), Range, q1.0, q1.1)], "".to_owned()),
    ] {
        let (got, free_got) = read(&es, query);
        if got != filters || free_got != free {
            misses.push(format!("{query}: got ({got:?}, {free_got:?}), want ({filters:?}, {free:?})"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A quarter before `de` or `del` with no year after it is part of what
/// follows, never a period, with or without an article.
#[test]
fn quarter_before_de_with_no_year_stays_unread() {
    let es = analyzer("es");
    let mut misses = Vec::new();
    for (query, free) in [
        ("el primer trimestre de embarazo", "primer trimestre embarazo"),
        ("el primer trimestre del embarazo", "primer trimestre embarazo"),
        ("el segundo trimestre de gestación", "segundo trimestre gestación"),
        ("primer trimestre de embarazo", "primer trimestre embarazo"),
        ("primer trimestre del embarazo", "primer trimestre embarazo"),
        ("segundo trimestre de gestación", "segundo trimestre gestación"),
    ] {
        let (got, free_got) = read(&es, query);
        if !got.is_empty() || free_got != free {
            misses.push(format!("{query}: got ({got:?}, {free_got:?}), want ([], {free:?})"));
        }
    }
    // A year after `de` still reads: the guard only refuses a yearless tail.
    let q1 = (Some(local("2027-01-01T00:00")), Some(local("2027-04-01T00:00")));
    let q2_2020 = (Some(local("2020-04-01T00:00")), Some(local("2020-07-01T00:00")));
    for (query, filters) in [
        (
            "el primer trimestre de 2027",
            vec![("el primer trimestre de 2027".to_owned(), QueryComparisonOp::Range, q1.0, q1.1)],
        ),
        (
            "el segundo trimestre de 2020",
            vec![("el segundo trimestre de 2020".to_owned(), QueryComparisonOp::Range, q2_2020.0, q2_2020.1)],
        ),
    ] {
        let (got, free_got) = read(&es, query);
        if got != filters || !free_got.is_empty() {
            misses.push(format!("{query}: got ({got:?}, {free_got:?}), want ({filters:?}, \"\")"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// After a clock cue `<digits>a` keeps the a.m. clock that every profile
/// reads (`a las 5a`, `at 5a`, `from 7a`); with no cue it stays the
/// ordinal (`plan 5a`, `la 5a`).
#[test]
fn a_clock_cue_keeps_the_digit_a_clock() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let es = analyzer("es");
    let hour =
        |h: u32| (Some(local(&format!("1970-01-01T{h:02}:00"))), Some(local(&format!("1970-01-01T{:02}:00", h + 1))));
    let at = |surface: &str, h: u32| (surface.to_owned(), Range, hour(h).0, hour(h).1);
    let seven = Some(local("1970-01-01T07:00"));
    let tomorrow = day("2026-07-15");
    let mut misses = Vec::new();
    for (query, filters, free) in [
        ("a las 5a", vec![at("5a", 5)], ""),
        ("a la 1a", vec![at("1a", 1)], ""),
        ("mañana a las 5a", vec![("mañana".to_owned(), Range, tomorrow.0, tomorrow.1), at("5a", 5)], ""),
        ("at 5a", vec![at("5a", 5)], "at"),
        ("meeting at 5a", vec![at("5a", 5)], "meeting at"),
        ("train at 7a", vec![at("7a", 7)], "train at"),
        ("opens 7a", vec![at("7a", 7)], "opens"),
        ("from 7a", vec![("from 7a".to_owned(), Gte, seven, None)], ""),
        ("desde las 7a", vec![("desde las 7a".to_owned(), Gte, seven, None)], ""),
        ("hasta las 7a", vec![("hasta las 7a".to_owned(), Lt, None, seven)], ""),
        ("de 5a a 7a", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7p", vec![at("5a", 5), at("7p", 19)], ""),
        ("de 5A a 7A", vec![at("5A", 5), at("7A", 7)], ""),
        ("de 5a A 7a", vec![at("5a", 5), at("7a", 7)], ""),
        ("5a hasta 7a", vec![at("5a", 5), ("hasta 7a".to_owned(), Lt, None, seven)], ""),
        ("de 5a a 7a.", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7a,", vec![at("5a", 5), at("7a", 7)], ""),
        ("5a hasta 7a.", vec![at("5a", 5), ("hasta 7a".to_owned(), Lt, None, seven)], ""),
        ("5a, a 7a", vec![at("5a", 5), at("7a", 7)], ""),
        ("5a , a 7a", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 0a.", vec![at("5a", 5), at("0a", 0)], ""),
        ("de 5a a 00a.", vec![at("5a", 5), at("00a", 0)], ""),
        ("de 5a a 12a.", vec![at("5a", 5), at("12a", 0)], ""),
        ("de 5a a 12p.", vec![at("5a", 5), at("12p", 12)], ""),
        ("de 5a a 7a\"", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7a'", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7a»", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7a”", vec![at("5a", 5), at("7a", 7)], ""),
        ("de 5a a 7a’", vec![at("5a", 5), at("7a", 7)], ""),
        ("La 5a. A 7a", vec![at("7a", 7)], "5a"),
        ("la 5a. a 7a", vec![at("7a", 7)], "5a"),
        ("la 5a! a 7a", vec![at("7a", 7)], "5a"),
        ("la 5a? a 7a", vec![at("7a", 7)], "5a"),
        ("la 5a; a 7a", vec![at("7a", 7)], "5a"),
        ("\"5a\" a 7a", vec![at("7a", 7)], "5a"),
        ("«5a» a 7a", vec![at("7a", 7)], "5a"),
        ("«5a» hasta 7a", vec![("hasta 7a".to_owned(), Lt, None, seven)], "5a"),
        ("de 5a a 13a.", vec![], "5a 13a"),
        ("de 5a a 18a.", vec![], "5a 18a"),
        ("de 5a a 25p.", vec![], "5a 25p"),
        ("de 5a a 99a.", vec![], "5a 99a"),
        ("de 5a a 123a.", vec![], "5a 123a"),
        ("5a a , 7a", vec![], "5a 7a"),
        ("plan 5a a café", vec![], "plan 5a café"),
        ("5a hasta allí", vec![], "5a allí"),
        ("plan 5a a 🚀", vec![], "plan 5a"),
        ("la 5a a la derecha", vec![], "5a derecha"),
        ("plan 5a", vec![], "plan 5a"),
        ("capítulo 3a", vec![], "capítulo 3a"),
        ("at\n\n5a", vec![], "at 5a"),
    ] {
        let (got, free_got) = read(&es, query);
        if got != filters || free_got != free {
            misses.push(format!("{query}: got ({got:?}, {free_got:?}), want ({filters:?}, {free:?})"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
