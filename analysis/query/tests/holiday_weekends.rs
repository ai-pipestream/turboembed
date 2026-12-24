//! A holiday weekend is the weekend joined to the holiday as the grammar
//! resolves it (Saturday to the Monday holiday, or the Saturday and Sunday
//! of the holiday's week widened to take in the holiday), never the
//! reference's own weekend. A weekend named by a day the grammar does not
//! know as a holiday is refused. Reference date Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// The temporal filters of `query`, after checking that no two filters
/// overlap and that each surface is its span's text.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    plan.filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
        })
        .collect()
}

fn misses(lang: &str, rows: &[(&str, &str, &str, &str)]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, start, end) in rows {
        let want = vec![(surface.to_owned(), QueryComparisonOp::Range, day(start), day(end))];
        let got = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

fn check(lang: &str, rows: &[(&str, &str, &str, &str)]) {
    let misses = misses(lang, rows);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const ENGLISH: &[(&str, &str, &str, &str)] = &[
    // Monday holidays: Saturday to the Monday.
    ("labor day weekend", "labor day weekend", "2026-09-05", "2026-09-08"),
    ("Labor Day Weekend", "Labor Day Weekend", "2026-09-05", "2026-09-08"),
    ("labour day weekend", "labour day weekend", "2026-09-05", "2026-09-08"),
    ("labor day weekend.", "labor day weekend", "2026-09-05", "2026-09-08"),
    ("labor day\nweekend", "labor day\nweekend", "2026-09-05", "2026-09-08"),
    ("flights labor day weekend cheap", "labor day weekend", "2026-09-05", "2026-09-08"),
    ("memorial day weekend", "memorial day weekend", "2027-05-29", "2027-06-01"),
    ("the weekend of labor day", "the weekend of labor day", "2026-09-05", "2026-09-08"),
    ("weekend of memorial day", "weekend of memorial day", "2027-05-29", "2027-06-01"),
    // A year.
    ("labor day weekend 2025", "labor day weekend 2025", "2025-08-30", "2025-09-02"),
    ("labor day 2025 weekend", "labor day 2025 weekend", "2025-08-30", "2025-09-02"),
    ("memorial day weekend of 2027", "memorial day weekend of 2027", "2027-05-29", "2027-06-01"),
    ("the weekend of labor day 2023", "the weekend of labor day 2023", "2023-09-02", "2023-09-05"),
    // This, next and last.
    ("this labor day weekend", "labor day weekend", "2026-09-05", "2026-09-08"),
    ("next labor day weekend", "next labor day weekend", "2026-09-05", "2026-09-08"),
    ("last labor day weekend", "last labor day weekend", "2025-08-30", "2025-09-02"),
    ("next memorial day weekend", "next memorial day weekend", "2027-05-29", "2027-06-01"),
    ("last memorial day weekend", "last memorial day weekend", "2026-05-23", "2026-05-26"),
    ("the weekend of next labor day", "the weekend of next labor day", "2026-09-05", "2026-09-08"),
    ("last christmas weekend", "last christmas weekend", "2025-12-25", "2025-12-29"),
    // Holidays on or next to a weekend.
    ("independence day weekend", "independence day weekend", "2027-07-03", "2027-07-05"),
    ("independence day weekend 2026", "independence day weekend 2026", "2026-07-04", "2026-07-06"),
    ("black friday weekend", "black friday weekend", "2026-11-27", "2026-11-30"),
    ("good friday weekend", "good friday weekend", "2027-03-26", "2027-03-29"),
    ("mother's day weekend", "mother's day weekend", "2027-05-08", "2027-05-10"),
    ("father's day weekend", "father's day weekend", "2027-06-19", "2027-06-21"),
    ("valentine's day weekend", "valentine's day weekend", "2027-02-13", "2027-02-15"),
    ("new year's weekend", "new year's weekend", "2027-01-01", "2027-01-04"),
    ("new year's eve weekend", "new year's eve weekend", "2026-12-31", "2027-01-04"),
    ("veterans day weekend 2028", "veterans day weekend 2028", "2028-11-11", "2028-11-13"),
    ("earth day weekend 2028", "earth day weekend 2028", "2028-04-22", "2028-04-24"),
    ("international workers day weekend", "international workers day weekend", "2027-05-01", "2027-05-03"),
    ("freedom day weekend", "freedom day weekend", "2027-06-19", "2027-06-21"),
    ("thanksgiving weekend", "thanksgiving weekend", "2026-11-26", "2026-11-30"),
    ("christmas weekend", "christmas weekend", "2026-12-25", "2026-12-28"),
    // The reference's own weekend stays.
    ("this weekend", "this weekend", "2026-07-18", "2026-07-20"),
    ("weekend", "weekend", "2026-07-18", "2026-07-20"),
];

const SPANISH: &[(&str, &str, &str, &str)] = &[
    ("fin de semana de pascua", "fin de semana de pascua", "2027-03-27", "2027-03-29"),
    ("Fin De Semana De Pascua", "Fin De Semana De Pascua", "2027-03-27", "2027-03-29"),
    ("fin de semana de pascua 2025", "fin de semana de pascua 2025", "2025-04-19", "2025-04-21"),
    ("el fin de semana de navidad", "el fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ("vuelos fin de semana de navidad baratos", "fin de semana de navidad", "2026-12-25", "2026-12-28"),
    ("fin de semana del día del trabajo", "fin de semana del día del trabajo", "2027-05-01", "2027-05-03"),
    ("fin de semana de año nuevo", "fin de semana de año nuevo", "2027-01-01", "2027-01-04"),
    ("el fin de semana de halloween", "el fin de semana de halloween", "2026-10-31", "2026-11-02"),
    ("fin de semana de halloween de 2027", "fin de semana de halloween de 2027", "2027-10-30", "2027-11-01"),
    ("finde de nochevieja", "finde de nochevieja", "2026-12-31", "2027-01-04"),
    ("finde del día del trabajo", "finde del día del trabajo", "2027-05-01", "2027-05-03"),
    ("finde de año nuevo", "finde de año nuevo", "2027-01-01", "2027-01-04"),
    ("fin de semana", "fin de semana", "2026-07-18", "2026-07-20"),
];

const DUTCH: &[(&str, &str, &str, &str)] = &[
    ("weekend van pasen", "weekend van pasen", "2027-03-27", "2027-03-29"),
    ("het weekend van pasen", "het weekend van pasen", "2027-03-27", "2027-03-29"),
    ("weekend van pasen 2025", "weekend van pasen 2025", "2025-04-19", "2025-04-21"),
    ("pasen weekend", "pasen weekend", "2027-03-27", "2027-03-29"),
    ("pinksteren weekend", "pinksteren weekend", "2027-05-15", "2027-05-17"),
    ("weekend van tweede pinksterdag", "weekend van tweede pinksterdag", "2027-05-15", "2027-05-18"),
    ("dag van de arbeid weekend", "dag van de arbeid weekend", "2027-05-01", "2027-05-03"),
    ("koningsdag weekend", "koningsdag weekend", "2027-04-27", "2027-05-03"),
    ("weekend", "weekend", "2026-07-18", "2026-07-20"),
];

#[test]
fn english_holiday_weekends_resolve_to_the_holidays_weekend() {
    for lang in ["en", "es"] {
        check(lang, ENGLISH);
    }
}

#[test]
fn spanish_holiday_weekends_resolve_to_the_holidays_weekend() {
    for lang in ["en", "es"] {
        check(lang, SPANISH);
    }
}

#[test]
fn dutch_holiday_weekends_resolve_to_the_holidays_weekend() {
    check("nl", DUTCH);
}

/// A right single quotation mark (U+2019) in a possessive holiday name
/// reads as the apostrophe does. The window takes the name's words either
/// way, so a grammar with no rule for the mark read `new year’s weekend`
/// as New Year's Day beside the reference's own weekend.
#[test]
fn a_curly_possessive_holiday_weekend_reads_as_the_apostrophe_does() {
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (straight, start, end) in [
            ("new year's weekend", "2027-01-01", "2027-01-04"),
            ("new year's day weekend", "2027-01-01", "2027-01-04"),
            ("new year's eve weekend", "2026-12-31", "2027-01-04"),
            ("the weekend of new year's eve", "2026-12-31", "2027-01-04"),
            ("mother's day weekend", "2027-05-08", "2027-05-10"),
            ("father's day weekend", "2027-06-19", "2027-06-21"),
            ("valentine's day weekend", "2027-02-13", "2027-02-15"),
            ("cheap valentine's day weekend 2028 trips", "2028-02-12", "2028-02-15"),
            ("patrick's day weekend", "2027-03-17", "2027-03-22"),
        ] {
            let curly = straight.replace('\'', "\u{2019}");
            let got = temporal(&analyzer, &curly);
            let twin = temporal(&analyzer, straight);
            let same = got.len() == 1
                && twin.len() == 1
                && got[0].0.replace('\u{2019}', "'") == twin[0].0
                && (got[0].1, got[0].2, got[0].3) == (twin[0].1, twin[0].2, twin[0].3)
                && (got[0].1, got[0].2, got[0].3) == (QueryComparisonOp::Range, day(start), day(end));
            if !same {
                misses.push(format!("{lang} {curly:?}: got {got:?}, the apostrophe reads {twin:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A day the grammar does not know as a holiday names a weekend that is
/// not the reference's: no filter reads it as this weekend.
#[test]
fn a_weekend_of_an_unknown_day_is_not_this_weekend() {
    let this_weekend = (day("2026-07-18"), day("2026-07-20"));
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for query in [
            "presidents day weekend",
            "mothers day weekend",
            "columbus day weekend",
            "3 day weekend",
            "3-day weekend",
            "game day weekend",
            "presidents day\nweekend",
            "fin de semana del día de la madre",
        ] {
            let got = temporal(&analyzer, query);
            assert!(
                got.iter().all(|(surface, _, start, end)| (*start, *end) != this_weekend
                    && !surface.contains("weekend")
                    && !surface.contains("semana")),
                "{lang} {query:?}: {got:?}"
            );
        }
    }
}

/// Only a bare `weekend` right after a day's name or a count of days names
/// a day's weekend. A weekend that says which one it is keeps its reading
/// after another `day` (`best day this weekend`, `sunny day christmas
/// weekend`), and so does a bare `weekend` across a comma or a full stop,
/// or after a `day` with a quantifier (`open all day weekend`).
#[test]
fn a_weekend_after_another_day_word_keeps_its_reading() {
    let analyzer = analyzer("en");
    let mut misses = Vec::new();
    for (query, surface, start, end) in [
        ("best day this weekend", "this weekend", "2026-07-18", "2026-07-20"),
        ("any day this weekend", "this weekend", "2026-07-18", "2026-07-20"),
        ("all day this weekend", "this weekend", "2026-07-18", "2026-07-20"),
        ("what day this weekend", "this weekend", "2026-07-18", "2026-07-20"),
        ("during the day this weekend", "this weekend", "2026-07-18", "2026-07-20"),
        ("one day next weekend", "next weekend", "2026-07-25", "2026-07-27"),
        ("a day last weekend", "last weekend", "2026-07-11", "2026-07-13"),
        ("sunny day christmas weekend", "christmas weekend", "2026-12-25", "2026-12-28"),
        ("same day easter weekend", "easter weekend", "2027-03-27", "2027-03-29"),
        ("one day thanksgiving weekend", "thanksgiving weekend", "2026-11-26", "2026-11-30"),
        ("first day labor day weekend", "labor day weekend", "2026-09-05", "2026-09-08"),
        ("all day, weekend trip", "weekend", "2026-07-18", "2026-07-20"),
        ("first day. weekend plans", "weekend", "2026-07-18", "2026-07-20"),
        ("day after weekend", "after weekend", "2026-07-20", ""),
        ("open all day weekend", "weekend", "2026-07-18", "2026-07-20"),
        ("all-day weekend pass", "weekend", "2026-07-18", "2026-07-20"),
        ("per day weekend rate", "weekend", "2026-07-18", "2026-07-20"),
        ("any day weekend", "weekend", "2026-07-18", "2026-07-20"),
        ("each day weekend", "weekend", "2026-07-18", "2026-07-20"),
        ("every day weekend rates", "weekend", "2026-07-18", "2026-07-20"),
        ("same day weekend delivery", "weekend", "2026-07-18", "2026-07-20"),
    ] {
        let (op, end) =
            if end.is_empty() { (QueryComparisonOp::Gte, None) } else { (QueryComparisonOp::Range, day(end)) };
        let want = (surface.to_owned(), op, day(start), end);
        let got = temporal(&analyzer, query);
        if !got.contains(&want) {
            misses.push(format!("{query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A holiday weekend the grammar resolved stays when `del día` follows it:
/// only a bare `fin de semana` or `finde` before `de` or `del` and `día`
/// names the weekend of a day the grammar does not know.
#[test]
fn a_resolved_holiday_weekend_stays_before_del_dia() {
    let today = (day("2026-07-14"), day("2026-07-15"));
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, surface, start, end) in [
            ("fin de semana de halloween del día", "fin de semana de halloween", "2026-10-31", "2026-11-02"),
            ("fin de semana de halloween del día siguiente", "fin de semana de halloween", "2026-10-31", "2026-11-02"),
            ("finde de halloween del día siguiente", "finde de halloween", "2026-10-31", "2026-11-02"),
            ("fin de semana de navidad del día siguiente", "fin de semana de navidad", "2026-12-25", "2026-12-28"),
            (
                "fin de semana del día del trabajo del día siguiente",
                "fin de semana del día del trabajo",
                "2027-05-01",
                "2027-05-03",
            ),
        ] {
            let want = vec![
                (surface.to_owned(), QueryComparisonOp::Range, day(start), day(end)),
                ("del día".to_owned(), QueryComparisonOp::Range, today.0, today.1),
            ];
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A longer head keeps the year on the holiday: after `de la` the year
/// still reads on the holiday's day instead of splitting off as its own
/// year filter, and the weekend before it is that holiday's (#4276):
/// Halloween 2027 is a Sunday. The standalone `halloween de <year>` reads
/// as the one day too.
#[test]
fn a_longer_head_keeps_the_year_on_the_holiday() {
    let weekend = |surface: &str| (surface.to_owned(), QueryComparisonOp::Range, day("2027-10-30"), day("2027-11-01"));
    let holiday = |surface: &str| (surface.to_owned(), QueryComparisonOp::Range, day("2027-10-31"), day("2027-11-01"));
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("fin de semana de la halloween de 2027", vec![weekend("fin de semana de la halloween de 2027")]),
            ("de la halloween de 2027", vec![holiday("halloween de 2027")]),
            ("halloween de 2027", vec![holiday("halloween de 2027")]),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `semana de <holiday>` is a week, not a weekend: the holiday's name is
/// its own day, and a name that is a holiday only beside a weekend (`año
/// nuevo`) joins the window only after `fin de semana` or `finde`.
/// `la semana de <name>` is not the reference's own week either (#4152).
#[test]
fn a_week_of_a_holiday_is_no_holiday_weekend() {
    let labor_day = (day("2027-05-01"), day("2027-05-02"));
    let row = |surface: &str, (start, end): (Option<i64>, Option<i64>)| {
        (surface.to_owned(), QueryComparisonOp::Range, start, end)
    };
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("semana del día del trabajo", vec![row("día del trabajo", labor_day)]),
            ("la semana de año nuevo", vec![]),
            ("la semana del día del trabajo", vec![row("día del trabajo", labor_day)]),
            ("semana de viernes santo", vec![row("viernes santo", (day("2027-03-26"), day("2027-03-27")))]),
        ] {
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        // The article after `de` opens no other way in: a week is no
        // weekend, and `del la` is no `de la`.
        for query in ["la semana de la año nuevo", "fin de semana del la año nuevo"] {
            let got = temporal(&analyzer, query);
            if got.iter().any(|row| row.0.contains("nuevo")) {
                misses.push(format!("{lang} {query:?}: the name joined a filter: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// An article between `de` and the holiday leaves the weekend the
/// holiday's: `el fin de semana de la navidad` is the Christmas weekend.
const SPANISH_WITH_ARTICLE: &[(&str, &str, &str, &str)] = &[
    ("el fin de semana de la navidad", "el fin de semana de la navidad", "2026-12-25", "2026-12-28"),
    ("fin de semana de la navidad", "fin de semana de la navidad", "2026-12-25", "2026-12-28"),
    ("El Fin De Semana De La Navidad", "El Fin De Semana De La Navidad", "2026-12-25", "2026-12-28"),
    ("el fin de semana de la\nnavidad", "el fin de semana de la\nnavidad", "2026-12-25", "2026-12-28"),
    ("finde de la navidad", "finde de la navidad", "2026-12-25", "2026-12-28"),
    ("el fin de semana de la pascua", "el fin de semana de la pascua", "2027-03-27", "2027-03-29"),
    ("el fin de semana de la navidad pasada", "el fin de semana de la navidad pasada", "2025-12-25", "2025-12-29"),
    ("el fin de semana de la próxima navidad", "el fin de semana de la próxima navidad", "2026-12-25", "2026-12-28"),
    // A name that is a holiday only beside a weekend is one after the
    // article too.
    ("fin de semana de la año nuevo", "fin de semana de la año nuevo", "2027-01-01", "2027-01-04"),
    ("el fin de semana de la año nuevo", "el fin de semana de la año nuevo", "2027-01-01", "2027-01-04"),
    ("finde de la año nuevo", "finde de la año nuevo", "2027-01-01", "2027-01-04"),
];

#[test]
fn spanish_holiday_weekends_with_an_article_resolve_to_the_holidays_weekend() {
    let misses: Vec<String> = ["en", "es"].iter().flat_map(|lang| misses(lang, SPANISH_WITH_ARTICLE)).collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// `el fin de semana de la <name or period>` (#4300): a name the grammar
/// reads no holiday from leaves no mention, never the reference's own
/// weekend, and `semana santa` reads as Holy Week alone. A relative week
/// after `de la` names its weekend in one mention (`el fin de semana de
/// la semana que viene`, `el fin de semana de la próxima semana`), and
/// so does a past week; a dated week keeps its own reading. Both
/// analyzers agree, as the grammar the query falls back to is the same.
#[test]
fn a_spanish_weekend_before_de_la_refuses_the_reference_weekend() {
    let row = |surface: &str, start: &str, end: &str| {
        vec![(surface.to_owned(), QueryComparisonOp::Range, day(start), day(end))]
    };
    let rows: &[(&str, Vec<Row>)] = &[
        ("el fin de semana de la madre", vec![]),
        ("fin de semana de la independencia", vec![]),
        ("fin de semana del día de la madre", vec![]),
        ("fin de semana de la semana santa", row("semana santa", "2027-03-21", "2027-03-29")),
        (
            "el fin de semana de la semana que viene",
            row("el fin de semana de la semana que viene", "2026-07-25", "2026-07-27"),
        ),
        (
            "el fin de semana de la próxima semana",
            row("el fin de semana de la próxima semana", "2026-07-25", "2026-07-27"),
        ),
        (
            "fin de semana de la semana que viene",
            row("fin de semana de la semana que viene", "2026-07-25", "2026-07-27"),
        ),
        ("fin de semana de la próxima semana", row("fin de semana de la próxima semana", "2026-07-25", "2026-07-27")),
        ("el finde de la semana que viene", row("finde de la semana que viene", "2026-07-25", "2026-07-27")),
        ("fin de semana de la semana pasada", row("fin de semana de la semana pasada", "2026-07-11", "2026-07-13")),
        ("el fin de semana de la semana del 20 de julio", row("la semana del 20 de julio", "2026-07-20", "2026-07-27")),
        // What follows places the week, or the next word names it: the
        // weekend is not the reference's.
        (
            "el fin de semana de la última semana de agosto",
            row("la última semana de agosto", "2026-08-24", "2026-08-31"),
        ),
        ("el fin de semana de la semana anterior a la boda", row("semana", "2026-07-13", "2026-07-20")),
        ("el fin de semana de la semana siguiente al evento", row("semana", "2026-07-13", "2026-07-20")),
        ("el fin de semana de la semana grande de la patrona", row("semana", "2026-07-13", "2026-07-20")),
        (
            "este fin de semana de la semana que viene",
            vec![
                ("este fin de semana".to_owned(), QueryComparisonOp::Range, day("2026-07-18"), day("2026-07-20")),
                ("la semana que viene".to_owned(), QueryComparisonOp::Range, day("2026-07-20"), day("2026-07-27")),
            ],
        ),
        (
            "el próximo fin de semana de la próxima semana",
            vec![
                ("el próximo fin de semana".to_owned(), QueryComparisonOp::Range, day("2026-07-25"), day("2026-07-27")),
                ("la próxima semana".to_owned(), QueryComparisonOp::Range, day("2026-07-20"), day("2026-07-27")),
            ],
        ),
        // Valid complements keep their readings.
        ("el fin de semana de la navidad", row("el fin de semana de la navidad", "2026-12-25", "2026-12-28")),
        (
            "el próximo fin de semana de la navidad",
            vec![
                ("el próximo fin de semana".to_owned(), QueryComparisonOp::Range, day("2026-07-25"), day("2026-07-27")),
                ("navidad".to_owned(), QueryComparisonOp::Range, day("2026-12-25"), day("2026-12-26")),
            ],
        ),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want) in rows {
            let got = temporal(&analyzer, query);
            if got != *want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// A relative word heading the weekend keeps it the relative weekend, and
/// the holiday reads apart, as main reads these and as `el próximo fin de
/// semana de navidad` reads without the article: the article opens no way
/// to leave the relative word over. Past a paragraph break the word heads
/// nothing, and the holiday's weekend stays one filter.
#[test]
fn a_relative_word_heading_the_weekend_keeps_it_before_de_la() {
    let (next, past, this) = (("2026-07-25", "2026-07-27"), ("2026-07-11", "2026-07-13"), ("2026-07-18", "2026-07-20"));
    let navidad = ("navidad", "2026-12-25", "2026-12-26");
    type Filters<'a> = &'a [(&'a str, &'a str, &'a str)];
    let rows: &[(&str, Filters)] = &[
        ("el próximo fin de semana de la navidad", &[("el próximo fin de semana", next.0, next.1), navidad]),
        ("próximo fin de semana de la navidad", &[("próximo fin de semana", next.0, next.1), navidad]),
        ("el próximo finde de la navidad", &[("el próximo finde", next.0, next.1), navidad]),
        ("el siguiente fin de semana de la navidad", &[("el siguiente fin de semana", next.0, next.1), navidad]),
        ("el pasado fin de semana de la navidad", &[("el pasado fin de semana", past.0, past.1), navidad]),
        ("este fin de semana de la navidad", &[("este fin de semana", this.0, this.1), navidad]),
        (
            "el próximo fin de semana de la pascua",
            &[("el próximo fin de semana", next.0, next.1), ("pascua", "2027-03-28", "2027-03-29")],
        ),
        ("el próximo\n\nfin de semana de la navidad", &[("fin de semana de la navidad", "2026-12-25", "2026-12-28")]),
    ];
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for &(query, filters) in rows {
            let want: Vec<Row> =
                filters.iter().map(|&(s, a, b)| (s.to_owned(), QueryComparisonOp::Range, day(a), day(b))).collect();
            let got = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
