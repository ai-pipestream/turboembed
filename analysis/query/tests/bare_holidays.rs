//! A holiday name the grammar reads is one mention when it stands alone,
//! not only when it is joined to a weekend. A weekday word inside the name
//! is never read as this week's day, and a new year the grammar does not
//! know as New Year's Day stays free text. Reference date Tuesday
//! 2026-07-14.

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

fn check(lang: &str, rows: &[(&str, &str, &str, &str)]) {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, start, end) in rows {
        let want = vec![(surface.to_owned(), QueryComparisonOp::Range, day(start), day(end))];
        let got = temporal(&analyzer, query);
        if got != want {
            misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

const ENGLISH: &[(&str, &str, &str, &str)] = &[
    ("labor day", "labor day", "2026-09-07", "2026-09-08"),
    ("Labor Day", "Labor Day", "2026-09-07", "2026-09-08"),
    ("labour day", "labour day", "2026-09-07", "2026-09-08"),
    ("labor day.", "labor day", "2026-09-07", "2026-09-08"),
    ("labor\nday", "labor\nday", "2026-09-07", "2026-09-08"),
    ("flights labor day cheap", "labor day", "2026-09-07", "2026-09-08"),
    ("labor day 2025", "labor day 2025", "2025-09-01", "2025-09-02"),
    ("memorial day sale", "memorial day", "2027-05-31", "2027-06-01"),
    ("earth day 2027", "earth day 2027", "2027-04-22", "2027-04-23"),
    ("valentine's day", "valentine's day", "2027-02-14", "2027-02-15"),
    ("mother's day", "mother's day", "2027-05-09", "2027-05-10"),
    ("father's day", "father's day", "2027-06-20", "2027-06-21"),
    ("international workers day", "international workers day", "2027-05-01", "2027-05-02"),
    ("independence day", "independence day", "2027-07-04", "2027-07-05"),
    ("veterans day", "veterans day", "2026-11-11", "2026-11-12"),
    ("freedom day", "freedom day", "2027-06-19", "2027-06-20"),
    ("new year's day", "new year's day", "2027-01-01", "2027-01-02"),
    ("new year's eve", "new year's eve", "2026-12-31", "2027-01-01"),
    ("new years eve party", "new years eve", "2026-12-31", "2027-01-01"),
    // A weekday word inside the name is not this week's day.
    ("black friday deals", "black friday", "2026-11-27", "2026-11-28"),
    ("Black Friday", "Black Friday", "2026-11-27", "2026-11-28"),
    ("black friday 2027", "black friday 2027", "2027-11-26", "2027-11-27"),
    ("good friday service", "good friday", "2027-03-26", "2027-03-27"),
    // Neighbours keep their reading.
    ("friday", "friday", "2026-07-17", "2026-07-18"),
    ("day after tomorrow", "day after tomorrow", "2026-07-16", "2026-07-17"),
];

const SPANISH: &[(&str, &str, &str, &str)] = &[
    ("día del trabajo", "día del trabajo", "2027-05-01", "2027-05-02"),
    ("Día del Trabajo", "Día del Trabajo", "2027-05-01", "2027-05-02"),
    ("dia del trabajador", "dia del trabajador", "2027-05-01", "2027-05-02"),
    ("día de san valentín", "día de san valentín", "2027-02-14", "2027-02-15"),
    ("día de san patricio", "día de san patricio", "2027-03-17", "2027-03-18"),
    ("día de la tierra", "día de la tierra", "2027-04-22", "2027-04-23"),
    ("día de año nuevo", "día de año nuevo", "2027-01-01", "2027-01-02"),
    ("ofertas viernes negro", "viernes negro", "2026-11-27", "2026-11-28"),
    ("viernes santo", "viernes santo", "2027-03-26", "2027-03-27"),
    ("viernes", "viernes", "2026-07-17", "2026-07-18"),
];

#[test]
fn english_bare_holidays_are_one_mention() {
    for lang in ["en", "es", "nl"] {
        check(lang, ENGLISH);
    }
}

#[test]
fn spanish_bare_holidays_are_one_mention() {
    for lang in ["en", "es"] {
        check(lang, SPANISH);
    }
}

/// `new year` alone can be the coming year (`plans for the new year`), and
/// another calendar's new year is not January 1: neither is a filter.
#[test]
fn an_unknown_or_open_new_year_stays_free_text() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for query in [
            "new year",
            "new year sale",
            "happy new year",
            "chinese new year",
            "lunar new year",
            "chinese new year's eve",
            "chinese new year’s eve",
            "happy new year’s",
            "año nuevo",
            "año nuevo chino",
            "presidents day",
        ] {
            assert_eq!(temporal(&analyzer, query), Vec::new(), "{lang} {query:?}");
        }
    }
}

/// A right single quotation mark (U+2019) in a possessive holiday name
/// reads as the apostrophe does: the whole name is one mention with the
/// same day, never the shorter `new year` with another day.
#[test]
fn a_curly_possessive_holiday_reads_as_the_apostrophe_does() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (straight, start, end) in [
            ("new year's eve", "2026-12-31", "2027-01-01"),
            ("new year's eve party", "2026-12-31", "2027-01-01"),
            ("new year's day", "2027-01-01", "2027-01-02"),
            ("new year's day 2028", "2028-01-01", "2028-01-02"),
            ("valentine's day", "2027-02-14", "2027-02-15"),
            ("mother's day", "2027-05-09", "2027-05-10"),
            ("father's day gifts", "2027-06-20", "2027-06-21"),
            ("patrick's day", "2027-03-17", "2027-03-18"),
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

/// The `friday` of `black friday` and `good friday` and the `viernes` of
/// `viernes negro` and `viernes santo` never become this week's or next
/// week's Friday, with a space or a hyphen in the name and whatever
/// follows or comes before it.
#[test]
fn a_weekday_inside_a_holiday_name_is_no_weekday() {
    let fridays = [day("2026-07-17"), day("2026-07-24")];
    let on_a_friday =
        |start: Option<i64>| fridays.iter().flatten().any(|&f| start.is_some_and(|s| (f..f + 86_400).contains(&s)));
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for query in [
            "black friday at 9am",
            "good friday the 13th",
            "black-friday",
            "good-friday",
            "el próximo viernes negro",
            "próximo viernes santo",
            "viernes-negro",
        ] {
            let got = temporal(&analyzer, query);
            if got.iter().any(|(surface, _, start, _)| {
                let surface = surface.to_lowercase();
                on_a_friday(*start) || surface.starts_with("friday") || surface.ends_with("viernes")
            }) {
                misses.push(format!("{lang} {query:?}: {got:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
