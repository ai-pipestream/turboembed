//! A century named relative to the reference date reads as the calendar
//! century before, at or after the reference's, as a relative decade or
//! year does: `the last century`, `el siglo pasado`, `de vorige eeuw`.
//! The calendar century is the one `the 21st century` and `el siglo XXI`
//! read: 2000-01-01 up to 2100-01-01. As with `the last year`, the article
//! stays out of the mention.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);
type Bounds = (Option<i64>, Option<i64>);
/// A query, the surface it should read over, its comparison and bounds.
type Case<'a> = (&'a str, &'a str, QueryComparisonOp, Bounds);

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

fn years(start: i32, end: i32) -> Bounds {
    (Some(local(&format!("{start:04}-01-01T00:00"))), Some(local(&format!("{end:04}-01-01T00:00"))))
}

/// Every temporal filter of `query`, and the free text left over.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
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
    (rows, plan.free_text)
}

fn check(langs: &[&str], cases: &[Case<'_>]) {
    let mut misses = Vec::new();
    for lang in langs {
        let analyzer = analyzer(lang);
        for &(query, surface, op, (start, end)) in cases {
            let want = vec![(surface.to_string(), op, start, end)];
            let (got, free) = temporal(&analyzer, query);
            if got != want {
                misses.push(format!("{lang} {query:?}: got {got:?} free {free:?}, want {want:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}

#[test]
fn an_english_relative_century_reads_as_the_calendar_century() {
    use QueryComparisonOp::{Gte, Lt, Range};
    check(
        &["en", "es"],
        &[
            ("the last century", "last century", Range, years(1900, 2000)),
            ("last century", "last century", Range, years(1900, 2000)),
            ("The Last Century", "Last Century", Range, years(1900, 2000)),
            ("last century.", "last century", Range, years(1900, 2000)),
            ("last\ncentury", "last\ncentury", Range, years(1900, 2000)),
            ("the previous century", "previous century", Range, years(1900, 2000)),
            ("this century", "this century", Range, years(2000, 2100)),
            ("the current century", "current century", Range, years(2000, 2100)),
            ("next century", "next century", Range, years(2100, 2200)),
            ("the next century", "next century", Range, years(2100, 2200)),
            ("before the last century", "before the last century", Lt, (None, years(1900, 2000).0)),
            ("since the last century", "since the last century", Gte, (years(1900, 2000).0, None)),
            ("next decade", "next decade", Range, years(2030, 2040)),
        ],
    );
}

#[test]
fn a_spanish_relative_century_reads_as_the_calendar_century() {
    use QueryComparisonOp::{Gte, Lt, Range};
    check(
        &["es", "en"],
        &[
            ("el siglo pasado", "el siglo pasado", Range, years(1900, 2000)),
            ("El Siglo Pasado", "El Siglo Pasado", Range, years(1900, 2000)),
            ("el siglo pasado.", "el siglo pasado", Range, years(1900, 2000)),
            ("el siglo anterior", "el siglo anterior", Range, years(1900, 2000)),
            ("este siglo", "este siglo", Range, years(2000, 2100)),
            ("el siglo actual", "el siglo actual", Range, years(2000, 2100)),
            ("el próximo siglo", "el próximo siglo", Range, years(2100, 2200)),
            ("el siglo que viene", "el siglo que viene", Range, years(2100, 2200)),
            ("el siglo siguiente", "el siglo siguiente", Range, years(2100, 2200)),
            ("antes del siglo pasado", "antes del siglo pasado", Lt, (None, years(1900, 2000).0)),
            ("desde el siglo pasado", "desde el siglo pasado", Gte, (years(1900, 2000).0, None)),
            ("el próximo decenio", "el próximo decenio", Range, years(2030, 2040)),
        ],
    );
}

#[test]
fn a_dutch_relative_century_reads_as_the_calendar_century() {
    use QueryComparisonOp::{Gte, Range};
    check(
        &["nl"],
        &[
            ("de vorige eeuw", "vorige eeuw", Range, years(1900, 2000)),
            ("vorige eeuw", "vorige eeuw", Range, years(1900, 2000)),
            ("De Vorige Eeuw", "Vorige Eeuw", Range, years(1900, 2000)),
            ("deze eeuw", "deze eeuw", Range, years(2000, 2100)),
            ("de huidige eeuw", "huidige eeuw", Range, years(2000, 2100)),
            ("de volgende eeuw", "volgende eeuw", Range, years(2100, 2200)),
            ("volgende eeuw", "volgende eeuw", Range, years(2100, 2200)),
            ("sinds vorige eeuw", "sinds vorige eeuw", Gte, (years(1900, 2000).0, None)),
            ("het volgende decennium", "volgende decennium", Range, years(2030, 2040)),
        ],
    );
}

/// The calendar century of `this century` is the one the numbered form
/// names, so the two read the same bounds.
#[test]
fn this_century_is_the_numbered_one() {
    let (en, _) = temporal(&analyzer("en"), "this century");
    let (numbered, _) = temporal(&analyzer("en"), "the 21st century");
    assert_eq!(en.len(), 1, "{en:?}");
    assert_eq!(numbered.len(), 1, "{numbered:?}");
    assert_eq!((en[0].2, en[0].3), (numbered[0].2, numbered[0].3));
    let (es, _) = temporal(&analyzer("es"), "este siglo");
    let (siglo, _) = temporal(&analyzer("es"), "el siglo XXI");
    assert_eq!(es.len(), 1, "{es:?}");
    assert_eq!((es[0].2, es[0].3), (siglo[0].2, siglo[0].3));
}

/// A relative word before a numbered century leaves the number to
/// `siglo`: `el próximo siglo XXI` is still the 21st century.
#[test]
fn a_numbered_century_keeps_its_number() {
    let (got, _) = temporal(&analyzer("es"), "el próximo siglo XXI");
    assert_eq!(
        got,
        vec![("siglo XXI".to_string(), QueryComparisonOp::Range, years(2000, 2100).0, years(2000, 2100).1)]
    );
    let (got, _) = temporal(&analyzer("es"), "este siglo 21");
    assert_eq!(got, vec![("siglo 21".to_string(), QueryComparisonOp::Range, years(2000, 2100).0, years(2000, 2100).1)]);
    // A spelled number too: `veintiuno` is no free text beside the next century.
    for (query, surface, (from, to)) in [
        ("el próximo siglo veintiuno", "siglo veintiuno", (2000, 2100)),
        ("este siglo diecinueve", "siglo diecinueve", (1800, 1900)),
    ] {
        let (got, free) = temporal(&analyzer("es"), query);
        let (start, end) = years(from, to);
        assert_eq!(got, vec![(surface.to_string(), QueryComparisonOp::Range, start, end)], "{query}: free {free:?}");
    }
}

/// `un` and `una` after `siglo` are articles and `Xxi` is no numeral, so
/// the relative century stands: `el próximo siglo una nueva era` is the
/// next century. A spelled ordinal is the century's number, as a cardinal
/// is. Any other number after `siglo` stays with it even when it names no
/// century (`XXXI`, `cuarenta`), as `el próximo siglo 31` does, so the
/// relative word does not take `siglo` and leave the number over.
#[test]
fn only_a_number_after_siglo_holds_back_the_relative_century() {
    use QueryComparisonOp::Range;
    check(
        &["es"],
        &[
            ("el próximo siglo una nueva era", "el próximo siglo", Range, years(2100, 2200)),
            ("el próximo siglo un cambio", "el próximo siglo", Range, years(2100, 2200)),
            ("el siglo pasado una guerra", "el siglo pasado", Range, years(1900, 2000)),
            ("el próximo siglo Xxi", "el próximo siglo", Range, years(2100, 2200)),
            ("el próximo siglo civil", "el próximo siglo", Range, years(2100, 2200)),
            ("el próximo siglo vigésimo primero", "siglo vigésimo primero", Range, years(2000, 2100)),
            ("el próximo siglo vigesimoprimero", "siglo vigesimoprimero", Range, years(2000, 2100)),
            ("el próximo siglo decimoctavo", "siglo decimoctavo", Range, years(1700, 1800)),
            ("el próximo siglo decimotercero", "siglo decimotercero", Range, years(1200, 1300)),
            ("este siglo vigésimo", "siglo vigésimo", Range, years(1900, 2000)),
            ("el siglo vigésimo primero", "siglo vigésimo primero", Range, years(2000, 2100)),
            ("el próximo siglo quinto", "siglo quinto", Range, years(400, 500)),
        ],
    );
    let analyzer = analyzer("es");
    for query in [
        "el próximo siglo XXXI",
        "el próximo siglo 31",
        "el próximo siglo cuarenta",
        "el próximo siglo cero",
        "el próximo siglo doscientos",
        "el próximo siglo doscientosavos",
        "el próximo siglo DOSCIENTOSAVOS",
        "el próximo siglo trescientosavos",
        "el próximo siglo veinteavos",
        "el próximo siglo vigesimoavos",
        "el próximo siglo cuadragésimo",
        "el próximo siglo centésimo",
        "el próximo siglo milésimo",
    ] {
        let (got, free) = temporal(&analyzer, query);
        assert!(got.is_empty(), "{query}: got {got:?} free {free:?}");
    }
}

/// A word after `siglo` holds back the relative century only when it is
/// written as a Roman numeral, and the case it is written in changes
/// nothing. `CIVIL`, `CDMX`, `VVV` and `XIIII` are no numerals, so the
/// next century stands; `xxxi` and `cd` are numerals past the centuries
/// `siglo` reads, so nothing reads, as with `XXXI`. `mi` and `di` are
/// words before they are numerals.
#[test]
fn a_roman_numeral_after_siglo_is_judged_alike_in_both_cases() {
    use QueryComparisonOp::Range;
    let next = ("el próximo siglo", Range, years(2100, 2200));
    let words = [
        "CIVIL",
        "civil",
        "CDMX",
        "cdmx",
        "VVV",
        "vvv",
        "XIIII",
        "xiiii",
        "MI",
        "mi",
        "DI",
        "di",
        "IL",
        "il",
        "MMMM",
        "MMMMMMMMM",
        "mmmmmmmmm",
        "IIIIIIIII",
    ];
    let queries: Vec<String> = words.iter().map(|w| format!("el próximo siglo {w}")).collect();
    let cases: Vec<Case<'_>> = queries.iter().map(|q| (q.as_str(), next.0, next.1, next.2)).collect();
    check(&["es"], &cases);
    let analyzer = analyzer("es");
    for numeral in ["XXXI", "xxxi", "CD", "cd", "MMXXVI", "mmxxvi", "XL", "xl"] {
        let query = format!("el próximo siglo {numeral}");
        let (got, free) = temporal(&analyzer, &query);
        assert!(got.is_empty(), "{query}: got {got:?} free {free:?}");
    }
    // Long subtractive numerals reach the window too: past-range ones
    // hold back the relative century just like `XXXI` does.
    for numeral in ["MMMCMXCIX", "mmmcmxcix", "DCCCLXXXVIII", "MMMDCCCLXXXVIII", "CLXXXVIII", "clxxxviii"] {
        let query = format!("el próximo siglo {numeral}");
        let (got, free) = temporal(&analyzer, &query);
        assert!(got.is_empty(), "{query}: got {got:?} free {free:?}");
    }
}

/// A relative century that ends a range is taken in whole, as every
/// other period read from the reference is: `until this century` ends
/// where the 21st century ends.
#[test]
fn until_takes_in_a_relative_century() {
    use QueryComparisonOp::Lt;
    let ends = |year| (None, years(year, year).0);
    check(
        &["en", "es"],
        &[
            ("until last century", "until last century", Lt, ends(2000)),
            ("until this century", "until this century", Lt, ends(2100)),
            ("until next century", "until next century", Lt, ends(2200)),
            ("hasta el siglo pasado", "hasta el siglo pasado", Lt, ends(2000)),
            ("hasta este siglo", "hasta este siglo", Lt, ends(2100)),
            ("hasta el próximo siglo", "hasta el próximo siglo", Lt, ends(2200)),
        ],
    );
    check(&["nl"], &[("tot deze eeuw", "tot deze eeuw", Lt, ends(2100))]);
}
