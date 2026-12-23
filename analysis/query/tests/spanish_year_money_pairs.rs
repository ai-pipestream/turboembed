//! A Spanish four-digit pair is a year range only when nothing claims the
//! numbers as money or a measure and both endpoints are plausible years
//! near the reference date. `pisos de 1500 a 2000 euros`, `entre 1200 y
//! 1500 dólares` and `de 1000 a 2000 metros` keep their money or quantity
//! filter and open no centuries-long temporal range; page and street
//! numbers (`páginas de 1200 a 1300`, `calle de 1500 a 1600`) and
//! `del 1000 al 2000` open no window either, while the issue's year and
//! quarter forms (`del 2019 al 2020`, `de 2019 a 2020`, `entre 2019 y
//! 2020`, `T3 2020`, `del T1 2020 al T2 2020`) keep reading. Reference:
//! 2026-07-14; the plausibility gate is one century on either side of
//! the reference year, and the grammar's own year span stays 1000..3000.

use turbo_analysis_layers::{Currency, Date, DateTime};
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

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

#[derive(Debug, PartialEq)]
enum Kind {
    Money(String, Currency, f64),
    Quantity(String, String, f64),
    Temporal(String, QueryComparisonOp, Option<i64>, Option<i64>),
    Other(String),
}

/// Every filter of `query`: money and quantity by surface, currency or
/// unit and amount, temporal by surface, comparison and bounds.
fn kinds(a: &OnePassQueryAnalyzer, query: &str) -> Vec<Kind> {
    a.analyze(query)
        .unwrap()
        .filters
        .iter()
        .map(|f| match &f.payload {
            StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                Kind::Money(f.surface.clone(), raw.currency, *amount_f64)
            }
            StructuredFilterPayload::Quantity { raw, si_value_f64, .. } => {
                Kind::Quantity(f.surface.clone(), raw.unit.clone(), *si_value_f64)
            }
            StructuredFilterPayload::Temporal(t) => {
                Kind::Temporal(f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            }
            _ => Kind::Other(f.surface.clone()),
        })
        .collect()
}

/// A temporal range covering centuries, the misreading this guard refuses.
fn century_range(k: &Kind) -> bool {
    match k {
        Kind::Temporal(_, _, Some(start), Some(end)) => end - start > 400 * 86_400,
        _ => false,
    }
}

#[test]
fn money_pairs_keep_their_price_and_open_no_year_window() {
    let es = analyzer("es");
    let eur = Currency::parse("EUR").unwrap();
    let usd = Currency::parse("USD").unwrap();
    for (query, price) in [
        ("pisos de 1500 a 2000 euros", Kind::Money("2000 euros".into(), eur, 2000.0)),
        ("entre 1200 y 1500 dólares", Kind::Money("1500 dólares".into(), usd, 1500.0)),
    ] {
        let got = kinds(&es, query);
        assert!(got.contains(&price), "{query}: missing {price:?} in {got:?}");
        assert!(got.iter().all(|k| !century_range(k)), "{query}: {got:?}");
    }
    // A price sign right after the second number refuses the pair too;
    // the year-like amount takes no money reading, as on main.
    let got = kinds(&es, "pisos de 1500 a 2000€");
    assert!(got.iter().all(|k| !century_range(k)), "{got:?}");
}

#[test]
fn quantity_pairs_keep_their_measure_and_open_no_year_window() {
    let es = analyzer("es");
    let got = kinds(&es, "de 1000 a 2000 metros");
    assert!(got.contains(&Kind::Quantity("2000 metros".into(), "m".into(), 2000.0)), "{got:?}");
    assert!(got.iter().all(|k| !century_range(k)), "{got:?}");
}

/// A refused pair reads at most the single years main read, never the
/// one centuries-long range the pair frame built before the guard.
#[test]
fn page_street_and_wide_pairs_open_no_year_range() {
    let es = analyzer("es");
    for query in [
        "páginas de 1200 a 1300",
        "calle de 1500 a 1600",
        "del 1000 al 2000",
        "pisos de 1500 a 2000 euros",
        "entre 1200 y 1500 dólares",
        "de 1000 a 2000 metros",
    ] {
        let got = kinds(&es, query);
        assert!(got.iter().all(|k| !century_range(k)), "{query}: no centuries-long range, got {got:?}");
    }
}

#[test]
fn valid_year_ranges_and_quarters_still_read() {
    let es = analyzer("es");
    let range = |surface: &str, start: &str, end: &str| {
        Kind::Temporal(surface.into(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))
    };
    for (query, want) in [
        ("del 2019 al 2020", range("del 2019 al 2020", "2019-01-01T00:00", "2021-01-01T00:00")),
        ("de 2019 a 2020", range("de 2019 a 2020", "2019-01-01T00:00", "2021-01-01T00:00")),
        ("entre 2019 y 2020", range("entre 2019 y 2020", "2019-01-01T00:00", "2021-01-01T00:00")),
        ("T3 2020", range("T3 2020", "2020-07-01T00:00", "2020-10-01T00:00")),
        ("del T1 2020 al T2 2020", range("del T1 2020 al T2 2020", "2020-01-01T00:00", "2020-07-01T00:00")),
        ("del 1926 al 2126", range("del 1926 al 2126", "1926-01-01T00:00", "2127-01-01T00:00")),
    ] {
        let got = kinds(&es, query);
        assert_eq!(got, vec![want], "{query}");
    }
}

/// The boundary is one century around the reference year 2026: the pair
/// at its edges still reads as one range, one year outside it does not
/// (it reads at most the single years main read).
#[test]
fn the_pair_window_boundary_is_one_century_around_the_reference() {
    let es = analyzer("es");
    let got = kinds(&es, "del 1925 al 1926");
    assert!(got.iter().all(|k| !century_range(k)), "{got:?}");
    let got = kinds(&es, "del 2126 al 2127");
    assert!(got.iter().all(|k| !century_range(k)), "{got:?}");
    let got = kinds(&es, "del 1926 al 2126");
    assert_eq!(
        got,
        vec![Kind::Temporal(
            "del 1926 al 2126".into(),
            QueryComparisonOp::Range,
            Some(local("1926-01-01T00:00")),
            Some(local("2127-01-01T00:00")),
        )],
        "{got:?}"
    );
}

/// English and Dutch profiles keep the Spanish year forms working and
/// refuse the money, quantity, page and street pairs the same way.
#[test]
fn english_and_dutch_profiles_share_the_controls() {
    let range = |surface: &str, start: &str, end: &str| {
        Kind::Temporal(surface.into(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))
    };
    for lang in ["en", "nl"] {
        let a = analyzer(lang);
        for (query, want) in [
            ("del 2019 al 2020", range("del 2019 al 2020", "2019-01-01T00:00", "2021-01-01T00:00")),
            ("T3 2020", range("T3 2020", "2020-07-01T00:00", "2020-10-01T00:00")),
        ] {
            assert_eq!(kinds(&a, query), vec![want], "{lang} {query}");
        }
        for query in [
            "pisos de 1500 a 2000 euros",
            "entre 1200 y 1500 dólares",
            "de 1000 a 2000 metros",
            "páginas de 1200 a 1300",
            "calle de 1500 a 1600",
            "del 1000 al 2000",
        ] {
            let got = kinds(&a, query);
            assert!(got.iter().all(|k| !century_range(k)), "{lang} {query}: {got:?}");
        }
    }
}

/// The profile pipeline, the second public query API, agrees: the money
/// filter survives and no temporal filter is built for the price pair,
/// while a real year range still reads.
#[test]
fn profile_pipeline_keeps_money_and_drops_the_range() {
    let eur = Currency::parse("EUR").unwrap();
    let profile = || {
        QueryAnalysisProfile::builder()
            .with_default_language("es")
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap()
    };
    let analysis = profile().analyze("pisos de 1500 a 2000 euros").unwrap();
    let money: Vec<_> = analysis.money_filters().collect();
    assert_eq!(money.len(), 1, "{:?}", analysis.filters);
    assert_eq!(money[0].0.surface, "2000 euros");
    assert_eq!(money[0].1.currency, eur);
    // No pair range: at most the single-year mention main read remains.
    let temporal: Vec<_> = analysis.temporal_filters().collect();
    assert!(
        temporal.iter().all(|(_, t)| {
            t.start_epoch_seconds.zip(t.end_epoch_seconds).is_none_or(|(s, e)| e - s <= 400 * 86_400)
        }),
        "{temporal:?}"
    );

    let analysis = profile().analyze("del 2019 al 2020").unwrap();
    let temporal: Vec<_> = analysis.temporal_filters().collect();
    assert_eq!(temporal.len(), 1, "{:?}", analysis.filters);
    assert_eq!(temporal[0].0.surface, "del 2019 al 2020");
}
