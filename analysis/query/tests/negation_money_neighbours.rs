//! The neighbours of negated symbol money that must keep their own
//! reading. A count after a word that merely spells a currency code
//! (`all 5 and a half liters`) or after a sign or code that closes
//! the amount before it (`20€ 2 y medio litros`) is no prefix money's
//! count and keeps its half. Spanish `más o menos` (about) negates
//! nothing. Dutch `min` right after digits is minutes, so `30 min
//! €45` keeps its length and its price.
//! Reference date 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Lte};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every filter of `query` as (surface, comparison, reading), with the
/// free text. A reading is the amount for money, the SI value for a
/// quantity, and the duration in milliseconds for a duration.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, f64)>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let value = match &f.payload {
                StructuredFilterPayload::Money { amount_f64, .. } => *amount_f64,
                StructuredFilterPayload::Quantity { si_value_f64, .. } => *si_value_f64,
                StructuredFilterPayload::Temporal(t) => t.duration_ms.unwrap_or_default() as f64,
                other => panic!("{query}: {other:?}"),
            };
            (f.surface.clone(), f.comparison, value)
        })
        .collect();
    (rows, plan.free_text)
}

type Case<'a> = (&'a str, &'a [(&'a str, QueryComparisonOp, f64)], &'a str);

fn rows(language: &str, cases: &[Case<'_>]) {
    let analyzer = analyzer(language);
    for &(query, want, free) in cases {
        let want: Vec<(String, QueryComparisonOp, f64)> =
            want.iter().map(|&(s, op, v)| (s.to_owned(), op, v)).collect();
        assert_eq!(filters(&analyzer, query), (want, free.to_owned()), "{language}: {query}");
    }
}

/// A lowercase word that spells a currency code opens no money, so the
/// count after it keeps its half and its unit.
#[test]
fn a_word_that_spells_a_code_leaves_the_count_its_half() {
    rows(
        "en",
        &[
            ("all 5 and a half liters", &[("5 and a half liters", Eq, 0.0055)], ""),
            ("all 5 and a half percent", &[("5 and a half percent", Eq, 5.5)], ""),
            ("try 2 and a half liters", &[("2 and a half liters", Eq, 0.0025)], "try"),
            ("bob 3 and a half kg", &[("3 and a half kg", Eq, 3.5)], "bob"),
            ("usd 5 and a half liters", &[("5 and a half liters", Eq, 0.0055)], "usd"),
        ],
    );
    rows("es", &[("cad 5 y medio litros", &[("5 y medio litros", Eq, 0.0055)], "cad")]);
    rows("nl", &[("all 5 en een half liter", &[("5 en een half liter", Eq, 0.0055)], "all")]);
}

/// A sign, or a code in capitals, that opens the amount still takes
/// the count, and the half goes to the unit after it.
#[test]
fn a_sign_or_a_capital_code_still_takes_the_count() {
    rows(
        "en",
        &[
            ("$5 and a half liter", &[("$5", Eq, 5.0), ("a half liter", Eq, 0.0005)], ""),
            ("USD 5 and a half liter", &[("USD 5", Eq, 5.0), ("a half liter", Eq, 0.0005)], ""),
            ("US$5 and a half liter", &[("US$5", Eq, 5.0), ("a half liter", Eq, 0.0005)], ""),
            ("$5 and a half percent", &[("$5", Eq, 5.0), ("a half percent", Eq, 0.5)], ""),
            // A sign glued to its count alone opens that count's money.
            ("$20 $2 and a half liters", &[("$20", Eq, 20.0), ("$2", Eq, 2.0), ("a half liters", Eq, 0.0005)], ""),
        ],
    );
    rows("es", &[("EUR 5 y medio litro", &[("EUR 5", Eq, 5.0), ("medio litro", Eq, 0.0005)], "")]);
    rows("nl", &[("EUR 5 en een half liter", &[("EUR 5", Eq, 5.0), ("een half liter", Eq, 0.0005)], "")]);
}

/// A sign or code right after digits closes that amount: the count
/// after it is free and keeps its half, and the amount before it takes
/// no hundredths from it.
#[test]
fn a_sign_or_code_that_closes_an_amount_leaves_the_next_count_whole() {
    rows(
        "en",
        &[
            ("10$ 2 and a half liters", &[("10$", Eq, 10.0), ("2 and a half liters", Eq, 0.0025)], ""),
            ("10 $ 2 and a half liters", &[("10 $", Eq, 10.0), ("2 and a half liters", Eq, 0.0025)], ""),
            ("20 USD 2 and a half liters", &[("20 USD", Eq, 20.0), ("2 and a half liters", Eq, 0.0025)], ""),
            ("20 US$ 2 and a half liters", &[("20 US$", Eq, 20.0), ("2 and a half liters", Eq, 0.0025)], ""),
            ("for 20€ 2 and a half kg", &[("20€", Eq, 20.0), ("2 and a half kg", Eq, 2.5)], ""),
        ],
    );
    rows(
        "es",
        &[
            ("20€ 2 y medio litros", &[("20€", Eq, 20.0), ("2 y medio litros", Eq, 0.0025)], ""),
            ("por 20€ 2 y medio kilos", &[("20€", Eq, 20.0), ("2 y medio kilos", Eq, 2.5)], ""),
        ],
    );
    rows(
        "nl",
        &[
            ("20€ 2 en een half liter", &[("20€", Eq, 20.0), ("2 en een half liter", Eq, 0.0025)], ""),
            ("20 EUR 2 en een half liter", &[("20 EUR", Eq, 20.0), ("2 en een half liter", Eq, 0.0025)], ""),
        ],
    );
}

/// `más o menos` is "about": its `menos` negates neither symbol money
/// nor word money, with or without the accent.
#[test]
fn spanish_mas_o_menos_negates_nothing() {
    rows(
        "es",
        &[
            ("más o menos €5", &[("€5", Eq, 5.0)], "menos"),
            ("más o menos 5 euros", &[("5 euros", Eq, 5.0)], "menos"),
            ("mas o menos €5", &[("€5", Eq, 5.0)], "mas menos"),
            ("más o menos €5 y medio", &[("€5 y medio", Eq, 5.5)], "menos"),
            ("vuelos por más o menos 200 euros", &[("200 euros", Eq, 200.0)], "vuelos menos"),
            // Its amount still takes its hundredths, as after `al menos`.
            ("más o menos €5 con 50 céntimos", &[("€5 con 50 céntimos", Eq, 5.5)], "menos"),
            // An opening `menos` still negates.
            ("menos €5", &[("menos €5", Eq, -5.0)], ""),
            ("menos 5 euros", &[("menos 5 euros", Eq, -5.0)], ""),
        ],
    );
}

/// `cuanto menos` and `cuando menos` are "at least": their `menos`
/// negates neither symbol money nor word money, and the amount after
/// it still takes its minor unit.
#[test]
fn spanish_cuanto_menos_negates_nothing() {
    rows(
        "es",
        &[
            ("cuanto menos €5", &[("€5", Eq, 5.0)], "cuanto menos"),
            ("cuanto menos 5 euros", &[("5 euros", Eq, 5.0)], "cuanto menos"),
            ("cuando menos 5 euros", &[("5 euros", Eq, 5.0)], "menos"),
            ("cuando menos €5 y 50 céntimos", &[("€5 y 50 céntimos", Eq, 5.5)], "menos"),
        ],
    );
}

/// Dutch `min` right after digits is minutes: the length and the price
/// after it both stand, before symbol money, word money and a plain
/// quantity.
#[test]
fn dutch_min_after_digits_is_minutes() {
    rows(
        "nl",
        &[
            ("10 min €5", &[("10 min", Eq, 600_000.0), ("€5", Eq, 5.0)], ""),
            ("10 min 5 euro", &[("10 min", Eq, 600_000.0), ("5 euro", Eq, 5.0)], ""),
            ("massage 30 min €45", &[("30 min", Eq, 1_800_000.0), ("€45", Eq, 45.0)], "massage"),
            ("parkeren 60 min € 2,50", &[("60 min", Eq, 3_600_000.0), ("€ 2,50", Eq, 2.5)], "parkeren"),
            ("max 10 min €5", &[("max 10 min", Lte, 600_000.0), ("€5", Eq, 5.0)], ""),
            ("10 min 5 liter", &[("10 min", Eq, 600_000.0), ("5 liter", Eq, 0.005)], ""),
            // The price after minutes still takes its cents.
            ("30 min €5 één cent", &[("30 min", Eq, 1_800_000.0), ("€5 één cent", Eq, 5.01)], ""),
            // With no digits before it `min` is still the negation, and
            // `negatief` is one after digits too.
            ("min €5", &[("min €5", Eq, -5.0)], ""),
            ("prijs min €5", &[("min €5", Eq, -5.0)], "prijs"),
            ("min 5 euro", &[("min 5 euro", Eq, -5.0)], ""),
            ("10 negatief €5", &[("negatief €5", Eq, -5.0)], "10"),
        ],
    );
}
