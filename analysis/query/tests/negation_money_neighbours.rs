//! The neighbours of negated symbol money that must keep their own
//! reading. A count after a word that merely spells a currency code
//! (`all 5 and a half liters`) or after a sign or code that closes
//! the amount before it (`20€ 2 y medio litros`) is no prefix money's
//! count and keeps its half. Spanish `más o menos` (about) negates
//! nothing. Dutch `min` right after digits is minutes, so `30 min
//! €45` keeps its length and its price.
//! Reference date 2026-07-14.

use turbo_query::{
    Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Eq, Gte, Lte};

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
            ("más o menos €5", &[("más o menos €5", Eq, 5.0)], ""),
            ("más o menos 5 euros", &[("más o menos 5 euros", Eq, 5.0)], ""),
            ("mas o menos €5", &[("mas o menos €5", Eq, 5.0)], ""),
            ("más o menos €5 y medio", &[("más o menos €5 y medio", Eq, 5.5)], ""),
            ("vuelos por más o menos 200 euros", &[("más o menos 200 euros", Eq, 200.0)], "vuelos"),
            // Its amount still takes its hundredths, as after `al menos`.
            ("más o menos €5 con 50 céntimos", &[("más o menos €5 con 50 céntimos", Eq, 5.5)], ""),
            // The shorter spellings of about negate nothing either.
            ("precio más menos $500", &[("$500", Eq, 500.0)], "precio menos"),
            ("cuesta más menos 5 euros", &[("5 euros", Eq, 5.0)], "cuesta menos"),
            ("más menos $500 por noche", &[("$500", Eq, 500.0)], "menos noche"),
            ("más/menos €5", &[("€5", Eq, 5.0)], "menos"),
            ("mas menos €5", &[("€5", Eq, 5.0)], "mas menos"),
            ("más y menos €5", &[("€5", Eq, 5.0)], "menos"),
            // An opening `menos` still negates.
            ("menos €5", &[("menos €5", Eq, -5.0)], ""),
            ("menos 5 euros", &[("menos 5 euros", Eq, -5.0)], ""),
        ],
    );
    assert_eq!(
        profile_money("es", "precio más menos $500"),
        (vec![("$500".to_owned(), "500".to_owned())], "precio menos".to_owned())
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

/// The money readings of `query` through the profile API as (surface,
/// decimal text), with the free text.
fn profile_money(language: &str, query: &str) -> (Vec<(String, String)>, String) {
    let profile = QueryAnalysisProfile::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .filters
        .iter()
        .filter_map(|f| match &f.kind {
            FilterKind::Money(m) => Some((f.surface.clone(), m.decimal_text.clone())),
            _ => None,
        })
        .collect();
    (rows, analysis.free_text)
}

/// Spanish subtraction keeps both amounts: the unit of the first
/// amount is no prefix for the amount after `menos`, as the symbol
/// form `10 euros menos €5` already reads and as English subtraction
/// reads. A bare count after `menos` takes no unit from before it.
#[test]
fn spanish_subtraction_keeps_the_first_amount() {
    rows(
        "es",
        &[
            ("10 euros menos 5 euros", &[("10 euros", Eq, 10.0), ("menos 5 euros", Eq, -5.0)], ""),
            (
                "100 euros menos 20 euros de descuento",
                &[("100 euros", Eq, 100.0), ("menos 20 euros", Eq, -20.0)],
                "descuento",
            ),
            ("billete 30 euros menos 5 euros", &[("30 euros", Eq, 30.0), ("menos 5 euros", Eq, -5.0)], "billete"),
            ("10 EUR menos 5 EUR", &[("10 EUR", Eq, 10.0), ("menos 5 EUR", Eq, -5.0)], ""),
            ("100 euros menos 20", &[("100 euros", Eq, 100.0)], "menos 20"),
            ("10€ menos 5€", &[("10€", Eq, 10.0), ("menos 5€", Eq, -5.0)], ""),
            ("100 dólares menos 20 dólares", &[("100 dólares", Eq, 100.0), ("menos 20 dólares", Eq, -20.0)], ""),
            ("10 euros menos €5", &[("10 euros", Eq, 10.0), ("menos €5", Eq, -5.0)], ""),
            ("menos 5 euros", &[("menos 5 euros", Eq, -5.0)], ""),
        ],
    );
    rows(
        "en",
        &[
            ("500 dollars minus 50 dollars", &[("500 dollars", Eq, 500.0), ("minus 50 dollars", Eq, -50.0)], ""),
            ("10 USD minus 5 USD", &[("10 USD", Eq, 10.0), ("minus 5 USD", Eq, -5.0)], ""),
        ],
    );
    assert_eq!(
        profile_money("es", "10 euros menos 5 euros"),
        (vec![("10 euros".to_owned(), "10".to_owned()), ("menos 5 euros".to_owned(), "-5".to_owned())], String::new())
    );
}

/// Dutch subtraction keeps both amounts for the prefix spelling as
/// for the word spelling: after a first amount, `min` before symbol
/// money signs it, never a minimum of the second amount. The rate
/// rows hold the grammar trigger `per`, so the signed grammar
/// reading is the query reading there, and the at-least family with
/// no first amount keeps its minimum beside the same trigger.
#[test]
fn dutch_subtraction_before_prefix_money_keeps_its_sign() {
    rows(
        "nl",
        &[
            ("10 euro min €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Eq, -5.0)], ""),
            ("10 euro min 5 euro per maand", &[("10 euro", Eq, 10.0), ("min 5 euro per maand", Eq, -5.0)], ""),
            ("huur 10 euro min €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Eq, -5.0)], "huur"),
            ("10 euro min €5 één cent", &[("10 euro", Eq, 10.0), ("min €5 één cent", Eq, -5.01)], ""),
            ("10 euro min €5 en een half", &[("10 euro", Eq, 10.0), ("min €5 en een half", Eq, -5.5)], ""),
            // Controls: a bare minimum price beside `per`, and the
            // signed compounds with no first amount.
            ("huur min €500 per maand", &[("min €500 per maand", Gte, 500.0)], "huur"),
            ("min €20 per persoon tot €50", &[("min €20", Gte, 20.0), ("tot €50", Lte, 50.0)], "per persoon"),
            ("min € 5 en een half", &[("min € 5 en een half", Eq, -5.5)], ""),
            ("min €5 één cent", &[("min €5 één cent", Eq, -5.01)], ""),
            ("negatief €5", &[("negatief €5", Eq, -5.0)], ""),
        ],
    );
}

/// The minutes of a Spanish clock said with `menos` are no amount of
/// the money after them: `las ocho menos veinte €45` holds the 45
/// euros, as the digits twin `10 €45` does in the grammar.
#[test]
fn spanish_clock_minutes_are_no_money_amount() {
    rows(
        "es",
        &[
            ("las ocho menos veinte €45", &[("€45", Eq, 45.0)], "ocho menos veinte"),
            (
                "a las ocho menos veinte €45",
                &[("ocho menos veinte", QueryComparisonOp::Range, 60_000.0), ("€45", Eq, 45.0)],
                "",
            ),
        ],
    );
}

/// Dutch `min` beside a maximum is the minimum of the range, never a
/// negative price, in either order and however the two bounds are
/// joined. Without a maximum the halved amount still negates, as the
/// issue row reads, and `negatief` still negates.
#[test]
fn dutch_min_beside_a_maximum_is_the_minimum() {
    rows(
        "nl",
        &[
            ("min €20 max €50", &[("min €20", Gte, 20.0), ("max €50", Lte, 50.0)], ""),
            ("prijs min 20 euro max 50 euro", &[("min 20 euro", Gte, 20.0), ("max 50 euro", Lte, 50.0)], "prijs"),
            ("huur min €500 max €900", &[("min €500", Gte, 500.0), ("max €900", Lte, 900.0)], "huur"),
            ("laptop min €500 max €1000", &[("min €500", Gte, 500.0), ("max €1000", Lte, 1000.0)], "laptop"),
            ("tussen min €20 en max €50", &[("min €20", Gte, 20.0), ("max €50", Lte, 50.0)], "tussen"),
            (
                "De entree is min €5 en max €10 per persoon.",
                &[("min €5", Gte, 5.0), ("max €10", Lte, 10.0)],
                "entree per persoon",
            ),
            ("max €50 min €20", &[("max €50", Lte, 50.0), ("min €20", Gte, 20.0)], ""),
            ("max €50, min €20", &[("max €50", Lte, 50.0), ("min €20", Gte, 20.0)], ""),
            ("min €20/max €50", &[("min €20", Gte, 20.0), ("max €50", Lte, 50.0)], ""),
            ("min € 5 en een half", &[("min € 5 en een half", Eq, -5.5)], ""),
            ("negatief €5", &[("negatief €5", Eq, -5.0)], ""),
        ],
    );
    assert_eq!(
        profile_money("nl", "min €20 max €50"),
        (vec![("€20".to_owned(), "20".to_owned()), ("€50".to_owned(), "50".to_owned())], "min max".to_owned())
    );
}

/// Dutch `min` before a plain quantity is that quantity's minimum at
/// query level, not a negative amount: no filter at all is read from
/// `min 16 gb`, as on main.
#[test]
fn dutch_min_before_a_plain_quantity_negates_nothing() {
    rows(
        "nl",
        &[
            ("laptop min 16 gb ram", &[], "laptop min 16 gb ram"),
            ("telefoon min 128 gb max €500", &[("max €500", Lte, 500.0)], "telefoon min 128 gb"),
            ("min 2 tb ssd", &[], "min 2 tb ssd"),
        ],
    );
}

/// A dash between digits and Dutch `min` still says minutes, and so
/// does a number word before it, as after digits: the length and the
/// price after it both stand. The halved word-money row after a
/// number word keeps its signed reading, as main pins it.
#[test]
fn dutch_min_after_a_dash_or_a_number_word_is_minutes() {
    rows(
        "nl",
        &[
            ("massage 30-min €45", &[("30-min", Eq, 1_800_000.0), ("€45", Eq, 45.0)], "massage"),
            ("30-min 45 euro", &[("30-min", Eq, 1_800_000.0), ("45 euro", Eq, 45.0)], ""),
            ("half uur 30-min €45", &[("30-min", Eq, 1_800_000.0), ("€45", Eq, 45.0)], "half uur"),
            ("dertig min 45 euro", &[("dertig min", Eq, 1_800_000.0), ("45 euro", Eq, 45.0)], ""),
            ("dertig min €45", &[("dertig min", Eq, 1_800_000.0), ("€45", Eq, 45.0)], ""),
            ("tien min 5 euro", &[("tien min", Eq, 600_000.0), ("5 euro", Eq, 5.0)], ""),
            ("een min €5", &[("een min", Eq, 60_000.0), ("€5", Eq, 5.0)], ""),
            ("twintig min 5 euro en een half", &[("min 5 euro en een half", Eq, -5.5)], "twintig"),
        ],
    );
}

/// A tolerance or a negator before the negation word yields no
/// negative amount, for symbol money and word money alike, in
/// English and Dutch.
#[test]
fn a_tolerance_or_negator_before_the_negation_word_negates_nothing() {
    rows(
        "en",
        &[
            ("plus or minus $5", &[("$5", Eq, 5.0)], "plus minus"),
            ("plus or minus 5 dollars", &[("5 dollars", Eq, 5.0)], "plus minus"),
            ("non negative $5 balance", &[("$5", Eq, 5.0)], "non negative balance"),
            ("non negative 5 dollars", &[("5 dollars", Eq, 5.0)], "non negative"),
            ("not minus $5", &[("$5", Eq, 5.0)], "not minus"),
            ("minus $5", &[("minus $5", Eq, -5.0)], ""),
            ("minus 5 dollars", &[("minus 5 dollars", Eq, -5.0)], ""),
        ],
    );
    rows("nl", &[("plus of min €5", &[("min €5", Gte, 5.0)], "plus")]);
    assert_eq!(
        profile_money("en", "plus or minus $5"),
        (vec![("$5".to_owned(), "5".to_owned())], "plus minus".to_owned())
    );
}

/// A number word before a spaced currency sign is that sign's amount,
/// as digits are: the count after the sign keeps its half and its
/// unit.
#[test]
fn a_number_word_before_a_spaced_sign_closes_its_amount() {
    rows(
        "en",
        &[
            ("ten $ 2 and a half liters", &[("ten $", Eq, 10.0), ("2 and a half liters", Eq, 0.0025)], ""),
            ("10 $ 2 and a half liters", &[("10 $", Eq, 10.0), ("2 and a half liters", Eq, 0.0025)], ""),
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
            // With no digits before it a bare `min` is the minimum, as
            // on main, and `negatief` is a negation after digits too.
            ("min €5", &[("min €5", Gte, 5.0)], ""),
            ("prijs min €5", &[("min €5", Gte, 5.0)], "prijs"),
            ("min 5 euro", &[("min 5 euro", Gte, 5.0)], ""),
            ("10 negatief €5", &[("negatief €5", Eq, -5.0)], "10"),
        ],
    );
}

/// Dutch `min` before a bare price is the minimum whatever else the
/// query holds: a rate (`per maand`), an upper end (`tot`), or a
/// `half`, `second` or `one` elsewhere never turns it into an exact
/// negative price. These are main's readings. The signed compounds
/// (a half of the amount itself, a named minor unit) and `negatief`
/// keep their sign, and the word spelling of a bare price follows
/// the symbol spelling.
#[test]
fn dutch_min_before_a_bare_price_stays_the_minimum_beside_other_triggers() {
    rows(
        "nl",
        &[
            ("huur min €500 per maand", &[("min €500 per maand", Gte, 500.0)], "huur"),
            ("salaris min €3000 per maand", &[("min €3000 per maand", Gte, 3000.0)], "salaris"),
            ("uurtarief min €40 per uur", &[("min €40 per uur", Gte, 40.0)], "uurtarief"),
            ("auto huren min €50 per dag", &[("min €50 per dag", Gte, 50.0)], "auto huren"),
            (
                "hotel min €50 per nacht",
                &[("min €50", Gte, 50.0), ("nacht", QueryComparisonOp::Range, 14_400_000.0)],
                "hotel per",
            ),
            ("min €5 per persoon", &[("min €5", Gte, 5.0)], "per persoon"),
            ("min €2,50 per kilo", &[("min €2,50", Gte, 2.5)], "per kilo"),
            ("min €20 per persoon tot €50", &[("min €20", Gte, 20.0), ("tot €50", Lte, 50.0)], "per persoon"),
            (
                "hotel min €50 tot €100 per nacht",
                &[("min €50", Gte, 50.0), ("tot €100", Lte, 100.0), ("nacht", QueryComparisonOp::Range, 14_400_000.0)],
                "hotel per",
            ),
            ("massage half uur min €45", &[("min €45", Gte, 45.0)], "massage half uur"),
            ("second hand fiets min €50", &[("min €50", Gte, 50.0)], "second hand fiets"),
            ("fiets min €50 one size", &[("min €50", Gte, 50.0)], "fiets one size"),
            ("half uur 30 - min €45", &[("30 - min", Eq, 1_800_000.0), ("€45", Eq, 45.0)], "half uur"),
            // Controls: the bare price, its word spelling, and the
            // signed compounds that keep their sign.
            ("min €500", &[("min €500", Gte, 500.0)], ""),
            ("huur min 500 euro per maand", &[("min 500 euro per maand", Gte, 500.0)], "huur"),
            ("min € 5 en een half", &[("min € 5 en een half", Eq, -5.5)], ""),
            ("min €5 één cent", &[("min €5 één cent", Eq, -5.01)], ""),
            ("min €5 en 50 cent", &[("min €5 en 50 cent", Eq, -5.5)], ""),
            ("min 5 euro en een half", &[("min 5 euro en een half", Eq, -5.5)], ""),
            ("min 5 euro en 50 cent", &[("min 5 euro en 50 cent", Eq, -5.5)], ""),
            ("negatief €5", &[("negatief €5", Eq, -5.0)], ""),
            ("minimaal €5", &[("minimaal €5", Gte, 5.0)], ""),
            ("plus of min €5", &[("min €5", Gte, 5.0)], "plus"),
            ("min €5 of meer", &[("min €5 of meer", Gte, 5.0)], ""),
            ("min of meer €5", &[("min of meer €5", Eq, 5.0)], ""),
            ("min €20 max €50", &[("min €20", Gte, 20.0), ("max €50", Lte, 50.0)], ""),
        ],
    );
    assert_eq!(
        profile_money("nl", "huur min €500 per maand"),
        (vec![("€500 per maand".to_owned(), "500".to_owned())], "huur min".to_owned())
    );
    assert_eq!(
        profile_money("nl", "min €5 één cent"),
        (vec![("min €5 één cent".to_owned(), "-5.01".to_owned())], String::new())
    );
}

/// A bound word right before Dutch `min` bounds a signed amount, so
/// `max min 18 graden` is at most -18 and `minimaal min 5 graden`
/// at least -5, whatever maximum stands elsewhere in the query. A
/// maximum of another kind (`max 3 maanden`) does not take the sign
/// of a temperature either. A maximum of the same kind still makes
/// `min` the minimum of a range, and a signed temperature with no
/// maximum beside it is untouched. These are main's readings but
/// for the same-kind rows, which keep the minimum reading.
#[test]
fn dutch_signed_quantities_keep_their_sign_beside_a_maximum() {
    rows(
        "nl",
        &[
            ("vriezer max min 18 graden", &[("max min 18 graden", Lte, -18.0)], "vriezer"),
            (
                "maximaal 10 graden, minimaal min 5 graden",
                &[("maximaal 10 graden", Lte, 10.0), ("minimaal min 5 graden", Gte, -5.0)],
                "",
            ),
            (
                "min 18 graden max 3 maanden houdbaar",
                &[("min 18 graden", Eq, -18.0), ("max 3 maanden", Lte, 7_776_000_000.0)],
                "houdbaar",
            ),
            ("max min 18 graden", &[("max min 18 graden", Lte, -18.0)], ""),
            ("maximaal min 5 graden", &[("maximaal min 5 graden", Lte, -5.0)], ""),
            ("vriezer maximaal min 18 graden", &[("maximaal min 18 graden", Lte, -18.0)], "vriezer"),
            ("hoogstens min 5 graden", &[("hoogstens min 5 graden", Lte, -5.0)], ""),
            ("minimaal min 5 graden", &[("minimaal min 5 graden", Gte, -5.0)], ""),
            ("minstens min 5 graden", &[("minstens min 5 graden", Gte, -5.0)], ""),
            // Controls: the signed temperature alone, a maximum of
            // the same kind, and a minimum beside a price maximum.
            ("vriezer min 18 graden", &[("min 18 graden", Eq, -18.0)], "vriezer"),
            ("min 18 graden", &[("min 18 graden", Eq, -18.0)], ""),
            (
                "temperatuur min 5 graden, max 10 graden",
                &[("min 5 graden", Gte, 5.0), ("max 10 graden", Lte, 10.0)],
                "temperatuur",
            ),
            ("min 5 graden max 10 graden", &[("min 5 graden", Gte, 5.0), ("max 10 graden", Lte, 10.0)], ""),
            (
                "huis min 100 m2 max 300000 euro",
                &[("min 100 m2", Gte, 100.0), ("max 300000 euro", Lte, 300_000.0)],
                "huis",
            ),
            ("laptop min 16 gb ram", &[], "laptop min 16 gb ram"),
        ],
    );
}

/// Every spelling of the English tolerance holds no negative amount,
/// for symbol money, word money and a plain quantity alike, as
/// `plus or minus $5` already reads. A `not` before the negation
/// word of a quantity or word money keeps main's signed reading,
/// and only `non` drops the sign.
#[test]
fn english_tolerances_and_not_keep_their_readings() {
    rows(
        "en",
        &[
            ("plus/minus $5", &[("$5", Eq, 5.0)], "plus minus"),
            ("plus minus $5", &[("$5", Eq, 5.0)], "plus minus"),
            ("plus and minus $5", &[("$5", Eq, 5.0)], "plus minus"),
            ("plus or minus $5", &[("$5", Eq, 5.0)], "plus minus"),
            ("plus/minus 5 dollars", &[("5 dollars", Eq, 5.0)], "plus minus"),
            ("plus minus 5 dollars", &[("5 dollars", Eq, 5.0)], "plus minus"),
            ("plus and minus 5 dollars", &[("5 dollars", Eq, 5.0)], "plus minus"),
            ("plus/minus 5 degrees", &[("5 degrees", Eq, 5.0)], "plus minus"),
            ("plus minus 5 degrees", &[("5 degrees", Eq, 5.0)], "plus minus"),
            ("is it not negative 5 degrees", &[("negative 5 degrees", Eq, -5.0)], "not"),
            ("not minus 5 degrees", &[("minus 5 degrees", Eq, -5.0)], "not"),
            ("not minus 5 dollars", &[("minus 5 dollars", Eq, -5.0)], "not"),
            ("not minus 5 kg", &[("minus 5 kg", Eq, -5.0)], "not"),
            // Controls: `non` still drops the sign, the symbol form
            // after `not` is untouched, and a plain negation signs.
            ("non negative 5 degrees", &[("5 degrees", Eq, 5.0)], "non negative"),
            ("non negative 5 dollars", &[("5 dollars", Eq, 5.0)], "non negative"),
            ("non negative $5", &[("$5", Eq, 5.0)], "non negative"),
            ("not minus $5", &[("$5", Eq, 5.0)], "not minus"),
            ("minus $5 and a half", &[("minus $5 and a half", Eq, -5.5)], ""),
            ("minus 5 degrees", &[("minus 5 degrees", Eq, -5.0)], ""),
        ],
    );
    assert_eq!(
        profile_money("en", "plus/minus $5"),
        (vec![("$5".to_owned(), "5".to_owned())], "plus minus".to_owned())
    );
    assert_eq!(
        profile_money("en", "not minus 5 dollars"),
        (vec![("minus 5 dollars".to_owned(), "-5".to_owned())], "not".to_owned())
    );
}

/// A word in the paragraph before a negation is no context for it,
/// through both query APIs: Dutch digits do not make the next
/// paragraph's `min` minutes, a Spanish `más` there is no `about`,
/// and an English `plus` there is no tolerance. A count in the
/// paragraph before a price sign does not close that sign either,
/// so a spaced price that opens a new paragraph still prices its
/// count and the `min` after it is no minutes. In one paragraph
/// every one of those readings still closes or signs as before.
#[test]
fn a_paragraph_break_ends_the_context_of_a_negation_and_a_price_sign() {
    rows(
        "nl",
        &[
            ("30\n\nmin 5 euro en een half", &[("min 5 euro en een half", Eq, -5.5)], "30"),
            ("20\n\n€ 1200 min 60 m2", &[("€ 1200", Eq, 1200.0), ("min 60 m2", Gte, 60.0)], "20"),
            ("€ 1200 min 60 m2", &[("€ 1200", Eq, 1200.0), ("min 60 m2", Gte, 60.0)], ""),
            ("20 € 1200 min 60 m2", &[("1200 min", Eq, 72_000_000.0), ("60 m2", Eq, 60.0)], "20"),
        ],
    );
    rows("es", &[("más\n\nmenos €5", &[("menos €5", Eq, -5.0)], ""), ("más menos €5", &[("€5", Eq, 5.0)], "menos")]);
    rows(
        "en",
        &[("plus\n\nminus $5", &[("minus $5", Eq, -5.0)], "plus"), ("plus minus $5", &[("$5", Eq, 5.0)], "plus minus")],
    );
    assert_eq!(
        profile_money("nl", "10 euro\n\nmin €5 per maand"),
        (vec![("10 euro".to_owned(), "10".to_owned()), ("€5 per maand".to_owned(), "5".to_owned())], "min".to_owned())
    );
    assert_eq!(profile_money("es", "más\n\nmenos €5"), (vec![("menos €5".to_owned(), "-5".to_owned())], String::new()));
}
