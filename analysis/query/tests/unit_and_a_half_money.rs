//! Money with a half after its unit (`5 dollars and a half`, `5 euros y
//! medio`, `3 euro en een half`) is the amount and half of its unit: 5.5
//! dollars, as `5.5 dollars` reads. A half after an amount that is no
//! whole count of the unit (`3.5 dollars and a half`, `5 million dollars
//! and a half`) is refused, and a half that starts another unit or sits
//! after a paragraph break leaves the money before it as it is. One line
//! break between the unit and the half reads as a space.

use turbo_query::{Currency, Date, NumberNotation, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// A filter as its surface, comparison, and for money its decimal and
/// currency.
type Row = (String, QueryComparisonOp, Option<(String, Currency)>);

/// Each filter of `query` with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => Some((raw.decimal_text.clone(), raw.currency)),
                _ => None,
            };
            (filter.surface.clone(), filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

fn usd() -> Currency {
    Currency::parse("USD").unwrap()
}

fn eur() -> Currency {
    Currency::parse("EUR").unwrap()
}

fn gbp() -> Currency {
    Currency::parse("GBP").unwrap()
}

fn cny() -> Currency {
    Currency::parse("CNY").unwrap()
}

fn xbt() -> Currency {
    Currency::parse("XBT").unwrap()
}

/// Each query is one money filter over all of it, with the amount and a
/// half of its unit, and no free text.
#[test]
fn money_with_a_half_after_its_unit_reads_the_half() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, decimal, currency) in [
            ("3 dollars and a half", "3.5", usd()),
            ("5 dollars and a half", "5.5", usd()),
            ("5 Dollars And A Half", "5.5", usd()),
            ("5 DOLLARS AND A HALF", "5.5", usd()),
            ("3 dollars and half", "3.5", usd()),
            ("3 USD and a half", "3.5", usd()),
            ("120 dollars and a half", "120.5", usd()),
            ("5 euros y medio", "5.5", eur()),
            ("5 euros y media", "5.5", eur()),
            ("3 euros  y medio", "3.5", eur()),
            ("3 euro en een half", "3.5", eur()),
            ("3 euro en half", "3.5", eur()),
            ("3 EURO EN EEN HALF", "3.5", eur()),
            ("3 dollars\nand a half", "3.5", usd()),
        ] {
            let (got, free) = rows(&analyzer, query);
            let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), currency)))];
            if got != want || !free.is_empty() {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison before the money bounds the amount with its half, as it
/// bounds the decimal: `more than 5 dollars and a half` is above 5.5.
#[test]
fn a_comparison_bounds_the_amount_with_its_half() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("more than 5 dollars and a half", "more than 5.5 dollars"),
            ("less than 3 euros y medio", "less than 3.5 euros"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, twin);
            let values = |r: &[Row]| r.iter().map(|(_, op, m)| (*op, m.clone())).collect::<Vec<_>>();
            let whole = got.len() == 1 && query.ends_with(got[0].0.as_str()) && free.is_empty();
            if want.is_empty() || values(&got) != values(&want) || !whole {
                failures.push(format!(
                    "{language} {query:?}: got {got:?}, free {free:?}; want the values of {twin:?}: {want:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half after an amount that is no whole count of the unit right
/// before it has no one reading: it leaves no money filter, and the
/// whole query stays free text.
#[test]
fn a_half_after_a_fraction_or_a_scale_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for query in ["3.5 dollars and a half", "5 million dollars and a half", "3,5 euro en een half"] {
            let (got, free) = rows(&analyzer, query);
            let words = query.split(' ').filter(|w| !matches!(*w, "and" | "a" | "en" | "een")).collect::<Vec<_>>();
            if !got.is_empty() || words.iter().any(|w| !free.contains(w)) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half that starts another unit, or one after a paragraph break or a
/// comma, leaves the money before it as the query's first part reads
/// alone. A currency or percent sign after the half, spaced or glued, is
/// the half's unit too, also when the amount took the half in (`$5 and a
/// half` reads 5.5 alone).
#[test]
fn money_before_another_half_keeps_its_amount() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, first) in [
            ("3 dollars", "3 dollars"),
            ("3 dollars and a half liter", "3 dollars"),
            ("3 euros y medio litro", "3 euros"),
            ("3 euro en een half liter", "3 euro"),
            ("3 dollars\n\nand a half", "3 dollars"),
            ("3 dollars, and a half", "3 dollars"),
            ("5 dollars and a half percent", "5 dollars"),
            ("5 euro en een half procent", "5 euro"),
            ("5 euro en een half uur", "5 euro"),
            // A unit word that is also a common word is the half's.
            ("5 dollars and a half cup of coffee", "5 dollars"),
            ("5 dollars and a half yard", "5 dollars"),
            // The half starts a count of its own.
            ("5 dollars and half a dozen eggs", "5 dollars"),
            ("5 dollars and a half dozen eggs", "5 dollars"),
            ("5 euros y medio millón", "5 euros"),
            // A currency or percent sign after the half is the half's.
            ("5 dollars and a half €", "5 dollars"),
            ("5 dollars and a half€", "5 dollars"),
            ("5 dollars and a half $", "5 dollars"),
            ("5 euros and a half £", "5 euros"),
            ("€50 and a half $", "€50"),
            ("5 dollars and a half %", "5 dollars"),
            ("5 dollars and a half \u{2030}", "5 dollars"),
            ("5 euros y medio $", "5 euros"),
            ("3 euro en een half €", "3 euro"),
            // So is a unit after a half the amount took in.
            ("$5 and a half percent", "$5"),
            ("$5 and a half cents", "$5"),
            ("$5 and a half hours", "$5"),
            ("$5 and a half euro", "$5"),
            ("$5 and a half €", "$5"),
            ("$5 and a half£", "$5"),
            ("€3 and a half %", "€3"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, first);
            if want.is_empty() || got.first() != want.first() {
                failures.push(format!("{language} {query:?}: got {got:?}; want first {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The word after the half is no unit of the joining word's language, so
/// the half is the money's: `of` is no Spanish degree spelling after an
/// English half, `in` no inch, `o` no degree sign, `all` no currency code,
/// and a currency sign before a digit starts the next amount.
#[test]
fn a_half_before_a_word_that_is_no_unit_is_the_moneys() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, surface, decimal, currency) in [
            ("5 dollars and a half of the profit", "5 dollars and a half", "5.5", usd()),
            ("5 dollars and a half in cash", "5 dollars and a half", "5.5", usd()),
            ("5 dollars and a half all in", "5 dollars and a half", "5.5", usd()),
            ("$5 and a half in fees", "$5 and a half", "5.5", usd()),
            ("50€ and a half of it", "50€ and a half", "50.5", eur()),
            ("3 euro en een half in de winkel", "3 euro en een half", "3.5", eur()),
            // A sign before a digit is the next amount's.
            ("5 dollars and a half $3 more", "5 dollars and a half", "5.5", usd()),
            ("5 dollars and a half €3", "5 dollars and a half", "5.5", usd()),
        ] {
            let (got, free) = rows(&analyzer, query);
            let want = (surface.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), currency)));
            if got.first() != Some(&want) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want first {want:?}"));
            }
        }
    }
    // The words behind the half bound the money (`o` is no degree sign).
    for language in LANGUAGES {
        let (got, free) = rows(&analyzer(language), "5 euros y medio o más");
        let want = ("5 euros y medio o más".to_owned(), QueryComparisonOp::Gte, Some(("5.5".to_owned(), eur())));
        assert_eq!((got, free), (vec![want], String::new()), "{language}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Mixed numbers, digit fractions, prefix/suffix scales, decimal+scale
/// forms, and M-prefixed currency codes with a closing half are refused
/// without leaving a shorter inner money filter behind.
#[test]
fn fractions_and_prefix_scales_with_a_half_are_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for query in [
            "1 1/2 dollars and a half",
            "1/2 dollar and a half",
            "3/4 dollars and a half",
            "$5 million and a half",
            "USD 5 million and a half",
            "€5 million and a half",
            "$3.5 million and a half",
            "USD 3.5 million and a half",
            "$5 billion and a half",
            "$5 thousand and a half",
            "5 MUSD and a half",
            "$5M and a half",
            "3.5€ and a half",
        ] {
            let (got, _) = rows(&analyzer, query);
            if !got.is_empty() {
                failures.push(format!("{language} {query:?}: got {got:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Minor currency units add half of the minor unit at scale `e + 1`,
/// including multiples of the major unit (`100 cents and a half` = 1.005).
#[test]
fn minor_currency_units_add_half_of_the_minor_unit() {
    let mut failures = Vec::new();
    let en = analyzer("en");
    for (query, decimal, currency) in [
        ("5 cents and a half", "0.055", usd()),
        ("50 cents and a half", "0.505", usd()),
        ("100 cents and a half", "1.005", usd()),
        ("500 cents and a half", "5.005", usd()),
        ("5 pence and a half", "0.055", gbp()),
        ("100 pence and a half", "1.005", gbp()),
        ("10 jiao and a half", "1.05", cny()),
        ("1000 millibitcoins and a half", "1.0005", xbt()),
        ("100000000 satoshis and a half", "1.000000005", xbt()),
    ] {
        let (got, free) = rows(&en, query);
        let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), currency)))];
        if got != want || !free.is_empty() {
            failures.push(format!("en {query:?}: got {got:?}, free {free:?}; want {want:?}"));
        }
    }
    let es = analyzer("es");
    for (query, decimal, currency) in [("5 céntimos y medio", "0.055", usd()), ("100 céntimos y medio", "1.005", usd())]
    {
        let (got, free) = rows(&es, query);
        let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), currency)))];
        if got != want || !free.is_empty() {
            failures.push(format!("es {query:?}: got {got:?}, free {free:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Spelled counts past ten, zero, trailing currency symbols, and Dutch
/// spelled amounts read the closing half, with canonical zero coefficients.
#[test]
fn spelled_counts_trailing_symbols_and_zero_read_the_half() {
    let mut failures = Vec::new();
    for (language, cases) in [
        (
            "en",
            vec![
                ("zero dollars and a half", "0.5", "5", 1, usd()),
                ("0 dollars and a half", "0.5", "5", 1, usd()),
                ("$0 and a half", "0.5", "5", 1, usd()),
                ("eleven dollars and a half", "11.5", "115", 1, usd()),
                ("twelve dollars and a half", "12.5", "125", 1, usd()),
                ("fifteen dollars and a half", "15.5", "155", 1, usd()),
                ("twenty dollars and a half", "20.5", "205", 1, usd()),
                ("1,200 dollars and a half", "1200.5", "12005", 1, usd()),
                ("50€ and a half", "50.5", "505", 1, eur()),
                ("50 € and a half", "50.5", "505", 1, eur()),
                ("5$ and a half", "5.5", "55", 1, usd()),
            ],
        ),
        ("es", vec![("veinte dólares y medio", "20.5", "205", 1, usd())]),
        (
            "nl",
            vec![
                ("1.200 dollars and a half", "1200.5", "12005", 1, usd()),
                ("twee euro en een half", "2.5", "25", 1, eur()),
                ("vijf euro en een half", "5.5", "55", 1, eur()),
                ("tien euro en een half", "10.5", "105", 1, eur()),
                ("twintig euro en een half", "20.5", "205", 1, eur()),
                ("50€ en een half", "50.5", "505", 1, eur()),
            ],
        ),
    ] {
        let analyzer = analyzer(language);
        for (query, decimal, coeff, scale, currency) in cases {
            let plan = analyzer.analyze(query).unwrap();
            let ok = plan.filters.len() == 1
                && plan.free_text.is_empty()
                && plan.filters[0].surface == query
                && matches!(
                    &plan.filters[0].payload,
                    StructuredFilterPayload::Money { raw, .. }
                        if raw.decimal_text == decimal
                            && raw.coefficient == coeff
                            && raw.scale == scale
                            && raw.currency == currency
                );
            if !ok {
                failures.push(format!(
                    "{language} {query:?}: got {:?}, free {:?}; want {decimal} ({coeff}e-{scale}) {currency:?}",
                    plan.filters, plan.free_text
                ));
            }
        }
    }
    let en = analyzer("en");
    let (got, free) = rows(&en, "more than twenty dollars and a half");
    let (want, _) = rows(&en, "more than 20.5 dollars");
    assert_eq!(got.len(), 1);
    assert!(free.is_empty());
    assert_eq!(got[0].1, want[0].1);
    assert_eq!(got[0].2, want[0].2);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In Dutch the dot groups and the comma marks the decimal: `1.200`
/// reads with its half above, while `1,200`, one and two tenths, is no
/// whole count and refuses as `1.2 dollars and a half` does in English.
#[test]
fn dutch_decimal_with_a_half_refuses() {
    let analyzer = analyzer("nl");
    let plan = analyzer.analyze("1,200 dollars and a half").unwrap();
    assert!(plan.filters.is_empty(), "got {:?}, free {:?}", plan.filters, plan.free_text);
}

/// A zero says the same where the comma marks the decimal: `0,000` is a
/// decimal zero, signed or not, and takes no half in the Dutch and
/// Spanish profiles, while the grouping `0.000.000` keeps it.
#[test]
fn a_decimal_zero_takes_no_half_where_the_comma_marks_the_decimal() {
    for (language, query) in [
        ("nl", "0,000 euro en een half"),
        ("nl", "-0,000 euro en een half"),
        ("es", "0,000 euros y medio"),
        ("es", "-0,000 euros y medio"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{language} {query}: got {:?}, free {:?}", plan.filters, plan.free_text);
    }
    let want = vec![("0.000.000 euros y medio".to_owned(), QueryComparisonOp::Eq, Some(("0.5".to_owned(), eur())))];
    assert_eq!(rows(&analyzer("es"), "0.000.000 euros y medio"), (want, String::new()));
}

/// A Dutch profile set to the notation where the comma groups has two
/// readings of `1,200 dollars` over one span: the extractor's 1200 and
/// the Dutch grammar's 1.2. The extractor's is the one a query keeps, so
/// the half joins it and the grammar's reading does not refuse both.
/// `1.200` is a decimal in that notation and refuses.
#[test]
fn one_reading_per_span_keeps_the_count_of_a_set_notation() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_number_notation(NumberNotation::LatinUs)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for (query, decimal) in [("1,200 dollars", "1200"), ("1,200 dollars and a half", "1200.5")] {
        let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), usd())))];
        assert_eq!(rows(&analyzer, query), (want, String::new()), "{query}");
    }
    let plan = analyzer.analyze("1.200 dollars and a half").unwrap();
    assert!(plan.filters.is_empty(), "got {:?}, free {:?}", plan.filters, plan.free_text);
}

/// An English profile set to the notation where the dot groups reads a
/// dot decimal as no number: a set notation is the only one.
#[test]
fn explicit_latin_eu_on_en_reads_no_dot_decimal() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_number_notation(NumberNotation::LatinEu)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze("1.5 dollars").unwrap();
    assert!(plan.filters.is_empty(), "got {:?}, free {:?}", plan.filters, plan.free_text);
}

/// `5 dollars and a half percent` keeps both the money filter and the
/// percentage filter (`a half percent` = 0.5%).
#[test]
fn money_does_not_steal_half_of_following_percent() {
    let en = analyzer("en");
    let plan = en.analyze("5 dollars and a half percent").unwrap();
    assert_eq!(plan.filters.len(), 2, "got {:?}", plan.filters);
    assert_eq!(plan.filters[0].surface, "5 dollars");
    assert!(matches!(
        &plan.filters[0].payload,
        StructuredFilterPayload::Money { raw, .. } if raw.decimal_text == "5" && raw.currency == usd()
    ));
    assert!(matches!(
        &plan.filters[1].payload,
        StructuredFilterPayload::Quantity { raw, .. } if raw.is_percent && raw.decimal_text == "0.5"
    ));
}

#[test]
fn a_half_keeps_the_sign_of_zero() {
    for language in LANGUAGES {
        let a = analyzer(language);
        for (query, decimal) in
            [("-0 dollars and a half", "-0.5"), ("−0 dollars and a half", "-0.5"), ("0 dollars and a half", "0.5")]
        {
            let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), usd())))];
            assert_eq!(rows(&a, query), (want, String::new()), "{language} {query}");
        }
    }
    let query = "minus zero dollars and a half";
    let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some(("-0.5".to_owned(), usd())))];
    assert_eq!(rows(&analyzer("en"), query), (want, String::new()));
    for (query, decimal) in [("minus 0 dollars and a half", "-0.5"), ("minus 5 dollars and a half", "-5.5")] {
        let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), usd())))];
        assert_eq!(rows(&analyzer("en"), query), (want, String::new()), "{query}");
    }
}

/// A sign after a half that a trailing-symbol amount took in is the
/// half's unit too: `50€ and a half $` keeps 50 euros, as does the Dutch
/// twin, which the grammars read the same way.
#[test]
fn a_sign_after_the_half_of_a_trailing_symbol_amount_is_the_halfs() {
    for language in LANGUAGES {
        let a = analyzer(language);
        for (query, surface, decimal) in [
            ("50€ and a half $", "50€", "50"),
            ("50 € and a half £", "50 €", "50"),
            ("50 € en een half $", "50 €", "50"),
        ] {
            let (got, free) = rows(&a, query);
            let want = (surface.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), eur())));
            assert_eq!(got.first(), Some(&want), "{language} {query:?}: got {got:?}, free {free:?}");
        }
    }
}
