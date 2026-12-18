//! Money with a half after a count grouped by thousands (`1,200 dollars
//! and a half per hour`, `1 200 euros y medio por hora`) reads as its
//! decimal twin (`1200.5 dollars per hour`), as a plain count does,
//! while a numeral with a fraction (`3.0`, `1.200` read as 1.2 in
//! English, `1,200.00`) takes no half. A dash
//! before a character that starts no word or numeral of the grammar's
//! (`-½`) leaves the half to the money in every profile.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter of `query` as whether it covers the whole query, its
/// comparison and, for money, its decimal, currency and rate, with the
/// free text left over.
type Shape = (Vec<(bool, QueryComparisonOp, Option<(String, Currency, Option<String>)>)>, String);

fn shape(analyzer: &OnePassQueryAnalyzer, query: &str) -> Shape {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.currency, raw.per.clone()))
                }
                _ => None,
            };
            (filter.surface == query, filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

/// In `en` each query is one money rate over all of it, as its decimal
/// twin is.
#[test]
fn a_rate_after_a_grouped_count_and_a_half_reads_as_its_decimal_twin() {
    let usd = Currency::parse("USD").unwrap();
    let en = analyzer("en");
    let mut failures = Vec::new();
    for (query, twin, decimal, per) in [
        ("1,200 dollars and a half per hour", "1200.5 dollars per hour", "1200.5", "h"),
        ("1 200 dollars and a half per hour", "1200.5 dollars per hour", "1200.5", "h"),
        ("-1,200 dollars and a half per hour", "-1200.5 dollars per hour", "-1200.5", "h"),
        ("minus 1,200 dollars and a half per hour", "minus 1200.5 dollars per hour", "-1200.5", "h"),
        ("1,000,000 dollars and a half per hour", "1000000.5 dollars per hour", "1000000.5", "h"),
        ("10,000 dollars and a half an hour", "10000.5 dollars an hour", "10000.5", "h"),
        ("1,500 dollars and a half a month", "1500.5 dollars a month", "1500.5", "mo"),
    ] {
        let want =
            (vec![(true, QueryComparisonOp::Eq, Some((decimal.to_owned(), usd, Some(per.to_owned()))))], String::new());
        let (got, twin_got) = (shape(&en, query), shape(&en, twin));
        if got != want || twin_got != want {
            failures.push(format!("en {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In `es` and `nl` a count grouped by thousands takes the rate after
/// the half too, as its decimal twin does.
#[test]
fn a_rate_after_a_grouped_count_and_a_half_reads_as_its_twin_in_es_and_nl() {
    let eur = Currency::parse("EUR").unwrap();
    let mut failures = Vec::new();
    for (language, query, twin, decimal) in [
        ("es", "1 200 euros y medio por hora", "1200,5 euros por hora", "1200.5"),
        ("es", "1.000.000 euros y medio por hora", "1000000,5 euros por hora", "1000000.5"),
        ("nl", "1 200 euro en een half per uur", "1200,5 euro per uur", "1200.5"),
        ("nl", "1.000.000 euro en een half per uur", "1000000,5 euro per uur", "1000000.5"),
    ] {
        let a = analyzer(language);
        let want =
            (vec![(true, QueryComparisonOp::Eq, Some((decimal.to_owned(), eur, Some("h".to_owned()))))], String::new());
        let (got, twin_got) = (shape(&a, query), shape(&a, twin));
        if got != want || twin_got != want {
            failures.push(format!("{language} {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A numeral with a fraction is no whole count: the half and the rate
/// stay free text with it.
#[test]
fn a_grouped_numeral_with_a_fraction_takes_no_half() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("en", "3.0 dollars and a half per hour", "3.0 dollars half per hour"),
        ("en", "1.200 dollars and a half per hour", "1.200 dollars half per hour"),
        ("en", "1,200.00 dollars and a half per hour", "1,200.00 dollars half per hour"),
        ("es", "3,0 euros y medio por hora", "3,0 euros medio hora"),
        ("es", "1.200,00 euros y medio por hora", "1.200,00 euros medio hora"),
        ("nl", "3,0 euro en een half per uur", "3,0 euro half per uur"),
        ("nl", "1.200,00 euro en een half per uur", "1.200,00 euro half per uur"),
    ] {
        let got = shape(&analyzer(language), query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}: got {got:?}; want no filter, free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `½`, `²` and `٣` start no word or numeral of the grammar's, so a dash
/// before them is no dash before a word: the money keeps its half in
/// `en`, where the grammar reads it, and in `nl`, where the query does.
/// A dash before a letter outside ASCII takes the half in both.
#[test]
fn a_dash_before_a_character_that_starts_no_word_leaves_the_half_with_the_money() {
    let usd = Currency::parse("USD").unwrap();
    let mut failures = Vec::new();
    for profile in ["en", "nl"] {
        let a = analyzer(profile);
        for (query, decimal) in [
            ("5 dollars and a half -\u{bd}", "5.5"),
            ("5 dollars and a half -\u{b2}", "5.5"),
            ("5 dollars and a half -\u{663}", "5.5"),
            ("5 dollars and a half -\u{e9}t\u{e9}", "5"),
            ("5 dollars and a half-\u{e9}t\u{e9}", "5"),
        ] {
            let (got, _) = shape(&a, query);
            if got.first().and_then(|(_, _, money)| money.clone()) != Some((decimal.to_owned(), usd, None)) {
                failures.push(format!("{profile} {query:?}: got {got:?}; want the money {decimal} USD first"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
