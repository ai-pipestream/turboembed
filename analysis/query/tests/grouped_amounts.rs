//! A numeral grouped with a dot in the `es` and `nl` profiles counts
//! thousands, as their unit grammars read it before a rate: `1.200
//! euros` is 1200 euros, as `1.200 euros por hora` is 1200 an hour. A
//! dot that groups nothing (`1.5`) stays a decimal, as the grammars read
//! it, and the `en` profile keeps the dot as its decimal mark.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// A filter as its surface and comparison, and its amount: money as its
/// decimal, currency and rate, a quantity as its decimal and unit.
type Row = (String, QueryComparisonOp, Option<(String, String, Option<String>)>);

/// Each filter of `query` with the free text left over.
fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer(language).analyze(query).unwrap();
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let amount = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.currency.to_string(), raw.per.clone()))
                }
                StructuredFilterPayload::Quantity { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.unit.clone(), None))
                }
                _ => None,
            };
            (filter.surface.clone(), filter.comparison, amount)
        })
        .collect();
    (rows, plan.free_text)
}

/// One filter over the whole query.
fn whole(query: &str, amount: &str, unit: &str, per: Option<&str>) -> (Vec<Row>, String) {
    let amount = Some((amount.to_owned(), unit.to_owned(), per.map(str::to_owned)));
    (vec![(query.to_owned(), QueryComparisonOp::Eq, amount)], String::new())
}

fn check(cases: &[(&str, &str, &str, &str, Option<&str>)]) {
    let mut failures = Vec::new();
    for &(language, query, amount, unit, per) in cases {
        let want = whole(query, amount, unit, per);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn a_dot_grouped_amount_counts_thousands_in_es_and_nl() {
    check(&[
        ("es", "1.200 euros", "1200", "EUR", None),
        ("es", "1.200 Euros", "1200", "EUR", None),
        ("es", "12.000 euros", "12000", "EUR", None),
        ("es", "1.234.567 euros", "1234567", "EUR", None),
        ("es", "1.200 dólares", "1200", "USD", None),
        ("es", "€1.200", "1200", "EUR", None),
        ("es", "1.200,50 euros", "1200.50", "EUR", None),
        ("es", "1.200 euros y medio", "1200.5", "EUR", None),
        ("es", "1.200 km", "1200", "km", None),
        ("nl", "1.200 euro", "1200", "EUR", None),
        ("nl", "12.000 euro", "12000", "EUR", None),
        ("nl", "1.200 km", "1200", "km", None),
        // The rate reads as before.
        ("es", "1.200 euros por hora", "1200", "EUR", Some("h")),
        ("nl", "1.200 euro per uur", "1200", "EUR", Some("h")),
        ("es", "1.200 euros y medio por hora", "1200.5", "EUR", Some("h")),
    ]);
}

#[test]
fn a_comma_is_the_decimal_mark_in_es_and_nl() {
    check(&[
        ("es", "1,5 euros", "1.5", "EUR", None),
        ("es", "12,50 euros", "12.50", "EUR", None),
        ("es", "3,5 kg", "3.5", "kg", None),
        ("nl", "1,5 euro", "1.5", "EUR", None),
        ("es", "1,5 euros por hora", "1.5", "EUR", Some("h")),
    ]);
}

#[test]
fn a_dot_that_groups_nothing_stays_a_decimal() {
    check(&[
        ("es", "1.5 euros", "1.5", "EUR", None),
        ("es", "12.50 euros", "12.50", "EUR", None),
        ("es", "3.5 kg", "3.5", "kg", None),
        ("nl", "1.5 euro", "1.5", "EUR", None),
        ("es", "1.5 euros por hora", "1.5", "EUR", Some("h")),
        // English keeps the dot as its decimal mark.
        ("en", "1.000 dollars", "1.000", "USD", None),
        ("en", "1,200 dollars", "1200", "USD", None),
        ("en", "1.5 dollars", "1.5", "USD", None),
    ]);
}

/// A dot after a head that starts with a zero groups nothing: `0.683` is
/// the fraction in `es` and `nl`, as their unit grammars read it before a
/// rate, never 683.
#[test]
fn a_dot_after_a_zero_head_is_a_decimal_in_es_and_nl() {
    check(&[
        ("es", "0.683 euros", "0.683", "EUR", None),
        ("es", "00.683 euros", "0.683", "EUR", None),
        ("es", "01.200 euros", "1.200", "EUR", None),
        ("es", "0.000 euros", "0.000", "EUR", None),
        ("es", "$0.683", "0.683", "USD", None),
        ("es", "€0.683", "0.683", "EUR", None),
        ("es", "0.683 EUR", "0.683", "EUR", None),
        ("es", "EUR 0.683", "0.683", "EUR", None),
        ("es", "0.683 dollars", "0.683", "USD", None),
        ("es", "0.683 kg", "0.683", "kg", None),
        // The unit grammar reads a quantity (main's #4304) and writes its
        // decimal without trailing zeros, as `1.200 kg` in `en` is 1.2.
        ("es", "01.200 kg", "1.2", "kg", None),
        ("nl", "0.683 euro", "0.683", "EUR", None),
        ("nl", "01.200 euro", "1.200", "EUR", None),
        ("nl", "0.683 kg", "0.683", "kg", None),
        // The plain amount and the rate agree, and so does a currency
        // only the unit grammar names.
        ("es", "0.683 euros por hora", "0.683", "EUR", Some("h")),
        ("nl", "0.683 euro per uur", "0.683", "EUR", Some("h")),
        ("es", "0.683 dólares", "0.683", "USD", None),
        // A head that starts with another digit groups as before, and a
        // comma after a zero is the decimal mark.
        ("es", "10.683 euros", "10683", "EUR", None),
        ("es", "100.200 euros", "100200", "EUR", None),
        ("es", "0,683 euros", "0.683", "EUR", None),
        ("nl", "0,5 kg", "0.5", "kg", None),
    ]);
    // Beside a grouped amount each numeral keeps its own reading.
    let (both, free) = rows("es", "0.683 euros y 1.200 dólares");
    let amounts: Vec<_> = both.into_iter().filter_map(|row| row.2).map(|(amount, unit, _)| (amount, unit)).collect();
    assert_eq!(amounts, [("0.683".to_owned(), "EUR".to_owned()), ("1200".to_owned(), "USD".to_owned())]);
    assert_eq!(free, "");
    // A zero head before two separators is no number in either notation.
    for query in ["0.683.000 euros", "0.683,50 euros"] {
        assert_eq!(rows("es", query), (Vec::new(), query.to_owned()), "{query}");
    }
}
