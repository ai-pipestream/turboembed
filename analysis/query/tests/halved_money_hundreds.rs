//! Money with a half after a hundred or a grouped numeral. A grouped
//! numeral is a whole count written in digits, so the half after its
//! unit is half of that unit and a rate can follow, as after the same
//! count written without separators (`1,200 dollars and a half per hour`
//! reads as `1200 dollars and a half per hour`). After a hundred or a
//! scale the half may be half of the hundred (`ciento y medio` is 150),
//! so money with such a half has no reading, whether the half comes
//! after the unit (`cien euros y medio`) or inside the number (`a hundred
//! and a half dollars`), with or without a rate, in `en`, `es` and `nl`.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// A filter as its surface and comparison, and for money its decimal,
/// currency and rate.
type Row = (String, QueryComparisonOp, Option<(String, Currency, Option<String>)>);

/// Each filter of `query` with the free text left over.
fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer(language).analyze(query).unwrap();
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
            (filter.surface.clone(), filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

/// One money filter over the whole query.
fn whole(query: &str, amount: &str, code: &str, per: Option<&str>) -> (Vec<Row>, String) {
    let money = Some((amount.to_owned(), Currency::parse(code).unwrap(), per.map(str::to_owned)));
    (vec![(query.to_owned(), QueryComparisonOp::Eq, money)], String::new())
}

/// A grouped numeral before the unit counts it as its digits do: the
/// half is half of the unit, and a rate after the half reads as one.
#[test]
fn a_half_after_a_grouped_numeral_is_half_of_the_unit() {
    let mut failures = Vec::new();
    for (language, query, amount, code, per) in [
        ("en", "1,200 dollars and a half", "1200.5", "USD", None),
        ("en", "1,000 dollars and a half", "1000.5", "USD", None),
        ("en", "1,200 dollars and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "1,200 Dollars And A Half Per Hour", "1200.5", "USD", Some("h")),
        ("en", "1,200 dollars and a half an hour", "1200.5", "USD", Some("h")),
        ("en", "1,000,000 dollars and a half per hour", "1000000.5", "USD", Some("h")),
        ("en", "-1,200 dollars and a half per hour", "-1200.5", "USD", Some("h")),
        ("es", "1.200 euros y medio por hora", "1200.5", "EUR", Some("h")),
        ("nl", "1.200 euro en een half per uur", "1200.5", "EUR", Some("h")),
    ] {
        let want = whole(query, amount, code, per);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

/// A half after a hundred or a scale, after the unit or inside the
/// number, leaves the money with no reading: the phrase is free text.
#[test]
fn a_half_after_a_hundred_has_no_reading() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("es", "cien euros y medio", "cien euros medio"),
        ("es", "cien euros y medio por hora", "cien euros medio hora"),
        ("es", "ciento cinco euros y medio por hora", "ciento cinco euros medio hora"),
        ("es", "ciento y medio euros", "ciento medio euros"),
        ("es", "ciento y medio euros por hora", "ciento medio euros hora"),
        ("nl", "honderd euro en een half per uur", "honderd euro half per uur"),
        ("nl", "honderd en een half euro", "honderd half euro"),
        ("nl", "honderd en een half euro per uur", "honderd half euro per uur"),
        ("en", "three hundred dollars and a half per hour", "three hundred dollars half per hour"),
        ("en", "a hundred dollars and a half", "hundred dollars half"),
        ("en", "a hundred and a half dollars", "hundred half dollars"),
        ("en", "one hundred and a half dollars", "one hundred half dollars"),
        ("en", "three hundred and a half dollars", "three hundred half dollars"),
        ("en", "a hundred and a half dollars per hour", "hundred half dollars per hour"),
        ("en", "a thousand and a half dollars", "thousand half dollars"),
        ("en", "A Hundred And A Half Dollars", "Hundred Half Dollars"),
    ] {
        let got = rows(language, query);
        let want = (Vec::new(), free.to_owned());
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

/// A half after a count below a hundred, after the ones of a hundred, or
/// after a million keeps its reading.
#[test]
fn neighbouring_forms_are_unchanged() {
    let mut failures = Vec::new();
    for (language, query, amount, code, per) in [
        ("en", "1200 dollars and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "three and a half dollars", "3.5", "USD", None),
        ("en", "one hundred and five and a half dollars", "105.5", "USD", None),
        ("en", "one million and a half dollars", "1500000", "USD", None),
        ("en", "1,200 dollars", "1200", "USD", None),
        ("en", "1,200 dollars per hour", "1200", "USD", Some("h")),
        ("es", "treinta y cinco euros y medio por hora", "35.5", "EUR", Some("h")),
        ("nl", "drie euro en een half per uur", "3.5", "EUR", Some("h")),
    ] {
        let want = whole(query, amount, code, per);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    for (language, query, free) in [
        ("en", "1.000 dollars and a half", "1.000 dollars half"),
        ("en", "1,200.5 dollars and a half", "1,200.5 dollars half"),
        ("en", "1,20 dollars and a half per hour", "1,20 dollars half per hour"),
    ] {
        let got = rows(language, query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}
