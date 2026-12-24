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
        ("es", "1.200 euros y medio", "1200.5", "EUR", None),
        ("nl", "1.200 euro en een half", "1200.5", "EUR", None),
        // Grouped by a space of any kind, or the Indian way.
        ("en", "1 200 dollars and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "1\u{a0}200 dollars and a half", "1200.5", "USD", None),
        ("en", "1\u{a0}200 dollars and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "1\u{202f}200 dollars and a half", "1200.5", "USD", None),
        ("en", "1\u{202f}200 dollars and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "1\u{2009}200 dollars and a half", "1200.5", "USD", None),
        ("en", "12,34,567 dollars and a half", "1234567.5", "USD", None),
        ("en", "1,23,456 dollars and a half", "123456.5", "USD", None),
        ("en", "12,34,567 dollars and a half per hour", "1234567.5", "USD", Some("h")),
        ("es", "1 200 euros y medio", "1200.5", "EUR", None),
        ("en", "1 200 euros y medio", "1200.5", "EUR", None),
        ("es", "1 200 euros y medio por hora", "1200.5", "EUR", Some("h")),
        ("es", "1\u{202f}200 euros y medio", "1200.5", "EUR", None),
        ("es", "1\u{202f}200 euros y medio por hora", "1200.5", "EUR", Some("h")),
        ("nl", "1\u{202f}200 euro en een half", "1200.5", "EUR", None),
        ("nl", "1\u{202f}200 euro en een half per uur", "1200.5", "EUR", Some("h")),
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
        ("en", "five hundred dollars and a half", "five hundred dollars half"),
        ("es", "doscientos dólares y medio", "doscientos dólares medio"),
        // A Dutch hundred or thousand written as one word with its count.
        ("nl", "tweehonderd en een half euro", "tweehonderd half euro"),
        ("nl", "tweehonderd en een half euro per uur", "tweehonderd half euro per uur"),
        ("nl", "tweeduizend en een half euro", "tweeduizend half euro"),
        ("nl", "honderdduizend en een half euro", "honderdduizend half euro"),
        ("nl", "tweehonderd euro en een half", "tweehonderd euro half"),
        // The end of a longer count is no count of its own.
        ("en", "three hundred and 5 dollars and a half", "three hundred 5 dollars half"),
        ("en", "1 2000 dollars and a half", "1 2000 dollars half"),
        // A hyphen gap after a hundred refuses like a link word.
        ("en", "three hundred - 5 dollars and a half", "three hundred 5 dollars half"),
        ("en", "hundred-5 dollars and a half", "hundred 5 dollars half"),
        // So does a gap of any other dash, or a run of them.
        ("en", "three hundred \u{2013} 5 dollars and a half", "three hundred 5 dollars half"),
        ("en", "three hundred \u{2014} 5 dollars and a half", "three hundred 5 dollars half"),
        ("en", "hundred\u{2013}5 dollars and a half", "hundred 5 dollars half"),
        ("en", "three hundred -- 5 dollars and a half", "three hundred 5 dollars half"),
        ("en", "hundred--5 dollars and a half", "hundred 5 dollars half"),
        ("es", "cien \u{2013} 5 euros y medio", "cien 5 euros medio"),
        ("es", "cien--5 euros y medio", "cien 5 euros medio"),
        ("nl", "honderd \u{2013} 5 euro en een half", "honderd 5 euro half"),
        ("nl", "honderd--5 euro en een half", "honderd 5 euro half"),
        // A minus sign in the gap is such a dash too.
        ("en", "hundred \u{2212} 5 dollars and a half", "hundred 5 dollars half"),
        ("en", "hundred \u{2212}5 dollars and a half", "hundred 5 dollars half"),
        ("es", "cien \u{2212} 5 euros y medio", "cien 5 euros medio"),
        ("nl", "honderd \u{2212} 5 euro en een half", "honderd 5 euro half"),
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
        ("nl", "tweehonderdvijftig en een half euro", "250.5", "EUR", None),
        ("en", "-5 dollars and a half per hour", "-5.5", "USD", Some("h")),
        ("en", "- 5 dollars and a half per hour", "5.5", "USD", Some("h")),
    ] {
        // A dash set off by a space is no sign and no part of the amount.
        let want = whole(query.trim_start_matches("- "), amount, code, per);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    for (language, query, free) in [
        ("en", "1.000 dollars and a half", "1.000 dollars half"),
        ("en", "1,200.5 dollars and a half", "1,200.5 dollars half"),
        ("en", "1,20 dollars and a half per hour", "1,20 dollars half per hour"),
        ("en", "123,45,678 dollars and a half", "123,45,678 dollars half"),
        ("en", "12.34.567 dollars and a half", "12.34.567 dollars half"),
    ] {
        let got = rows(language, query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want free {free:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

/// A zero keeps no decimals in its value, so where the profile reads its
/// mark as a decimal mark the money has no half and the phrase is free
/// text, as `1.000 dollars and a half` is; a mark that groups keeps it.
#[test]
fn a_half_after_a_decimal_zero_has_no_reading() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("en", "0.000 dollars and a half", "0.000 dollars half"),
        ("en", "0.000 dollars and a half per hour", "0.000 dollars half per hour"),
        ("en", "-0.000 dollars and a half", "0.000 dollars half"),
        ("en", "minus 0.000 dollars and a half", "minus 0.000 dollars half"),
        ("en", "00.000 dollars and a half", "00.000 dollars half"),
        ("es", "0.000 euros y medio", "0.000 euros medio"),
        ("nl", "0.000 euro en een half", "0.000 euro half"),
    ] {
        let got = rows(language, query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want free {free:?}"));
        }
    }
    for (language, query, amount) in [
        ("en", "0,000 dollars and a half", "0.5"),
        ("en", "0 dollars and a half", "0.5"),
        ("en", "-0,000 dollars and a half", "-0.5"),
    ] {
        let want = whole(query, amount, "USD", None);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

/// An amount of its own before a joining word or a hyphen is no longer
/// count: the money after it keeps its half and its rate, as its decimal
/// twin does, and the first amount stays free text.
#[test]
fn a_count_of_its_own_before_the_money_keeps_the_rate() {
    let mut failures = Vec::new();
    for (language, query, surface, amount, code, free) in [
        ("en", "5 and 3 dollars and a half per hour", "3 dollars and a half per hour", "3.5", "USD", "5"),
        ("en", "between 5 and 10 dollars and a half per hour", "10 dollars and a half per hour", "10.5", "USD", "5"),
        ("en", "2 - 3 dollars and a half per hour", "3 dollars and a half per hour", "3.5", "USD", "2"),
        ("en", "5-3 dollars and a half per hour", "3 dollars and a half per hour", "3.5", "USD", "5"),
        ("es", "5 y 3 euros y medio por hora", "3 euros y medio por hora", "3.5", "EUR", "5"),
        ("nl", "5 en 3 euro en een half per uur", "3 euro en een half per uur", "3.5", "EUR", "5"),
        // The decimal twins.
        ("en", "5 and 3.5 dollars per hour", "3.5 dollars per hour", "3.5", "USD", "5"),
        ("es", "5 y 3,5 euros por hora", "3,5 euros por hora", "3.5", "EUR", "5"),
    ] {
        let money = Some((amount.to_owned(), Currency::parse(code).unwrap(), Some("h".to_owned())));
        let want = (vec![(surface.to_owned(), QueryComparisonOp::Eq, money)], free.to_owned());
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    // With no rate, and where no grammar of the profile reads the phrase.
    for (language, query, surface, free) in [
        ("en", "5 and 3 dollars and a half", "3 dollars and a half", "5"),
        ("es", "5 and 3 dollars and a half", "3 dollars and a half", "5 and"),
    ] {
        let money = Some(("3.5".to_owned(), Currency::parse("USD").unwrap(), None));
        let want = (vec![(surface.to_owned(), QueryComparisonOp::Eq, money)], free.to_owned());
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

/// A currency sign before a numeral with a fraction does not make it a
/// count: `$1.000 and a half` is free text in `en`, as `1.000 dollars and
/// a half` is, though a rule reads the numeral and the half as 1.5. Where
/// the profile groups by the mark, the half stays: `€1.000 en een half`.
#[test]
fn a_sign_before_a_decimal_gives_it_no_half() {
    let mut failures = Vec::new();
    for (language, query, free) in [
        ("en", "$1.000 and a half", "1.000 half"),
        ("en", "$1.000 and a half per hour", "1.000 half per hour"),
        ("en", "$10.000 and a half", "10.000 half"),
        ("en", "\u{20ac}1.000 and a half", "1.000 half"),
        ("en", "-$1.000 and a half", "1.000 half"),
        ("en", "$0.000 and a half", "0.000 half"),
        ("en", "$0.000 and a half per hour", "0.000 half per hour"),
        ("en", "\u{20ac}0.000 and a half", "0.000 half"),
    ] {
        let got = rows(language, query);
        if got != (Vec::new(), free.to_owned()) {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want free {free:?}"));
        }
    }
    for (language, query, amount, code, per) in [
        ("en", "$1,200 and a half", "1200.5", "USD", None),
        ("en", "$1,200 and a half per hour", "1200.5", "USD", Some("h")),
        ("en", "$1 and a half", "1.5", "USD", None),
        ("nl", "\u{20ac}1.000 en een half", "1000.5", "EUR", None),
        ("es", "1.200 euros y medio por hora", "1200.5", "EUR", Some("h")),
    ] {
        let want = whole(query, amount, code, per);
        let got = rows(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}
