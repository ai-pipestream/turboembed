//! A leading dash before money is a negative amount, not a dropped mark.
//! `-1,200 dollars` and `-5 euros` read -1200 and -5 with the sign in the
//! filter's span, as the rate path already read `-1,200 dollars and a
//! half per hour`; amounts in words read the dash the same way
//! (`- five dollars`, `- cinco euros y medio`, `- vijf euro en een
//! half`). The sign opens the amount only where the numeric scanner
//! opens it (`10 - 5 dollars` stays positive), and after the link word
//! `and` a dash before words lists instead of signing (`twenty and -
//! five dollars and a half` is 5.5, while `twenty and - 5 dollars and a
//! half` is -5.5, as pinned before this change).

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// One money row: the surface, the comparison, the sign, the decimal
/// text, the currency and the rate.
type Row = (String, QueryComparisonOp, bool, String, Currency, Option<String>);

/// Each filter of `query` with the free text left over.
fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer(language).analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    (raw.negative, raw.decimal_text.clone(), raw.currency, raw.per.clone())
                }
                _ => panic!("{query}: {:?}", filter.payload),
            };
            (filter.surface.clone(), filter.comparison, money.0, money.1, money.2, money.3)
        })
        .collect();
    (rows, plan.free_text)
}

/// One money filter over the whole query: the surface, the sign, the
/// decimal text, the currency and the rate.
fn one(surface: &str, negative: bool, amount: &str, code: &str, per: Option<&str>, free: &str) -> (Vec<Row>, String) {
    let money = (negative, amount.to_owned(), Currency::parse(code).unwrap(), per.map(str::to_owned));
    (vec![(surface.to_owned(), QueryComparisonOp::Eq, money.0, money.1, money.2, money.3)], free.to_owned())
}

#[test]
fn a_dash_before_a_plain_amount_negates_it() {
    // The learned scan reads a sign glued to the numeral, as it does for
    // a document: `-5 euros` is -5 there (`-20 dollars` is -20,
    // money_extract). A spaced sign stays unsigned at this layer, as it
    // does in the scan; where the grammar runs it reads the spaced sign
    // itself (see a_dash_before_an_amount_in_words).
    for (language, query, surface) in [
        ("en", "-1,200 dollars", "-1,200 dollars"),
        ("es", "-5 euros", "-5 euros"),
        ("es", "-1.200 euros", "-1.200 euros"),
        ("nl", "-5 euro", "-5 euro"),
    ] {
        let amount = if query.contains("1.200") || query.contains("1,200") { "-1200" } else { "-5" };
        assert_eq!(
            rows(language, query),
            one(surface, true, amount, if language == "en" { "USD" } else { "EUR" }, None, ""),
            "{query}"
        );
    }
    for (language, query, surface, amount) in [
        ("en", "- 1,200 dollars", "1,200 dollars", "1200"),
        ("en", "\u{2212}1,200 dollars", "1,200 dollars", "1200"),
        ("es", "- 5 euros", "5 euros", "5"),
        ("es", "\u{2212} 5 euros", "5 euros", "5"),
        ("nl", "- 5 euro", "5 euro", "5"),
    ] {
        assert_eq!(
            rows(language, query),
            one(surface, false, amount, if language == "en" { "USD" } else { "EUR" }, None, ""),
            "{query}"
        );
    }
}

#[test]
fn a_dash_before_an_amount_in_words_negates_it() {
    for (language, query, surface, amount, per) in [
        ("en", "- five dollars", "- five dollars", "-5", None),
        ("en", "-five dollars", "-five dollars", "-5", None),
        ("en", "\u{2212} five dollars", "\u{2212} five dollars", "-5", None),
        ("en", "- five dollars and a half", "- five dollars and a half", "-5.5", None),
        ("en", "- five dollars per hour", "- five dollars per hour", "-5", Some("h")),
        ("es", "- cinco euros y medio", "- cinco euros y medio", "-5.5", None),
        ("nl", "- vijf euro en een half", "- vijf euro en een half", "-5.5", None),
        ("nl", "\u{2212} vijf euro en een half", "\u{2212} vijf euro en een half", "-5.5", None),
        ("nl", "- vijf euro en een half per uur", "- vijf euro en een half per uur", "-5.5", Some("h")),
    ] {
        assert_eq!(
            rows(language, query),
            one(surface, true, amount, if language == "en" { "USD" } else { "EUR" }, per, ""),
            "{query}"
        );
    }
}

#[test]
fn the_rate_and_minus_readings_stay_as_they_were() {
    // The issue's rate row, pinned in halved_money_hundreds, and the
    // negation-word reading this change keeps.
    assert_eq!(
        rows("en", "-1,200 dollars and a half per hour"),
        one("-1,200 dollars and a half per hour", true, "-1200.5", "USD", Some("h"), "")
    );
    assert_eq!(
        rows("en", "minus five dollars and a half"),
        one("minus five dollars and a half", true, "-5.5", "USD", None, "")
    );
    assert_eq!(rows("en", "- 5 dollars per hour"), one("- 5 dollars per hour", true, "-5", "USD", Some("h"), ""));
}

#[test]
fn the_conjunction_controls_stay_as_they_were() {
    // After the link word `and`, a dash before words lists: the amount
    // stays unsigned and `twenty` stays free. Before digits the dash
    // signs, as it did when these rows were pinned.
    assert_eq!(
        rows("en", "twenty and - five dollars and a half"),
        one("five dollars and a half", false, "5.5", "USD", None, "twenty")
    );
    assert_eq!(
        rows("en", "twenty and - 5 dollars and a half"),
        one("- 5 dollars and a half", true, "-5.5", "USD", None, "twenty")
    );
    // A range digit before the dash keeps both amounts unsigned.
    assert_eq!(rows("en", "10 - 5 dollars"), one("5 dollars", false, "5", "USD", None, "10"));
    // A zero keeps no sign, as the scan says.
    assert_eq!(rows("en", "- 0 dollars"), one("0 dollars", false, "0", "USD", None, ""));
}

#[test]
fn what_this_change_does_not_touch() {
    // A dash before symbol money is the open negation-word work, not this
    // change: it stays as it was.
    assert_eq!(rows("en", "- $5"), one("$5", false, "5", "USD", None, ""));
    // A bare spelled amount in es and nl stays free text: the query
    // grammars do not run for it and the learned scan reads no words.
    assert_eq!(rows("es", "- cinco euros"), (vec![], "cinco euros".to_owned()));
    assert_eq!(rows("nl", "- vijf euro"), (vec![], "vijf euro".to_owned()));
}
