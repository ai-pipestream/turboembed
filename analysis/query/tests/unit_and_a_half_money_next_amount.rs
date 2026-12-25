//! A half after money is the money's half only when nothing after it
//! takes it. A half that starts a count of its own (`half a dozen`,
//! `half a million`, `half a liter`) leaves the money whole, also when
//! the amount took the half in (`$5 and a half`); so does a percent of
//! two words after it (`per cent`, `por ciento`, `por cien` at the end),
//! and a sign after it that opens no amount (`and a half %50`). A sign or
//! a code that opens the next amount (`and a half $ 3`, `en een half EUR
//! 3`) is that amount's, and the half stays the money's.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter of `query` as its surface and value: money as its decimal
/// and currency, a percent as its decimal and `%`.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, String)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|filter| {
            let value = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => format!("{} {:?}", raw.decimal_text, raw.currency),
                StructuredFilterPayload::Quantity { raw, .. } if raw.is_percent => format!("{}%", raw.decimal_text),
                _ => "other".to_owned(),
            };
            (filter.surface.clone(), value)
        })
        .collect()
}

type Want<'a> = (&'a str, &'a [(&'a str, &'a str)]);

/// Each query gives the filters wanted in each profile.
fn check(languages: &[&str], want: &[Want<'_>]) {
    let mut failures = Vec::new();
    for &language in languages {
        let analyzer = analyzer(language);
        for &(query, rows) in want {
            let want: Vec<(String, String)> = rows.iter().map(|&(s, v)| (s.to_owned(), v.to_owned())).collect();
            let got = filters(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const ALL: [&str; 3] = ["en", "es", "nl"];

/// A half before a dozen, a scale, `a` or `an` starts a count, so the
/// money before it keeps its whole amount, as `5 dollars` keeps it
/// before `and a half dozen`. A paragraph break ends the count.
#[test]
fn a_half_that_starts_a_count_leaves_the_amount_whole() {
    let five: &[(&str, &str)] = &[("$5", "5 USD")];
    check(
        &ALL,
        &[
            ("$5 and a half dozen eggs", five),
            ("5 dollars and a half dozen eggs", &[("5 dollars", "5 USD")]),
            ("$5 and a half thousand", five),
            ("$5 and a half a liter", five),
            ("$5 and half a dozen eggs", five),
            ("$5 and a half an apple", five),
            ("$5 and a half million", five),
            ("$5 and a half\na liter", five),
            ("$5 and a half\n\na liter", &[("$5 and a half", "5.5 USD")]),
            ("$5 and a half in fees", &[("$5 and a half", "5.5 USD")]),
            ("5 dollars and a half in fees", &[("5 dollars and a half", "5.5 USD")]),
        ],
    );
    check(&["en"], &[("$5 and a half million dollars", &[("$5", "5 USD"), ("a half million dollars", "500000 USD")])]);
}

/// A percent written in two words after the half is the half's unit.
/// `por cien` before more words, or a sign in its paragraph, is for a
/// hundred of them, and a rate word is no percent: the English grammar
/// reads the rate with the money.
#[test]
fn a_percent_of_two_words_takes_the_half() {
    check(&["es", "nl"], &[("$5 and a half per cent", &[("$5", "5 USD")])]);
    // In English the symbol form splits as its word twin below does.
    check(&["en"], &[("$5 and a half per cent", &[("$5", "5 USD"), ("a half per cent", "0.5%")])]);
    check(&["es", "nl"], &[("5 dollars and a half per hour", &[("5 dollars and a half", "5.5 USD")])]);
    check(&["en"], &[("5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5 USD")])]);
    check(
        &["en"],
        &[
            ("5 dollars and a half per cent", &[("5 dollars", "5 USD"), ("a half per cent", "0.5%")]),
            ("5 dollars and a half per cents", &[("5 dollars", "5 USD"), ("a half per cents", "0.5%")]),
        ],
    );
    check(
        &["es"],
        &[
            ("5 dollars and a half per cent", &[("5 dollars", "5 USD")]),
            ("5 euros y medio por ciento", &[("5 euros", "5 EUR")]),
            ("5 euros y medio por cien", &[("5 euros", "5 EUR")]),
            ("5 euros y medio por cien euros", &[("5 euros y medio", "5.5 EUR"), ("cien euros", "100 EUR")]),
            ("5 euros y medio por cien.", &[("5 euros", "5 EUR")]),
            ("5 euros y medio por cien \u{20ac}", &[("5 euros y medio", "5.5 EUR"), ("cien \u{20ac}", "100 EUR")]),
            ("5 euros y medio por cien\u{20ac}", &[("5 euros y medio", "5.5 EUR"), ("cien\u{20ac}", "100 EUR")]),
            ("5 euros y medio por cien $", &[("5 euros y medio", "5.5 EUR"), ("cien $", "100 USD")]),
            ("5 euros y medio por cien %", &[("5 euros y medio", "5.5 EUR"), ("cien %", "100%")]),
        ],
    );
    check(&["nl"], &[("3 euro en een half per cent", &[("3 euro", "3 EUR")])]);
    // A quantity's half before `por cien €` is no percent's either, so the
    // whole `3 km` would be a wrong value and is refused.
    check(&["es"], &[("3 km y medio por cien \u{20ac}", &[("cien \u{20ac}", "100 EUR")])]);
    // Past a paragraph break the sign is not `cien`'s, and `por cien` ends
    // its paragraph as a percent.
    let got = filters(&analyzer("es"), "5 euros y medio por cien\n\n\u{20ac}");
    assert_eq!(got.first(), Some(&("5 euros".to_owned(), "5 EUR".to_owned())), "{got:?}");
}

/// A sign or a code after the half that opens the next amount, spaced or
/// glued, is that amount's. A sign that opens none is the half's.
#[test]
fn a_sign_that_opens_the_next_amount_leaves_the_half_to_the_money() {
    check(
        &ALL,
        &[
            ("$5 and a half $ 3", &[("$5 and a half", "5.5 USD"), ("$ 3", "3 USD")]),
            ("$5 and a half $3", &[("$5 and a half", "5.5 USD"), ("$3", "3 USD")]),
            ("5 dollars and a half $3", &[("5 dollars and a half", "5.5 USD"), ("$3", "3 USD")]),
            ("5 dollars and a half EUR 3", &[("5 dollars and a half", "5.5 USD"), ("EUR 3", "3 EUR")]),
            ("5 dollars and a half EUR3", &[("5 dollars and a half", "5.5 USD"), ("EUR3", "3 EUR")]),
            ("5 dollars and a half \u{2030}3", &[("5 dollars", "5 USD")]),
        ],
    );
    check(
        &["es", "nl"],
        &[
            ("5 dollars and a half $ 3", &[("5 dollars and a half", "5.5 USD"), ("$ 3", "3 USD")]),
            ("5 dollars and a half \u{20ac} 3", &[("5 dollars and a half", "5.5 USD"), ("\u{20ac} 3", "3 EUR")]),
            ("5 dollars and a half %50", &[("5 dollars", "5 USD")]),
        ],
    );
    check(&["es", "nl"], &[("$5 and a half %50", &[("$5", "5 USD")])]);
    check(
        &["en"],
        &[
            // The symbol form splits as its word twin does.
            ("$5 and a half %50", &[("$5", "5 USD"), ("a half %", "0.5%")]),
            ("5 dollars and a half %50", &[("5 dollars", "5 USD"), ("a half %", "0.5%")]),
            ("5 dollars and a half % 50", &[("5 dollars", "5 USD"), ("a half %", "0.5%")]),
        ],
    );
    check(&["es"], &[("5 euros y medio \u{20ac} 3", &[("5 euros y medio", "5.5 EUR"), ("\u{20ac} 3", "3 EUR")])]);
    check(
        &["nl"],
        &[
            ("3 euro en een half EUR 3", &[("3 euro en een half", "3.5 EUR"), ("EUR 3", "3 EUR")]),
            ("3 euro en een half EUR3", &[("3 euro en een half", "3.5 EUR"), ("EUR3", "3 EUR")]),
        ],
    );
}
