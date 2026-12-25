//! Where the count before money with a half goes on and where it stops.
//! A dash after a hundred or a scale continues the count, also as a run
//! of dashes with spaces between them (`hundred - - 5 dollars and a
//! half`), so that money has no reading. A paragraph break ends the
//! count: the half and a rate after it are the money's. A sign or a
//! negation word after a number word that is no hundred or scale signs
//! the money (`twenty -5 dollars and a half`), while a negation word
//! after a hundred, or a dash after a joining word after one, goes on
//! into the count (`hundred minus 5 dollars and a half`, `hundred and -
//! 5 dollars and a half`) and no money takes the half. A zero written
//! with a decimal comma (`0,000` in `es` and `nl`) takes no half.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each money filter of `query` as its surface, decimal and rate.
fn money(language: &str, query: &str) -> Vec<(String, String, Option<String>)> {
    let plan = analyzer(language).analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|filter| match &filter.payload {
            StructuredFilterPayload::Money { raw, .. } => {
                Some((filter.surface.clone(), raw.decimal_text.clone(), raw.per.clone()))
            }
            _ => None,
        })
        .collect()
}

type Want<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str, Option<&'a str>)]);

/// Each query gives the money wanted in its profile; all failures are
/// listed together.
fn check(rows: &[Want<'_>]) {
    let mut failures = Vec::new();
    for &(language, query, want) in rows {
        let want: Vec<_> =
            want.iter().map(|&(s, v, per)| (s.to_owned(), v.to_owned(), per.map(str::to_owned))).collect();
        let got = money(language, query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_spaced_run_of_dashes_after_a_hundred_goes_on_into_the_count() {
    let mut rows = Vec::new();
    for run in ["- -", "-  -", "- \u{2013}", "\u{2013} -", "\u{2212} \u{2212}", "- - -", "-\n-"] {
        for (language, head, tail) in [
            ("en", "hundred", "5 dollars and a half"),
            ("en", "hundred", "5 dollars and a half per hour"),
            ("en", "three hundred", "-5 dollars and a half per hour"),
            ("es", "cien", "5 euros y medio"),
            ("es", "cien", "5 euros y medio por hora"),
            ("nl", "honderd", "5 euro en een half"),
            ("nl", "honderd", "-5 euro en een half per uur"),
        ] {
            rows.push((language, format!("{head} {run} {tail}")));
        }
    }
    let rows: Vec<Want<'_>> = rows.iter().map(|(language, query)| (*language, query.as_str(), &[][..])).collect();
    check(&rows);
}

#[test]
fn a_paragraph_break_ends_the_count_before_the_money() {
    check(&[
        ("en", "hundred and\n\n5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5", Some("h"))]),
        ("en", "hundred\n\nand 5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5", Some("h"))]),
        ("en", "one hundred and\n\n5 dollars and a half", &[("5 dollars and a half", "5.5", None)]),
        ("en", "hundred -\n\n5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5", Some("h"))]),
        ("en", "twenty\n\n5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5", Some("h"))]),
        ("en", "1\n\n200 dollars and a half per hour", &[("200 dollars and a half per hour", "200.5", Some("h"))]),
        ("es", "cien\n\ny 5 euros y medio por hora", &[("5 euros y medio por hora", "5.5", Some("h"))]),
        ("es", "ciento\n\n5 euros y medio", &[("5 euros y medio", "5.5", None)]),
        ("es", "veinte\n\n5 euros y medio por hora", &[("5 euros y medio por hora", "5.5", Some("h"))]),
        ("nl", "honderd\n\nen 5 euro en een half per uur", &[("5 euro en een half per uur", "5.5", Some("h"))]),
        ("nl", "honderd en\n\n5 euro en een half", &[("5 euro en een half", "5.5", None)]),
        ("nl", "twintig\n\n5 euro en een half per uur", &[("5 euro en een half per uur", "5.5", Some("h"))]),
        // One line break does not end the count.
        ("en", "hundred and\n5 dollars and a half per hour", &[]),
        ("es", "cien\ny 5 euros y medio", &[]),
        ("nl", "honderd\nen 5 euro en een half", &[]),
    ]);
}

#[test]
fn a_sign_after_a_number_word_signs_the_money() {
    check(&[
        ("en", "twenty -5 dollars and a half per hour", &[("-5 dollars and a half per hour", "-5.5", Some("h"))]),
        // Only a glued dash signs; a spaced one separates the two.
        ("en", "twenty - 5 dollars and a half", &[("5 dollars and a half", "5.5", None)]),
        ("en", "twenty \u{2212}5 dollars and a half", &[("\u{2212}5 dollars and a half", "-5.5", None)]),
        ("en", "twenty minus 5 dollars and a half", &[("minus 5 dollars and a half", "-5.5", None)]),
        ("en", "five -5 dollars and a half per hour", &[("-5 dollars and a half per hour", "-5.5", Some("h"))]),
        ("es", "veinte -5 euros y medio por hora", &[("-5 euros y medio por hora", "-5.5", Some("h"))]),
        ("nl", "twintig -5 euro en een half per uur", &[("-5 euro en een half per uur", "-5.5", Some("h"))]),
        // After a hundred the sign goes on into the count.
        ("en", "hundred -5 dollars and a half", &[]),
        ("es", "cien -5 euros y medio", &[]),
    ]);
}

#[test]
fn a_sign_that_a_hundred_continues_leaves_no_unsigned_tail() {
    // A negation word right after a hundred or a scale, or a dash after
    // a joining word after one, goes on into the count: no money takes the
    // half, signed or not, glued or spaced, with a rate or without.
    let mut rows = Vec::new();
    for (language, text) in [
        ("en", "hundred minus 5 dollars and a half"),
        ("en", "a hundred minus 5 dollars and a half"),
        ("en", "three hundred minus 5 dollars and a half"),
        ("en", "thousand minus 5 dollars and a half"),
        ("en", "hundred negative 5 dollars and a half"),
        ("en", "hundred and minus 5 dollars and a half"),
        ("en", "hundred - minus 5 dollars and a half"),
        ("en", "hundred\nminus 5 dollars and a half"),
        ("en", "hundred minus five dollars and a half"),
        ("en", "twenty minus five dollars and a half"),
        ("en", "hundred and - 5 dollars and a half"),
        ("en", "hundred and -5 dollars and a half"),
        ("en", "hundred and \u{2212} 5 dollars and a half"),
        ("en", "hundred and - - 5 dollars and a half"),
        ("es", "cien y menos 5 euros y medio"),
        ("es", "mil menos 5 euros y medio"),
        ("es", "cien menos 5 euros y medio"),
        ("es", "cien y - 5 euros y medio"),
        ("es", "cien y -5 euros y medio"),
        ("nl", "honderd min 5 euro en een half"),
        ("nl", "honderd en min 5 euro en een half"),
        ("nl", "honderd en - 5 euro en een half"),
        ("nl", "honderd en -5 euro en een half"),
        ("nl", "duizend min vijf euro en een half"),
        ("nl", "duizend negatief 5 euro en een half"),
    ] {
        rows.push((language, text.to_owned()));
        let rate = match language {
            "en" => " per hour",
            "es" => " por hora",
            _ => " per uur",
        };
        rows.push((language, format!("{text}{rate}")));
    }
    let mut want: Vec<Want<'_>> = rows.iter().map(|(language, query)| (*language, query.as_str(), &[][..])).collect();
    // The sign still signs the money after a number word below a hundred,
    // after a numeral before a joining word, and past a comma or a
    // paragraph break.
    want.extend_from_slice(&[
        ("en", "twenty and -5 dollars and a half", &[("-5 dollars and a half", "-5.5", None)][..]),
        ("en", "twenty and -5 dollars and a half per hour", &[("-5 dollars and a half per hour", "-5.5", Some("h"))]),
        ("en", "twenty and - 5 dollars and a half per hour", &[("5 dollars and a half per hour", "5.5", Some("h"))]),
        ("en", "hundred, minus 5 dollars and a half", &[("minus 5 dollars and a half", "-5.5", None)]),
        ("en", "hundred\n\nminus 5 dollars and a half", &[("minus 5 dollars and a half", "-5.5", None)]),
        ("en", "minus 5 dollars and a half per hour", &[("minus 5 dollars and a half per hour", "-5.5", Some("h"))]),
        ("es", "veinte y menos 5 euros y medio", &[("menos 5 euros y medio", "-5.5", None)]),
        ("es", "menos 5 euros y medio por hora", &[("menos 5 euros y medio por hora", "-5.5", Some("h"))]),
        ("nl", "twintig min 5 euro en een half", &[("min 5 euro en een half", "-5.5", None)]),
        ("nl", "min 5 euro en een half per uur", &[("min 5 euro en een half per uur", "-5.5", Some("h"))]),
    ]);
    check(&want);
}

#[test]
fn a_zero_with_a_decimal_comma_takes_no_half() {
    check(&[
        ("es", "0,000 euros y medio", &[]),
        ("es", "0,000 euros y medio por hora", &[]),
        ("es", "-0,000 euros y medio por hora", &[]),
        ("es", "0,000\u{20ac} y medio por hora", &[]),
        ("nl", "0,000 euro en een half", &[]),
        ("nl", "0,000 euro en een half per uur", &[]),
        ("nl", "0,000 \u{20ac} en een half", &[]),
        ("en", "0.000 $ and a half", &[]),
        ("en", "$0.000 and a half", &[]),
        // A zero with no mark takes it, and so does `0,000` grouped in `en`.
        ("es", "0 euros y medio por hora", &[("0 euros y medio por hora", "0.5", Some("h"))]),
        ("nl", "0 euro en een half", &[("0 euro en een half", "0.5", None)]),
        ("en", "0,000 dollars and a half per hour", &[("0,000 dollars and a half per hour", "0.5", Some("h"))]),
        ("en", "$0,000 and a half", &[("$0,000 and a half", "0.5", None)]),
    ]);
}
