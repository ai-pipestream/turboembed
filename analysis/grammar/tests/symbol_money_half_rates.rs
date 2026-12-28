//! Prefix money with a half before an article and a time word is
//! one rate quantity in the English unit grammar, as its word twin
//! is: `$5 and a half an hour` is 5.5 dollars per hour over the
//! whole text. A half before a reference word (`an hour ago`) or a
//! word that is no time word (`a liter`, `a dozen`) leaves the
//! money quantity whole at its own surface.

use turbo_grammar::{ENGLISH_UNITS, Grammar, Output, Parser, Value};

fn quantities(text: &str) -> Vec<(String, f64)> {
    let grammar: &'static dyn Grammar = &ENGLISH_UNITS;
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut matches = Vec::new();
    parser.select(text, Output::Quantity, &mut matches);
    matches
        .iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())),
            _ => None,
        })
        .collect()
}

#[test]
fn symbol_money_with_a_half_before_a_time_word_is_one_rate_quantity() {
    let cases: &[(&str, &str, f64)] = &[
        ("$5 and a half an hour", "$5 and a half an hour", 5.5),
        ("$7 and a half an hour", "$7 and a half an hour", 7.5),
        ("jobs paying $15 and a half an hour", "$15 and a half an hour", 15.5),
        ("$5 and a half a day", "$5 and a half a day", 5.5),
        ("$5 and a half a month", "$5 and a half a month", 5.5),
        ("$5 and a half a week", "$5 and a half a week", 5.5),
        ("$5 and a half a year", "$5 and a half a year", 5.5),
        ("$5 and a half a minute", "$5 and a half a minute", 5.5),
        ("€5 and a half an hour", "€5 and a half an hour", 5.5),
        ("USD 5 and a half an hour", "USD 5 and a half an hour", 5.5),
        ("US$5 and a half an hour", "US$5 and a half an hour", 5.5),
        ("under $12 and a half an hour", "$12 and a half an hour", 12.5),
        ("$5 and half an hour", "$5 and half an hour", 5.5),
        ("minus $5 and a half an hour", "minus $5 and a half an hour", -5.5),
        // The word twins and the `per` spelling, unchanged.
        ("5 dollars and a half an hour", "5 dollars and a half an hour", 5.5),
        ("minus 5 dollars and a half an hour", "minus 5 dollars and a half an hour", -5.5),
        ("$5 and a half per hour", "$5 and a half per hour", 5.5),
    ];
    let mut failures = Vec::new();
    for &(text, surface, amount) in cases {
        let want = vec![(surface.to_owned(), amount)];
        let got = quantities(text);
        if got != want {
            failures.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_half_before_a_reference_or_no_time_word_leaves_the_money_whole() {
    let texts = [
        "$5 and a half an hour ago",
        "$5 and a half an hour later",
        "$5 and a half a liter",
        "$5 and a half a dozen",
        "$5 and a half a million",
        "$5 and a half an apple",
        "$5 and a half an ounce",
    ];
    let mut failures = Vec::new();
    for text in texts {
        let want = vec![("$5".to_owned(), 5.0)];
        let got = quantities(text);
        if got != want {
            failures.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `past` and an hour after the half make it the clock's, as after
/// word money; `past due` leaves it to the money.
#[test]
fn a_half_before_a_clock_leaves_the_money_whole() {
    let mut failures = Vec::new();
    for (text, surface, amount) in [
        ("$5 and a half past six", "$5", 5.0),
        ("$5 and half past noon", "$5", 5.0),
        ("minus $5 and a half past six", "minus $5", -5.0),
        ("negative $5 and a half past 6", "negative $5", -5.0),
        ("minus USD 5 and a half past noon", "minus USD 5", -5.0),
        ("minus 5 dollars and a half past six", "minus 5 dollars", -5.0),
        ("$5 and a half past due", "$5 and a half", 5.5),
        ("minus $5 and a half past due", "minus $5 and a half", -5.5),
        ("minus $5 and a half", "minus $5 and a half", -5.5),
    ] {
        let want = vec![(surface.to_owned(), amount)];
        let got = quantities(text);
        if got != want {
            failures.push(format!("{text:?}: got {got:?}, want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
