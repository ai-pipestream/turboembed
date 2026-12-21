//! A negation word before prefix money (`minus $5`, `menos €5`,
//! `min € 5`) negates the amount in the unit grammars themselves, as
//! it does before a number (`minus 5 dollars`).

use turbo_grammar::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, Output, Parser, SPANISH_UNITS, Value};

fn quantities(grammar: &'static dyn Grammar, text: &str) -> Vec<(String, f64)> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut matches = Vec::new();
    parser.select(text, Output::Quantity, &mut matches);
    matches
        .iter()
        .map(|m| {
            let Value::Quantity(q) = m.value else { panic!("{text}: {:?}", m.value) };
            (text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())
        })
        .collect()
}

fn whole(grammar: &'static dyn Grammar, cases: &[(&str, f64)]) {
    for &(text, amount) in cases {
        assert_eq!(quantities(grammar, text), [(text.to_owned(), amount)], "{text}");
    }
}

#[test]
fn english_prefix_money_takes_a_negation_word() {
    whole(
        &ENGLISH_UNITS,
        &[
            ("minus $5", -5.0),
            ("minus $5 and a half", -5.5),
            ("negative $5", -5.0),
            ("minus USD 5", -5.0),
            ("minus $3.5m", -3_500_000.0),
            ("minus 5 dollars", -5.0),
            ("minus 5 dollars and a half", -5.5),
            ("$5", 5.0),
            ("5 dollars", 5.0),
        ],
    );
}

#[test]
fn spanish_prefix_money_takes_menos() {
    whole(
        &SPANISH_UNITS,
        &[
            ("menos €5", -5.0),
            ("menos €5 y medio", -5.5),
            ("menos 5 euros", -5.0),
            ("menos 5 euros y medio", -5.5),
            ("€5", 5.0),
            ("5 euros", 5.0),
        ],
    );
    // `al menos` opens no negation, as `b_neg_word` already refuses it.
    assert_eq!(quantities(&SPANISH_UNITS, "al menos €5"), [("€5".to_owned(), 5.0)], "al menos");
}

#[test]
fn dutch_prefix_money_takes_min() {
    whole(
        &DUTCH_UNITS,
        &[
            ("min € 5", -5.0),
            ("min € 5 en een half", -5.5),
            ("negatief €5", -5.0),
            ("min 5 euro", -5.0),
            ("min 5 euro en een half", -5.5),
            ("€ 5", 5.0),
            ("5 euro", 5.0),
        ],
    );
}
