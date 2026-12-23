//! The unit grammars read a leading dash before an amount in words as a
//! negative amount, as `num_neg_sign` already read it before digits:
//! `- five dollars` is -5, `- cinco euros y medio` is -5.5 and `- vijf
//! euro en een half` is -5.5, with the rate after the half kept. After
//! the link word (`and`, `y`, `en`) the dash lists and the amount stays
//! unsigned; a digit before the dash keeps a range unsigned.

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

fn rows(grammar: &'static dyn Grammar, cases: &[(&str, &str, f64)]) {
    for &(text, surface, amount) in cases {
        assert_eq!(quantities(grammar, text), [(surface.to_owned(), amount)], "{text}");
    }
}

#[test]
fn a_dash_before_words_negates_the_amount() {
    rows(
        &ENGLISH_UNITS,
        &[
            ("- five dollars", "- five dollars", -5.0),
            ("-five dollars", "-five dollars", -5.0),
            ("- 5 dollars", "- 5 dollars", -5.0),
            ("- five dollars and a half", "- five dollars and a half", -5.5),
            ("- five dollars and a half per hour", "- five dollars and a half per hour", -5.5),
            ("- five dollars per hour", "- five dollars per hour", -5.0),
            ("- five kilos", "- five kilos", -5.0),
            ("\u{2212} five dollars", "\u{2212} five dollars", -5.0),
        ],
    );
    rows(
        &SPANISH_UNITS,
        &[
            ("- cinco euros", "- cinco euros", -5.0),
            ("- cinco euros y medio", "- cinco euros y medio", -5.5),
            ("- cinco euros y medio por hora", "- cinco euros y medio por hora", -5.5),
            ("- cinco kilos", "- cinco kilos", -5.0),
            ("\u{2212} cinco euros", "\u{2212} cinco euros", -5.0),
        ],
    );
    rows(
        &DUTCH_UNITS,
        &[
            ("- vijf euro", "- vijf euro", -5.0),
            ("- vijf euro en een half", "- vijf euro en een half", -5.5),
            ("- vijf euro en een half per uur", "- vijf euro en een half per uur", -5.5),
            ("\u{2212} vijf euro en een half", "\u{2212} vijf euro en een half", -5.5),
        ],
    );
}

#[test]
fn the_link_word_and_the_range_digit_keep_the_amount_unsigned() {
    // After the link word the dash lists: the grammar keeps the unsigned
    // amount and the query's halved-money reader takes the half (5.5
    // there, free `twenty`). Before digits the dash signs, as pinned at
    // query level.
    rows(
        &ENGLISH_UNITS,
        &[
            ("twenty and - five dollars and a half", "five dollars", 5.0),
            ("twenty and - 5 dollars and a half", "- 5 dollars and a half", -5.5),
            ("10 - 5 dollars", "5 dollars", 5.0),
            ("minus five dollars and a half", "minus five dollars and a half", -5.5),
        ],
    );
    rows(
        &SPANISH_UNITS,
        &[
            ("veinte y - cinco euros y medio", "cinco euros", 5.0),
            ("veinte y - 5 euros y medio", "- 5 euros y medio", -5.5),
        ],
    );
    rows(
        &DUTCH_UNITS,
        &[
            ("twintig en - vijf euro en een half", "vijf euro", 5.0),
            ("twintig en - 5 euro en een half", "- 5 euro en een half", -5.5),
        ],
    );
}
