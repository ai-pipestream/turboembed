//! In the unit grammars a bare count after money folds as hundredths
//! only when it is a plain number: a dozen count (`a half dozen`,
//! `een half dozijn`) ends in its dozen word and stays out.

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
fn english_dozen_counts_do_not_fold() {
    rows(
        &ENGLISH_UNITS,
        &[
            ("5 dollars and a half dozen", "5 dollars", 5.0),
            ("5 dollars and half a dozen", "5 dollars", 5.0),
            ("5 dollars and a dozen", "5 dollars", 5.0),
            ("5 dollars a dozen", "5 dollars", 5.0),
            ("5 dollars and two dozen", "5 dollars", 5.0),
            ("5 dollars and six", "5 dollars and six", 5.06),
            ("15 dollars fifty", "15 dollars fifty", 15.5),
            ("5 dollars and a half", "5 dollars and a half", 5.5),
            ("a dozen dollars and fifty", "a dozen dollars and fifty", 12.5),
        ],
    );
}

#[test]
fn dutch_dozen_counts_do_not_fold() {
    rows(
        &DUTCH_UNITS,
        &[
            ("5 euro en een half dozijn", "5 euro", 5.0),
            ("5 euro en een dozijn", "5 euro", 5.0),
            ("5 euro en twee dozijn", "5 euro", 5.0),
            ("5 euro en zes", "5 euro en zes", 5.06),
            ("5 euro en 50", "5 euro en 50", 5.5),
            ("5 euro en een half", "5 euro en een half", 5.5),
        ],
    );
}

#[test]
fn spanish_dozen_counts_do_not_fold() {
    rows(
        &SPANISH_UNITS,
        &[
            ("5 euros y media docena", "5 euros", 5.0),
            ("5 euros y seis", "5 euros y seis", 5.06),
            ("5 euros y medio", "5 euros y medio", 5.5),
        ],
    );
}
