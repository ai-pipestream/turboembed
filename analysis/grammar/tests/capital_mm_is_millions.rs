//! A capital `MM` after an amount is a million in English and Spanish, as
//! their number grammars read it, not millimetres; a lowercase `mm` stays
//! the millimetre.

use turbo_grammar::{ENGLISH_UNITS, Grammar, Output, Parser, SPANISH_UNITS, Value};

const GRAMMARS: [(&str, &dyn Grammar); 2] = [("en", &ENGLISH_UNITS), ("es", &SPANISH_UNITS)];

/// Each selected mention of `output` as `span = value symbol`, or `span = value` for a number.
fn found(grammar: &'static dyn Grammar, text: &str, output: Output) -> Vec<String> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut out = Vec::new();
    parser.select(text, output, &mut out);
    out.iter()
        .map(|m| {
            let span = &text[m.start as usize..m.end as usize];
            match m.value {
                Value::Quantity(q) => format!("{span} = {} {}", q.value(), q.unit().symbol()),
                Value::Num(n) => format!("{span} = {}", n.value),
                v => format!("{span} = {v:?}"),
            }
        })
        .collect()
}

#[test]
fn a_capital_mm_is_a_million() {
    for (lang, grammar) in GRAMMARS {
        for (text, number) in [("5 MM", "5 MM = 5000000"), ("5MM", "5MM = 5000000"), ("20 MM", "20 MM = 20000000")] {
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
            assert_eq!(found(grammar, text, Output::Number), [number], "{lang}: {text}");
        }
    }
}

#[test]
fn a_lowercase_mm_is_a_millimetre() {
    for (lang, grammar) in GRAMMARS {
        for (text, quantity) in [("5 mm", "5 mm = 5 mm"), ("5mm", "5mm = 5 mm"), ("5 mm2", "5 mm2 = 5 mm²")] {
            assert_eq!(found(grammar, text, Output::Quantity), [quantity], "{lang}: {text}");
            let numbers = found(grammar, text, Output::Number);
            assert!(!numbers.iter().any(|n| n.ends_with("000000")), "{lang}: {text} reads {numbers:?}");
        }
    }
}
