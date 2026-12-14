//! A bare `k` or `K` after an amount is a thousand, as in English, in every
//! unit grammar. Spanish, Italian and Portuguese read it as kelvin only
//! after a degree (`5 °K`) or with a temperature word near it
//! (`convertir 200 K en fahrenheit`).

use turbo_grammar::{
    DUTCH_UNITS, ENGLISH_UNITS, Grammar, ITALIAN_UNITS, Output, PORTUGUESE_UNITS, Parser, SPANISH_UNITS, Value,
};

const GRAMMARS: [(&str, &dyn Grammar); 5] = [
    ("en", &ENGLISH_UNITS),
    ("es", &SPANISH_UNITS),
    ("nl", &DUTCH_UNITS),
    ("it", &ITALIAN_UNITS),
    ("pt", &PORTUGUESE_UNITS),
];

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
fn a_bare_k_after_an_amount_is_a_thousand() {
    for (lang, grammar) in GRAMMARS {
        for (text, number) in [("5 K", "5 K = 5000"), ("5K", "5K = 5000"), ("300 k", "300 k = 300000")] {
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
            assert_eq!(found(grammar, text, Output::Number), [number], "{lang}: {text}");
        }
        assert_eq!(found(grammar, "5 k€", Output::Quantity), ["5 k€ = 5000 EUR"], "{lang}: 5 k€");
    }
}

#[test]
fn a_bare_k_by_a_temperature_word_is_kelvin() {
    let cases: [(&dyn Grammar, &str, &str); 9] = [
        (&SPANISH_UNITS, "convertir 200 K en fahrenheit", "200 K = 200 K"),
        (&SPANISH_UNITS, "Convertir 106 K a grados centígrados", "106 K = 106 K"),
        (&SPANISH_UNITS, "la temperatura es de 300 K", "300 K = 300 K"),
        (&ITALIAN_UNITS, "convertire 200 K in fahrenheit", "200 K = 200 K"),
        (&ITALIAN_UNITS, "convertire 106 K in gradi centigradi", "106 K = 106 K"),
        (&ITALIAN_UNITS, "la temperatura è di 300 K", "300 K = 300 K"),
        (&PORTUGUESE_UNITS, "converter 200 K em fahrenheit", "200 K = 200 K"),
        (&PORTUGUESE_UNITS, "Converter 106 K em graus centígrados", "106 K = 106 K"),
        (&PORTUGUESE_UNITS, "a temperatura é de 300 K", "300 K = 300 K"),
    ];
    for (grammar, text, kelvin) in cases {
        let all = found(grammar, text, Output::Quantity);
        assert!(all.iter().any(|q| q == kelvin), "{}: {text} reads {all:?}", grammar.name());
    }
    for grammar in [&SPANISH_UNITS as &dyn Grammar, &ITALIAN_UNITS, &PORTUGUESE_UNITS] {
        for text in ["300 K, 20 °C", "300 K, 20 ºC"] {
            let all = found(grammar, text, Output::Quantity);
            assert_eq!(all[0], "300 K = 300 K", "{}: {text} reads {all:?}", grammar.name());
        }
    }
}

#[test]
fn a_k_after_a_degree_is_kelvin() {
    for (grammar, degrees) in [
        (&SPANISH_UNITS as &dyn Grammar, "5 grados K"),
        (&ITALIAN_UNITS, "5 gradi K"),
        (&PORTUGUESE_UNITS, "5 graus K"),
    ] {
        for text in ["5 °K", "5 ° K", "5 °k", "5 ºK", degrees] {
            assert_eq!(found(grammar, text, Output::Quantity), [format!("{text} = 5 K")], "{}: {text}", grammar.name());
        }
    }
}

#[test]
fn a_kelvin_amount_is_no_thousands() {
    let cases: [(&dyn Grammar, &str, &str); 9] = [
        (&SPANISH_UNITS, "convertir 200 K en fahrenheit", "200 = 200"),
        (&SPANISH_UNITS, "la temperatura es de 300 K", "300 = 300"),
        (&SPANISH_UNITS, "300 K, 20 °C", "300 = 300"),
        (&ITALIAN_UNITS, "convertire 200 K in fahrenheit", "200 = 200"),
        (&ITALIAN_UNITS, "la temperatura è di 300 K", "300 = 300"),
        (&ITALIAN_UNITS, "300 K, 20 °C", "300 = 300"),
        (&PORTUGUESE_UNITS, "converter 200 K em fahrenheit", "200 = 200"),
        (&PORTUGUESE_UNITS, "a temperatura é de 300 K", "300 = 300"),
        (&PORTUGUESE_UNITS, "300 K, 20 °C", "300 = 300"),
    ];
    for (grammar, text, amount) in cases {
        let numbers = found(grammar, text, Output::Number);
        assert_eq!(numbers.first().map(String::as_str), Some(amount), "{}: {text} reads {numbers:?}", grammar.name());
        assert!(!numbers.iter().any(|n| n.contains(" K = ")), "{}: {text} reads {numbers:?}", grammar.name());
    }
}

#[test]
fn a_k_before_another_unit_stays_thousands_by_a_temperature_word() {
    for (grammar, text, number) in [
        (&SPANISH_UNITS as &dyn Grammar, "la temperatura cuesta 5 k€", "5 k = 5000"),
        (&SPANISH_UNITS, "la temperatura cuesta 5 K de euros", "5 K = 5000"),
        (&ITALIAN_UNITS, "la temperatura costa 5 K EUR", "5 K = 5000"),
        (&PORTUGUESE_UNITS, "a temperatura custa 5 K euros", "5 K = 5000"),
    ] {
        assert_eq!(found(grammar, text, Output::Number), [number], "{}: {text}", grammar.name());
        let money = found(grammar, text, Output::Quantity);
        assert!(money.iter().any(|q| q.ends_with("= 5000 EUR")), "{}: {text} reads {money:?}", grammar.name());
    }
}
