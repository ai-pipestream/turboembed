//! A capital `G` glued to a number below 10 with no currency sign beside
//! it is a mobile network generation (`5G`, `4G`, `2.5G`), not a billion,
//! and like any digits glued to a word it reads no number. Spaced (`5 G`),
//! by a currency sign (`$5G`, `5G€`) or after 10 or more (`10G`, as the
//! Recognizers-Text number specification reads it) it stays a billion. `K` and `M` keep their glued scale (`100K`,
//! `5M`), the usual way to write a count of thousands or millions.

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
fn a_glued_g_alone_is_no_billion() {
    for (lang, grammar) in GRAMMARS {
        for text in ["5G", "la rete 5G", "4G", "5G.", "(5G)", "LTE/5G", "2.5G", "6G"] {
            assert_eq!(found(grammar, text, Output::Number), Vec::<String>::new(), "{lang}: {text}");
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
        }
    }
}

#[test]
fn a_spaced_g_or_one_by_a_currency_sign_is_a_billion() {
    for (lang, grammar) in GRAMMARS {
        for (text, number) in [
            ("5 G", "5 G = 5000000000"),
            ("$5G", "5G = 5000000000"),
            ("5G€", "5G = 5000000000"),
            ("10G", "10G = 10000000000"),
        ] {
            assert_eq!(found(grammar, text, Output::Number), [number], "{lang}: {text}");
        }
        for (text, quantity) in [
            ("$5G", "$5G = 5000000000 dollar"),
            ("5G€", "5G€ = 5000000000 EUR"),
            ("5G $", "5G $ = 5000000000 dollar"),
            ("5 G€", "5 G€ = 5000000000 EUR"),
        ] {
            assert_eq!(found(grammar, text, Output::Quantity), [quantity], "{lang}: {text}");
        }
    }
}

#[test]
fn a_glued_k_or_m_keeps_its_scale() {
    for (lang, grammar) in GRAMMARS {
        assert_eq!(found(grammar, "5M", Output::Number), ["5M = 5000000"], "{lang}");
        assert_eq!(found(grammar, "$5M", Output::Quantity), ["$5M = 5000000 dollar"], "{lang}");
    }
    for (lang, grammar) in [("en", &ENGLISH_UNITS as &dyn Grammar), ("es", &SPANISH_UNITS), ("nl", &DUTCH_UNITS)] {
        assert_eq!(found(grammar, "100K", Output::Number), ["100K = 100000"], "{lang}");
    }
}

#[test]
fn a_glued_g_before_a_hyphenated_currency_sign_is_a_billion() {
    for (lang, grammar) in GRAMMARS {
        for (text, quantity) in [("5G-€", "5G-€ = 5000000000 EUR"), ("5G-$", "5G-$ = 5000000000 dollar")] {
            assert_eq!(found(grammar, text, Output::Number), ["5G = 5000000000"], "{lang}: {text}");
            assert_eq!(found(grammar, text, Output::Quantity), [quantity], "{lang}: {text}");
        }
        for text in ["5G-ready", "5G-1", "5G-netwerk", "5G - €", "5G $50", "5G-$50"] {
            let numbers = found(grammar, text, Output::Number);
            assert!(numbers.iter().all(|n| !n.starts_with("5G")), "{lang}: {text}: {numbers:?}");
        }
    }
}
