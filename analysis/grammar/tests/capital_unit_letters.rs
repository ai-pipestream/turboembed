//! A capital `M`, `G` or `T` after an amount is a million, a billion or a
//! trillion, not metres, grams or tonnes, in every unit grammar that has
//! those symbols; the lowercase symbols keep their units.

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
fn a_capital_scale_letter_is_no_metric_unit() {
    for (lang, grammar) in GRAMMARS {
        for text in ["5 M", "5M", "1,5 M", "5 M/s", "5 M2", "5 G", "5 T", "5 G de datos", "5 T de acero"] {
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
        }
        for (text, number) in [("5 M", "5 M = 5000000"), ("5 G", "5 G = 5000000000"), ("5 T", "5 T = 5000000000000")] {
            assert_eq!(found(grammar, text, Output::Number), [number], "{lang}: {text}");
        }
    }
}

#[test]
fn the_lowercase_symbols_keep_their_units() {
    for (lang, grammar) in GRAMMARS {
        for (text, quantity) in [
            ("5 m", "5 m = 5 m"),
            ("5 m2", "5 m2 = 5 m²"),
            ("5 m/s", "5 m/s = 5 m/s"),
            ("5 g", "5 g = 5 g"),
            ("5 t", "5 t = 5 t"),
            ("5 km", "5 km = 5 km"),
            ("5 KM", "5 KM = 5 km"),
            ("5 MB", "5 MB = 5 MB"),
            ("5 Mb", "5 Mb = 5 Mbit"),
            ("5 GB", "5 GB = 5 GB"),
            ("5 MG", "5 MG = 5 mg"),
            ("5 L", "5 L = 5 l"),
        ] {
            assert_eq!(found(grammar, text, Output::Quantity), [quantity], "{lang}: {text}");
        }
    }
}

#[test]
fn a_capital_m_before_a_currency_is_millions_of_it() {
    for (lang, grammar) in GRAMMARS {
        for text in ["5 M€", "5 M euro"] {
            assert_eq!(found(grammar, text, Output::Quantity), [format!("{text} = 5000000 EUR")], "{lang}: {text}");
        }
    }
    assert_eq!(found(&SPANISH_UNITS, "5 M de euros", Output::Quantity), ["5 M de euros = 5000000 EUR"]);
    assert_eq!(found(&SPANISH_UNITS, "5 M de habitantes", Output::Quantity), Vec::<String>::new());
    assert_eq!(found(&DUTCH_UNITS, "5 mln euro", Output::Quantity), ["5 mln euro = 5000000 EUR"]);
    assert_eq!(found(&DUTCH_UNITS, "5 M inwoners", Output::Quantity), Vec::<String>::new());
}

#[test]
fn a_capital_t_before_metric_is_a_tonne() {
    let grammars: [(&str, &dyn Grammar, &str); 3] =
        [("es", &SPANISH_UNITS, "métricas"), ("it", &ITALIAN_UNITS, "metriche"), ("pt", &PORTUGUESE_UNITS, "métricas")];
    for (lang, grammar, plural) in grammars {
        for text in ["5 T. métrica", "5 T. metrica", "5 T.métrica", "5 T métrica", "5 T metrica", "5 t. métrica"] {
            assert_eq!(found(grammar, text, Output::Quantity), [format!("{text} = 5 t")], "{lang}: {text}");
        }
        for text in [format!("5 T. {plural}"), format!("5 T {plural}")] {
            assert_eq!(found(grammar, &text, Output::Quantity), [format!("{text} = 5 t")], "{lang}: {text}");
        }
    }
}

#[test]
fn a_capital_t_before_metric_is_no_trillion() {
    let grammars: [(&str, &dyn Grammar, &str); 3] =
        [("es", &SPANISH_UNITS, "métricas"), ("it", &ITALIAN_UNITS, "metriche"), ("pt", &PORTUGUESE_UNITS, "métricas")];
    for (lang, grammar, plural) in grammars {
        for text in ["5 T. metrica", "5 T metrica", "5 T.metrica", "5 T. métrica", "5 T métrica", "5 T.métrica"] {
            assert_eq!(found(grammar, text, Output::Number), ["5 = 5"], "{lang}: {text}");
        }
        for text in [format!("5 T. {plural}"), format!("5 T {plural}")] {
            assert_eq!(found(grammar, &text, Output::Number), ["5 = 5"], "{lang}: {text}");
        }
        assert_eq!(found(grammar, "5 T", Output::Number), ["5 T = 5000000000000"], "{lang}");
        assert_eq!(found(grammar, "5 T de acero", Output::Number), ["5 T = 5000000000000"], "{lang}");
    }
}

#[test]
fn another_languages_metric_plural_keeps_the_trillion() {
    let grammars: [(&str, &dyn Grammar, &str); 3] =
        [("es", &SPANISH_UNITS, "metriche"), ("it", &ITALIAN_UNITS, "métricas"), ("pt", &PORTUGUESE_UNITS, "metriche")];
    for (lang, grammar, foreign) in grammars {
        for text in [format!("5 T. {foreign}"), format!("5 T {foreign}")] {
            assert_eq!(found(grammar, &text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
            assert_eq!(found(grammar, &text, Output::Number), ["5 T = 5000000000000"], "{lang}: {text}");
        }
    }
}

/// Italian and Portuguese queries read their quantities from these
/// grammars too (#4119), so their capital letters are no unit either.
#[test]
fn a_capital_letter_is_no_unit_in_italian_or_portuguese() {
    for (lang, grammar) in [("it", &ITALIAN_UNITS as &dyn Grammar), ("pt", &PORTUGUESE_UNITS)] {
        for text in ["5 M", "5M", "5 G", "5 T", "5 MI", "5 Mi"] {
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
        }
        assert!(!found(grammar, "5 M€", Output::Quantity).iter().any(|q| q.starts_with("5 M = ")), "{lang}: 5 M€");
        for (text, quantity) in [
            ("5 m", "5 m = 5 m"),
            ("5 g", "5 g = 5 g"),
            ("5 t", "5 t = 5 t"),
            ("5 mi", "5 mi = 5 mi"),
            ("5 MW", "5 MW = 5 MW"),
        ] {
            assert_eq!(found(grammar, text, Output::Quantity), [quantity], "{lang}: {text}");
        }
    }
}
