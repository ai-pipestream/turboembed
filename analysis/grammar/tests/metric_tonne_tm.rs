//! `Tm`, the Spanish abbreviation of *tonelada métrica*, is the metric
//! tonne after an amount. It is no SI symbol, but Spanish trade and mining
//! text writes it to tell the metric tonne from the short and long tons.
//! All in capitals, `TM` is the trademark sign and reads no unit. Italian
//! and Portuguese write the tonne `t` only, so `Tm` is no unit there.

use turbo_grammar::{
    DUTCH_UNITS, ENGLISH_UNITS, Grammar, ITALIAN_UNITS, Output, PORTUGUESE_UNITS, Parser, SPANISH_UNITS, Value,
};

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
fn spanish_tm_is_the_metric_tonne() {
    for (text, quantity) in [
        ("5 Tm", "5 Tm = 5 t"),
        ("5 tm", "5 tm = 5 t"),
        ("5Tm", "5Tm = 5 t"),
        ("1,5 Tm", "1,5 Tm = 1.5 t"),
        ("cinco Tm", "cinco Tm = 5 t"),
        ("300 Tm de acero", "300 Tm = 300 t"),
        ("2 millones de Tm", "2 millones de Tm = 2000000 t"),
    ] {
        assert_eq!(found(&SPANISH_UNITS, text, Output::Quantity), [quantity], "{text}");
    }
}

#[test]
fn a_tm_in_capitals_is_no_tonne() {
    for text in ["5 TM", "5TM", "Producto 5 TM"] {
        assert_eq!(found(&SPANISH_UNITS, text, Output::Quantity), Vec::<String>::new(), "{text}");
    }
}

#[test]
fn tm_is_no_unit_outside_spanish() {
    let grammars: [(&str, &dyn Grammar); 4] =
        [("en", &ENGLISH_UNITS), ("nl", &DUTCH_UNITS), ("it", &ITALIAN_UNITS), ("pt", &PORTUGUESE_UNITS)];
    for (lang, grammar) in grammars {
        for text in ["5 Tm", "5 tm"] {
            assert_eq!(found(grammar, text, Output::Quantity), Vec::<String>::new(), "{lang}: {text}");
        }
    }
}
