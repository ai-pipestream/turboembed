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
fn an_unmarked_scale_spelling_does_not_make_k_kelvin() {
    for (grammar, salary) in [
        (&SPANISH_UNITS as &dyn Grammar, "OK, 300 K de salario"),
        (&ITALIAN_UNITS, "OK, 300 K di stipendio"),
        (&PORTUGUESE_UNITS, "OK, 300 K de salário"),
    ] {
        for text in [salary, "300 K, OK", "oc 300 K", "of 300 K"] {
            assert!(found(grammar, text, Output::Quantity).is_empty(), "{}: {text}", grammar.name());
            assert_eq!(found(grammar, text, Output::Number), ["300 K = 300000"], "{}: {text}", grammar.name());
        }
        for text in ["300 K, 20º piso", "300 K, 20 o C"] {
            assert!(found(grammar, text, Output::Quantity).is_empty(), "{}: {text}", grammar.name());
        }
        let text = "300 K o 400 K";
        assert!(found(grammar, text, Output::Quantity).is_empty(), "{}: {text}", grammar.name());
        assert_eq!(
            found(grammar, text, Output::Number),
            ["300 K = 300000", "400 K = 400000"],
            "{}: {text}",
            grammar.name()
        );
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
        for (written, unit) in [("°C", "°C"), ("ºC", "°C"), ("ºF", "°F"), ("ºK", "K")] {
            let text = format!("300 K, 20 {written}");
            let all = found(grammar, &text, Output::Quantity);
            assert_eq!(
                all,
                ["300 K = 300 K".to_owned(), format!("20 {written} = 20 {unit}")],
                "{}: {text}",
                grammar.name()
            );
        }
    }
}

#[test]
fn a_degree_and_scale_in_two_words_keep_nearby_kelvin() {
    for (grammar, degree_word) in
        [(&SPANISH_UNITS as &dyn Grammar, "grados"), (&ITALIAN_UNITS, "gradi"), (&PORTUGUESE_UNITS, "graus")]
    {
        for mark in ["º", "°", degree_word] {
            for (letter, unit) in [("C", "°C"), ("F", "°F"), ("K", "K")] {
                let scale = format!("20 {mark} {letter}");
                let quantity = format!("{scale} = 20 {unit}");
                let kelvin = "300 K = 300 K".to_owned();
                for (text, expected) in [
                    (format!("{scale}, 300 K"), [quantity.clone(), kelvin.clone()]),
                    (format!("300 K, {scale}"), [kelvin, quantity]),
                ] {
                    assert_eq!(found(grammar, &text, Output::Quantity), expected, "{}: {text}", grammar.name());
                }
            }
        }
        for (text, count) in [("20 º C, a b d 300 K", 2), ("20 º C, a b d e 300 K", 1), ("300 K, a 20 º C", 1)] {
            assert_eq!(found(grammar, text, Output::Quantity).len(), count, "{}: {text}", grammar.name());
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

/// A `k` before a temperature unit is the thousands of that unit's amount
/// in the quantity output, so the number output reads it as thousands too.
#[test]
fn a_k_before_a_temperature_unit_is_thousands_in_both_outputs() {
    for (grammar, degree_word) in
        [(&SPANISH_UNITS as &dyn Grammar, "grados"), (&ITALIAN_UNITS, "gradi"), (&PORTUGUESE_UNITS, "graus")]
    {
        for unit in ["kelvin", degree_word, "°C", "ºC", "fahrenheit"] {
            let text = format!("temperatura 5 K {unit}");
            let numbers = found(grammar, &text, Output::Number);
            assert_eq!(
                numbers.first().map(String::as_str),
                Some("5 K = 5000"),
                "{}: {text} reads {numbers:?}",
                grammar.name()
            );
            let quantities = found(grammar, &text, Output::Quantity);
            assert!(
                quantities.first().is_some_and(|q| q.starts_with("5 K") && q.contains("= 5000 ")),
                "{}: {text} reads {quantities:?}",
                grammar.name()
            );
        }
        // A bare `o` is `or`, no degree, so both amounts stay kelvin.
        let text = "temperatura 300 K o 400 K";
        assert_eq!(found(grammar, text, Output::Number), ["300 = 300", "400 = 400"], "{}: {text}", grammar.name());
    }
}

const ES: &dyn Grammar = &SPANISH_UNITS;
const IT: &dyn Grammar = &ITALIAN_UNITS;
const PT: &dyn Grammar = &PORTUGUESE_UNITS;

/// A `k` before the letters and dollar sign a language reads as a
/// currency, or glued to a unit by a hyphen, is the thousands of that
/// amount in the quantity output, so the number output reads thousands
/// too, by a temperature word as anywhere.
#[test]
fn a_k_before_a_dollar_currency_or_a_hyphened_unit_is_thousands_in_both_outputs() {
    let cases: [(&dyn Grammar, &str, &str); 30] = [
        (ES, "temperatura 5 K c$", "5 K c$ = 5000 CAD"),
        (ES, "temperatura 5 K us$", "5 K us$ = 5000 USD"),
        (ES, "temperatura 5 K u$d", "5 K u$d = 5000 USD"),
        (ES, "la temperatura cuesta 5 K us$", "5 K us$ = 5000 USD"),
        (ES, "temperatura 5 K de c$", "5 K de c$ = 5000 CAD"),
        (ES, "temperatura 5 K de u$d", "5 K de u$d = 5000 USD"),
        (ES, "temperatura 5 K-euros", "5 K-euros = 5000 EUR"),
        (ES, "temperatura 5 K-us$", "5 K-us$ = 5000 USD"),
        (ES, "temperatura 5 K-€", "5 K-€ = 5000 EUR"),
        (ES, "temperatura 5 K-USD", "5 K-USD = 5000 USD"),
        (IT, "temperatura 5 K c$", "5 K c$ = 5000 CAD"),
        (IT, "temperatura 5 K c $", "5 K c $ = 5000 CAD"),
        (IT, "temperatura 5 K hk$", "5 K hk$ = 5000 HKD"),
        (IT, "temperatura 5 K hk $", "5 K hk $ = 5000 HKD"),
        (IT, "la temperatura costa 5 K us $", "5 K us $ = 5000 USD"),
        (IT, "temperatura 5 K u$d", "5 K u$d = 5000 USD"),
        (IT, "temperatura 5 K di c $", "5 K di c $ = 5000 CAD"),
        (IT, "temperatura 5 K-euro", "5 K-euro = 5000 EUR"),
        (IT, "temperatura 5 K-c $", "5 K-c $ = 5000 CAD"),
        (IT, "temperatura 5 K-u$d", "5 K-u$d = 5000 USD"),
        (PT, "temperatura 5 K c$", "5 K c$ = 5000 CAD"),
        (PT, "temperatura 5 K r$", "5 K r$ = 5000 BRL"),
        (PT, "temperatura 5 K us$", "5 K us$ = 5000 USD"),
        (PT, "temperatura 5 K u$d", "5 K u$d = 5000 USD"),
        (PT, "temperatura 5 K de r$", "5 K de r$ = 5000 BRL"),
        (PT, "temperatura 5 K-euros", "5 K-euros = 5000 EUR"),
        (PT, "temperatura 5 K-r$", "5 K-r$ = 5000 BRL"),
        (ES, "temperatura 5K c$", "5K c$ = 5000 CAD"),
        (IT, "temperatura 5K di c $", "5K di c $ = 5000 CAD"),
        (PT, "temperatura 5K-euros", "5K-euros = 5000 EUR"),
    ];
    let mut wrong = Vec::new();
    for (grammar, text, quantity) in cases {
        let (q, n) = (found(grammar, text, Output::Quantity), found(grammar, text, Output::Number));
        let number = if text.contains("5K") { "5K = 5000" } else { "5 K = 5000" };
        if q != [quantity] || n != [number] {
            wrong.push(format!("{}: {text}\n  quantity {q:?}\n  number   {n:?}", grammar.name()));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// What the language reads as no unit after the `k` leaves a kelvin
/// amount in both outputs: letters of another language's dollar, a dollar
/// sign apart from its letters outside Italian, `u$` without its `d`, a
/// hyphen that is not glued on both sides, and the `de` or `di` of
/// another language.
#[test]
fn a_k_before_no_unit_of_the_language_stays_kelvin_in_both_outputs() {
    let cases: [(&dyn Grammar, &str); 22] = [
        (ES, "temperatura 5 K c $"),
        (ES, "temperatura 5 K us $"),
        (ES, "temperatura 5 K hk$"),
        (ES, "temperatura 5 K r$"),
        (ES, "temperatura 5 K u$"),
        (ES, "temperatura 5 K u$ d"),
        (ES, "temperatura 5 K u $d"),
        (ES, "temperatura 5 K -euros"),
        (ES, "temperatura 5 K- euros"),
        (ES, "temperatura 5 K-de euros"),
        (ES, "temperatura 5 K di euros"),
        (ES, "temperatura 5 K di c$"),
        (IT, "temperatura 5 K r$"),
        (IT, "temperatura 5 K u$"),
        (IT, "temperatura 5 K -euro"),
        (IT, "temperatura 5 K de euro"),
        (IT, "temperatura 5 K de c $"),
        (IT, "temperatura 5 K de u$d"),
        (PT, "temperatura 5 K hk$"),
        (PT, "temperatura 5 K us $"),
        (PT, "temperatura 5 K- euros"),
        (PT, "temperatura 5 K di euros"),
    ];
    let mut wrong = Vec::new();
    for (grammar, text) in cases {
        let (q, n) = (found(grammar, text, Output::Quantity), found(grammar, text, Output::Number));
        if q.first().map(String::as_str) != Some("5 K = 5 K") || n != ["5 = 5"] {
            wrong.push(format!("{}: {text}\n  quantity {q:?}\n  number   {n:?}", grammar.name()));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A capital `M`, `G` or `T` is no metric unit in Spanish, so after a
/// kelvin amount it leaves the `k` kelvin in both outputs. The small
/// letter is the unit, and the `k` its thousands.
#[test]
fn a_capital_metric_letter_after_k_is_no_unit_in_spanish() {
    for letter in ["M", "G", "T"] {
        for text in [format!("temperatura 5 K {letter}"), format!("temperatura 5 K-{letter}")] {
            assert_eq!(found(ES, &text, Output::Quantity), ["5 K = 5 K"], "{text}");
            assert_eq!(found(ES, &text, Output::Number), ["5 = 5"], "{text}");
        }
    }
    for (text, quantity) in [("temperatura 5 K m", "5 K m = 5000 m"), ("temperatura 5 K-g", "5 K-g = 5000 g")] {
        assert_eq!(found(ES, text, Output::Quantity), [quantity], "{text}");
        assert_eq!(found(ES, text, Output::Number), ["5 K = 5000"], "{text}");
    }
}
