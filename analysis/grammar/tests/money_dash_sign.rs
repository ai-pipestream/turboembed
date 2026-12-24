//! Only a dash that touches the amount is a minus, in the English,
//! Spanish and Dutch unit grammars alike: before digits, words, a
//! currency symbol or code, a rate and a measure. A dash set off by a
//! space separates, lists or joins a range, and the amount is positive;
//! a temperature in digits alone keeps it as a minus.

use turbo_grammar::{DUTCH_UNITS, ENGLISH_UNITS, Grammar, Output, Parser, SPANISH_UNITS, Value};

fn quantities(grammar: &'static dyn Grammar, text: &str) -> Vec<(String, f64)> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut matches = Vec::new();
    parser.select(text, Output::Quantity, &mut matches);
    matches
        .iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64())),
            // A unit word alone (`dollars`) is no amount.
            _ => None,
        })
        .collect()
}

/// Checks every row before it fails: the text and its amounts.
fn check(grammar: &'static dyn Grammar, rows: &[(&str, &[(&str, f64)])]) {
    let mut misses = Vec::new();
    for &(text, want) in rows {
        let want: Vec<_> = want.iter().map(|&(surface, amount)| (surface.to_owned(), amount)).collect();
        let got = quantities(grammar, text);
        if got != want {
            misses.push(format!("{} {text:?}: got {got:?}, want {want:?}", grammar.name()));
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Each amount with a dash glued to it is negative as a whole, and with a
/// spaced dash it reads as it does alone, without the dash.
fn glued_signs_and_spaced_separates(grammar: &'static dyn Grammar, amounts: &[(&str, f64)]) {
    let mut misses = Vec::new();
    for &(amount, value) in amounts {
        for dash in ["-", "\u{2212}"] {
            let glued = format!("{dash}{amount}");
            for (text, want) in [
                (glued.clone(), (glued, -value)),
                (format!("{dash} {amount}"), (amount.to_owned(), value)),
                (format!("x:\n{dash} {amount}"), (amount.to_owned(), value)),
            ] {
                let got = quantities(grammar, &text);
                if got != [want.clone()] {
                    misses.push(format!("{} {text:?}: got {got:?}, want {want:?}", grammar.name()));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn only_a_glued_dash_negates_an_amount() {
    glued_signs_and_spaced_separates(
        &ENGLISH_UNITS,
        &[
            ("5 dollars", 5.0),
            ("five dollars", 5.0),
            ("$5", 5.0),
            ("$1,200.50", 1200.5),
            ("$2k", 2000.0),
            ("US$5", 5.0),
            ("USD 5", 5.0),
            ("5 USD", 5.0),
            ("2 million dollars", 2e6),
            ("5 dollars and a half", 5.5),
            ("five dollars and a half", 5.5),
            ("$5 and a half", 5.5),
            ("5 dollars per hour", 5.0),
            ("five dollars per hour", 5.0),
            ("$5 per hour", 5.0),
            ("$5/hour", 5.0),
            ("five dollars and a half per hour", 5.5),
            ("5 dollars and 20 cents", 5.2),
            ("five dollars and twenty cents", 5.2),
            ("2 pounds", 2.0),
            ("two pounds", 2.0),
            ("5 feet 6 inches", 5.5),
            ("five feet six inches", 5.5),
            ("five kilos", 5.0),
        ],
    );
    glued_signs_and_spaced_separates(
        &SPANISH_UNITS,
        &[
            ("5 euros", 5.0),
            ("cinco euros", 5.0),
            ("€5", 5.0),
            ("1.200 euros", 1200.0),
            ("5 euros y medio", 5.5),
            ("cinco euros y medio", 5.5),
            ("5 euros por hora", 5.0),
            ("€5 por hora", 5.0),
            ("cinco euros y medio por hora", 5.5),
            ("cinco euros con veinte céntimos", 5.2),
            ("2 kilos", 2.0),
            ("dos kilos", 2.0),
        ],
    );
    glued_signs_and_spaced_separates(
        &DUTCH_UNITS,
        &[
            ("5 euro", 5.0),
            ("vijf euro", 5.0),
            ("€5", 5.0),
            ("€ 5,50", 5.5),
            ("5 euro en een half", 5.5),
            ("vijf euro en een half", 5.5),
            ("5 euro per uur", 5.0),
            ("€5 per uur", 5.0),
            ("vijf euro en een half per uur", 5.5),
            ("vijf euro en twintig cent", 5.2),
            ("2 kilo", 2.0),
            ("twee ons", 200.0),
        ],
    );
}

/// A temperature is written with its sign, so in digits it keeps the
/// spaced dash as a minus, as the Recognizers-Text cases ask.
#[test]
fn a_temperature_in_digits_takes_a_spaced_minus() {
    check(
        &ENGLISH_UNITS,
        &[
            ("-20 °C", &[("-20 °C", -20.0)]),
            ("- 20 °C", &[("- 20 °C", -20.0)]),
            ("convert - 20 degrees Fahrenheit", &[("- 20 degrees Fahrenheit", -20.0)]),
            ("-twenty degrees Celsius", &[("-twenty degrees Celsius", -20.0)]),
            ("- twenty degrees Celsius", &[("twenty degrees Celsius", 20.0)]),
            ("10 - 20 °C", &[("20 °C", 20.0)]),
        ],
    );
    check(
        &SPANISH_UNITS,
        &[
            ("convertir - 20 grados Fahrenheit", &[("- 20 grados Fahrenheit", -20.0)]),
            ("- veinte grados Celsius", &[("veinte grados Celsius", 20.0)]),
        ],
    );
    check(
        &DUTCH_UNITS,
        &[
            ("converteer - 20 graden Fahrenheit", &[("- 20 graden Fahrenheit", -20.0)]),
            ("- twintig graden Celsius", &[("twintig graden Celsius", 20.0)]),
        ],
    );
}

#[test]
fn a_dash_between_words_or_numbers_is_no_sign() {
    check(
        &ENGLISH_UNITS,
        &[
            ("laptop - five hundred dollars", &[("five hundred dollars", 500.0)]),
            ("rent - 2000 dollars per month", &[("2000 dollars per month", 2000.0)]),
            ("The deal - $500 - was signed.", &[("$500", 500.0)]),
            ("- 2 pounds of flour\n- two cups of milk", &[("2 pounds", 2.0), ("two cups", 2.0)]),
            ("10 - 5 dollars", &[("5 dollars", 5.0)]),
            ("ten - twenty dollars", &[("twenty dollars", 20.0)]),
            ("five dollars - ten dollars", &[("five dollars", 5.0), ("ten dollars", 10.0)]),
            // A dash glued to what stands before it joins the two.
            ("under-$50", &[("$50", 50.0)]),
            ("under-50 dollars", &[("50 dollars", 50.0)]),
            ("$5-$10", &[("$5", 5.0), ("$10", 10.0)]),
            ("5-10 euros", &[("10 euros", 10.0)]),
            ("twenty-five dollars", &[("twenty-five dollars", 25.0)]),
            ("--5 dollars", &[("5 dollars", 5.0)]),
            // A currency before a spaced dash has no amount after it.
            ("USD - 5", &[]),
        ],
    );
    check(
        &SPANISH_UNITS,
        &[
            ("alquiler - 500 euros por mes", &[("500 euros por mes", 500.0)]),
            ("diez - veinte kilos", &[("veinte kilos", 20.0)]),
        ],
    );
    check(
        &DUTCH_UNITS,
        &[
            ("huur - 500 euro per maand", &[("500 euro per maand", 500.0)]),
            ("tien - twintig kilo", &[("twintig kilo", 20.0)]),
        ],
    );
}

#[test]
fn a_joining_word_before_the_dash_changes_nothing() {
    check(
        &ENGLISH_UNITS,
        &[
            ("twenty and - 5 dollars and a half", &[("5 dollars and a half", 5.5)]),
            ("twenty and -5 dollars and a half", &[("-5 dollars and a half", -5.5)]),
            ("-five dollars and -ten dollars", &[("-five dollars", -5.0), ("-ten dollars", -10.0)]),
            ("minus five dollars and a half", &[("minus five dollars and a half", -5.5)]),
            // The inches lengthen a negative length.
            ("minus 5 feet 6 inches", &[("minus 5 feet 6 inches", -5.5)]),
        ],
    );
    check(
        &SPANISH_UNITS,
        &[
            ("veinte y - 5 euros y medio", &[("5 euros y medio", 5.5)]),
            ("veinte y -5 euros y medio", &[("-5 euros y medio", -5.5)]),
        ],
    );
    check(
        &DUTCH_UNITS,
        &[
            ("twintig en - 5 euro en een half", &[("5 euro en een half", 5.5)]),
            ("twintig en -5 euro en een half", &[("-5 euro en een half", -5.5)]),
        ],
    );
}

#[test]
fn an_age_takes_no_sign() {
    // `-5 años` is no age, in digits or in words.
    check(&SPANISH_UNITS, &[("-5 años", &[]), ("-cinco años", &[])]);
    check(&DUTCH_UNITS, &[("-5 jaar", &[]), ("-vijf jaar", &[])]);
}

#[test]
fn a_number_alone_keeps_the_spaced_minus() {
    // No unit follows, so the unit grammars read the number as the number
    // grammars do. Before a unit the number keeps its sign in the numbers
    // output as well, and the amount is positive.
    let numbers = |grammar: &'static dyn Grammar, text: &str| -> Vec<(String, f64)> {
        let mut parser = Parser::new(grammar);
        parser.parse(text);
        let mut matches = Vec::new();
        parser.select(text, Output::Number, &mut matches);
        let value = |m: &turbo_grammar::Mention| match m.value {
            Value::Num(n) => Some((text[m.start as usize..m.end as usize].to_owned(), n.value.to_f64())),
            _ => None,
        };
        matches.iter().filter_map(value).collect()
    };
    for grammar in [&ENGLISH_UNITS as &'static dyn Grammar, &SPANISH_UNITS, &DUTCH_UNITS] {
        for (text, surface, want) in [
            ("x = - 3", "- 3", -3.0),
            ("the result was - 5", "- 5", -5.0),
            ("\u{2212} 7", "\u{2212} 7", -7.0),
            ("-5", "-5", -5.0),
            ("laptop - 2 kg", "- 2", -2.0),
            ("3 - 5", "3", 3.0),
        ] {
            let got = numbers(grammar, text);
            assert_eq!(got.first(), Some(&(surface.to_owned(), want)), "{} {text:?}", grammar.name());
        }
        assert_eq!(quantities(grammar, "laptop - 2 kg"), [("2 kg".to_owned(), 2.0)]);
    }
}

#[test]
fn a_spaced_dash_after_a_comparison_is_a_minus() {
    let kilos = |surface| [(surface, -5.0)];
    for text in
        ["below - 5 kg", "more than - 5 kg", "at least - 5 kg", "< - 5 kg", "> - 5 kg", "= - 5 kg", "from - 5 kg"]
    {
        check(&ENGLISH_UNITS, &[(text, &kilos("- 5 kg"))]);
    }
    for text in ["menos de - 5 kg", "m\u{e1}s de - 5 kg", "mayor que - 5 kg", "entre - 5 kg"] {
        check(&SPANISH_UNITS, &[(text, &kilos("- 5 kg"))]);
    }
    for text in ["minder dan - 5 kg", "onder - 5 kg", "tussen - 5 kg"] {
        check(&DUTCH_UNITS, &[(text, &kilos("- 5 kg"))]);
    }
    // Words take no spaced dash, a line of a list is none of the
    // comparison before it, and a quoted line's mark compares nothing.
    check(
        &ENGLISH_UNITS,
        &[
            ("below - five kilos", &[("five kilos", 5.0)]),
            ("see below\n- 5 kg of flour", &[("5 kg", 5.0)]),
            ("they wrote\n> - 5 kg of flour", &[("5 kg", 5.0)]),
        ],
    );
    check(&SPANISH_UNITS, &[("bolsa de - 5 kg", &[("5 kg", 5.0)])]);
}

/// A cue of the comparison table that the query step reads keeps the
/// spaced minus after it, as the comparisons above do.
#[test]
fn a_cue_of_the_comparison_table_keeps_the_spaced_minus() {
    let kilos: &[(&str, f64)] = &[("- 5 kg", -5.0)];
    for text in [
        "up to - 5 kg",
        "min - 5 kg",
        "minimum - 5 kg",
        "max - 5 kg",
        "maximum of - 5 kg",
        "a minimum of - 5 kg",
        "not over - 5 kg",
        "\u{2a7e} - 5 kg",
    ] {
        check(&ENGLISH_UNITS, &[(text, kilos)]);
    }
    for text in [
        "al menos - 5 kg",
        "por lo menos - 5 kg",
        "como m\u{e1}ximo - 5 kg",
        "como m\u{ed}nimo - 5 kg",
        "un m\u{e1}ximo de - 5 kg",
    ] {
        check(&SPANISH_UNITS, &[(text, kilos)]);
    }
    for text in [
        "minstens - 5 kg",
        "ten minste - 5 kg",
        "minimaal - 5 kg",
        "hoogstens - 5 kg",
        "hooguit - 5 kg",
        "ten hoogste - 5 kg",
        "maximaal - 5 kg",
    ] {
        check(&DUTCH_UNITS, &[(text, kilos)]);
    }
    // The `min` after a number is its minutes, and a cue on the line
    // before compares nothing.
    for text in ["30 min - 5 kg", "up to\n- 5 kg of flour"] {
        assert_eq!(quantities(&ENGLISH_UNITS, text).last(), Some(&("5 kg".to_owned(), 5.0)), "{text}");
    }
}

/// Where a word opened a range on the line, the word that joins its
/// bounds keeps the spaced minus of the second one.
#[test]
fn the_second_bound_of_an_opened_range_keeps_the_spaced_minus() {
    let both: &[(&str, f64)] = &[("- 10 kg", -10.0), ("- 5 kg", -5.0)];
    check(
        &ENGLISH_UNITS,
        &[
            ("between - 10 kg and - 5 kg", both),
            ("from - 10 kg to - 5 kg", both),
            ("from - 10 kg through - 5 kg", both),
            ("between -10 kg and - 5 kg", &[("-10 kg", -10.0), ("- 5 kg", -5.0)]),
            ("from 2 kg to - 5 kg", &[("2 kg", 2.0), ("- 5 kg", -5.0)]),
        ],
    );
    check(&SPANISH_UNITS, &[("entre - 10 kg y - 5 kg", both), ("desde - 10 kg hasta - 5 kg", both)]);
    check(&DUTCH_UNITS, &[("tussen - 10 kg en - 5 kg", both), ("vanaf - 10 kg tot - 5 kg", both)]);
    // With no such word, or with it on another line, the dash lists or
    // separates as any other does.
    let neither: &[(&str, f64)] = &[("10 kg", 10.0), ("5 kg", 5.0)];
    check(
        &ENGLISH_UNITS,
        &[
            ("salt and - 5 kg", &[("5 kg", 5.0)]),
            ("- 10 kg to - 5 kg", neither),
            ("between\n- 10 kg and\n- 5 kg", neither),
            ("choose between\nsalt and - 5 kg", &[("5 kg", 5.0)]),
            ("from one shop a bag of the best fine sea salt and - 5 kg", &[("5 kg", 5.0)]),
            ("between 2 kg and 3 kg - 5 kg", &[("2 kg", 2.0), ("3 kg", 3.0), ("5 kg", 5.0)]),
        ],
    );
    check(&SPANISH_UNITS, &[("sal y - 5 kg", &[("5 kg", 5.0)])]);
    check(&DUTCH_UNITS, &[("zout en - 5 kg", &[("5 kg", 5.0)])]);
}
