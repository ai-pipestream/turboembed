use turbo_grammar::unit::{Length, Temperature};
use turbo_grammar::{Output, Parser, SPANISH_UNITS, Unit, Value};

#[test]
fn spanish_units_keep_source_spans_and_values() {
    let text = "📏 Son veintidós kilómetros y 37ºC.";
    let mut parser = Parser::new(&SPANISH_UNITS);
    parser.parse(text);
    let mut got = Vec::new();
    parser.select(text, Output::Quantity, &mut got);
    let got: Vec<_> = got
        .iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => Some((&text[m.start as usize..m.end as usize], q.value().to_f64(), q.unit())),
            _ => None,
        })
        .collect();
    assert_eq!(
        got,
        [
            ("veintidós kilómetros", 22.0, Unit::Length(Length::Kilometer)),
            ("37ºC", 37.0, Unit::Temperature(Temperature::Celsius))
        ]
    );
}

#[test]
fn spanish_pipeline_writes_money_and_quantities() {
    use turbo_analysis::{Analyzer, Document, Ix, Layer, OffsetTable};
    use turbo_grammar::annotator::{GRAMMAR_MONEY, GRAMMAR_PERCENTS, GrammarAnnotator};
    let text = "🛒 Cuesta trece euros y cuarenta y cinco céntimos; 10 Mb/s y 20 dólares por hora.";
    let analyzer = Analyzer::builder().step(GrammarAnnotator::spanish().bound()).build().unwrap();
    let mut docs = [Document::new(text)];
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    let money = docs[0].get_key(&GRAMMAR_MONEY).unwrap();
    let quantities = docs[0].get_key(&GRAMMAR_PERCENTS).unwrap();
    money.check().unwrap();
    quantities.check().unwrap();
    assert_eq!(money.len(), 2);
    assert_eq!(money.amount(Ix::new(0)).to_plain_string(), "13.45");
    assert_eq!(money.get(Ix::new(0)).currency.as_str(), "EUR");
    assert_eq!(money.amount(Ix::new(1)).to_plain_string(), "20");
    assert_eq!(money.get(Ix::new(1)).currency.as_str(), "USD");
    assert_eq!(&text[money.get(Ix::new(1)).span.range()], "20 dólares por hora");
    assert_eq!(quantities.len(), 1);
    assert_eq!(quantities.unit(Ix::new(0)), "Mbit/s");
    let offsets = OffsetTable::build(text);
    for span in money.spans.iter().map(|(_, s)| s).chain(quantities.spans.iter().map(|(_, s)| s)) {
        for byte in [span.start, span.end] {
            assert_eq!(offsets.from_utf16(text, offsets.to_utf16(text, byte)).unwrap(), byte);
            assert_eq!(offsets.from_code_point(text, offsets.to_code_point(text, byte)).unwrap(), byte);
        }
    }
}

fn quantities(text: &str) -> Vec<(String, f64, String)> {
    let mut parser = Parser::new(&SPANISH_UNITS);
    parser.parse(text);
    let mut got = Vec::new();
    parser.select(text, Output::Quantity, &mut got);
    got.into_iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => {
                Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64(), q.unit().symbol()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn spanish_compounds_rates_and_word_senses() {
    for (text, value, unit) in [
        ("6 pies y 3 pulgadas", 6.25, "ft"),
        ("5 libras y 8 onzas", 5.5, "lb"),
        ("2,5 kilómetros por hora", 2.5, "km/h"),
        ("3 metros cuadrados", 3.0, "m²"),
        ("3 toneladas", 3.0, "t"),
        ("3 metros cúbicos", 3.0, "m³"),
        ("10 MB/s", 10.0, "MB/s"),
        ("10 Mb/s", 10.0, "Mbit/s"),
        ("25 euros con 50", 25.5, "EUR"),
        ("-5 grados Celsius", -5.0, "°C"),
        ("media vuelta", 0.5, "tr"),
    ] {
        assert_eq!(quantities(text), [(text.into(), value, unit.into())], "{text}");
    }
    assert_eq!(quantities("girar 45 grados"), [("45 grados".into(), 45.0, "°".into())]);
    assert_eq!(quantities("la temperatura es 45 grados"), [("45 grados".into(), 45.0, "deg".into())]);
}

#[test]
fn spanish_refuses_cross_currency_compounds_and_false_temperature_marks() {
    for text in [
        "3 euros con 40 peniques",
        "3 libras con 40 centavos",
        "3 euros 100",
        "3 euros 5 personas",
        "5 metros por 0 segundos",
        "-5 años",
        "37oc",
        "37 o C",
    ] {
        assert!(!quantities(text).iter().any(|(span, _, _)| span == text), "{text}");
    }
    for text in ["3º", "3.º", "8 o 9", "37oc", "oc", "of", "ok"] {
        assert!(quantities(text).is_empty(), "{text}");
    }
}

#[test]
fn unicode_whitespace_and_decomposed_accents_keep_exact_spans() {
    for separator in [" ", "\u{a0}", "\u{202f}", "\u{3000}", "\t"] {
        let text = format!("📏 veintido\u{301}s{separator}kilo\u{301}metros");
        let values = quantities(&text);
        assert_eq!(values, [(text[5..].into(), 22.0, "km".into())]);
    }
}

#[test]
fn unrelated_counts_and_glued_signs_are_not_currency_hundredths() {
    for text in ["3 euros 5 kilómetros", "3 euros 5 EUR", "3 USD50", "5 $10"] {
        assert!(!quantities(text).iter().any(|(span, _, _)| span == text), "{text}");
    }
    assert_eq!(
        quantities("3 euros 5 kilómetros"),
        [("3 euros".into(), 3.0, "EUR".into()), ("5 kilómetros".into(), 5.0, "km".into())]
    );
    assert_eq!(
        quantities("3 euros 5 EUR"),
        [("3 euros".into(), 3.0, "EUR".into()), ("5 EUR".into(), 5.0, "EUR".into())]
    );
    assert_eq!(quantities("3 USD50"), [("USD50".into(), 50.0, "USD".into())]);
    assert_eq!(quantities("5 $10"), [("$10".into(), 10.0, "dollar".into())]);
}

#[test]
fn currency_nouns_do_not_consume_following_articles() {
    for text in ["euros un ejemplo", "florines una moneda", "dólares un recuerdo"] {
        assert!(quantities(text).is_empty(), "{text}: {:?}", quantities(text));
    }
}

#[test]
fn spanish_pipeline_preserves_money_rate_denominators_and_unicode_offsets() {
    use turbo_analysis::{Analyzer, Document, Ix, Layer, OffsetTable};
    use turbo_grammar::annotator::{GRAMMAR_MONEY, GrammarAnnotator};

    let text = "💶 5 dólares por hora, 5 dólares por día y 5 dólares.";
    let analyzer = Analyzer::builder().step(GrammarAnnotator::spanish().bound()).build().unwrap();
    let mut docs = [Document::new(text)];
    assert!(analyzer.run(&mut docs).iter().all(Result::is_ok));
    let money = docs[0].get_key(&GRAMMAR_MONEY).unwrap();
    money.check().unwrap();
    let got: Vec<(&str, &str, String, Option<&str>)> = (0..money.len())
        .map(|i| {
            let ix = Ix::new(i as u32);
            let m = money.get(ix);
            (&text[m.span.range()], money.currency[i].as_str(), money.amount(ix).to_plain_string(), money.per(ix))
        })
        .collect();
    assert_eq!(
        got,
        [
            ("5 dólares por hora", "USD", "5".to_string(), Some("h")),
            ("5 dólares por día", "USD", "5".to_string(), Some("d")),
            ("5 dólares", "USD", "5".to_string(), None),
        ]
    );
    let offsets = OffsetTable::build(text);
    for (_, span) in money.spans.iter() {
        for byte in [span.start, span.end] {
            assert_eq!(offsets.from_utf16(text, offsets.to_utf16(text, byte)).unwrap(), byte);
            assert_eq!(offsets.from_code_point(text, offsets.to_code_point(text, byte)).unwrap(), byte);
        }
    }
}

#[test]
fn spanish_half_led_counts_are_no_hundredths() {
    assert_eq!(quantities("5 euros y 6"), [("5 euros y 6".into(), 5.06, "EUR".into())]);
    assert_eq!(quantities("5 euros y seis"), [("5 euros y seis".into(), 5.06, "EUR".into())]);
    assert_eq!(quantities("5 euros y media docena"), [("5 euros".into(), 5.0, "EUR".into())]);
    assert_eq!(quantities("5 euros y media docena de huevos"), [("5 euros".into(), 5.0, "EUR".into())]);
    assert_eq!(quantities("5 euros y medio"), [("5 euros y medio".into(), 5.5, "EUR".into())]);
}

#[test]
fn spanish_halved_libras_keep_mass_disambiguation_and_o_does_not_drop_half() {
    assert_eq!(quantities("5 libras y media de harina"), [("5 libras".into(), 5.0, "lb".into())]);
    assert_eq!(quantities("5 libras y media"), [("5 libras".into(), 5.0, "lb".into())]);
    assert_eq!(quantities("precio 5 libras y media"), [("5 libras y media".into(), 5.5, "pound".into())]);
    assert_eq!(
        quantities("5 euros y medio o 6 euros"),
        [("5 euros y medio".into(), 5.5, "EUR".into()), ("6 euros".into(), 6.0, "EUR".into())]
    );
    assert_eq!(quantities("5 euros y medio o más"), [("5 euros y medio".into(), 5.5, "EUR".into())]);
    assert_eq!(quantities("5 euros y medio son suficientes"), [("5 euros y medio".into(), 5.5, "EUR".into())]);
}

#[test]
fn spanish_money_and_a_half_leaves_a_half_percent() {
    assert_eq!(quantities("5 euros y medio"), [("5 euros y medio".into(), 5.5, "EUR".into())]);
    for text in ["5 euros y medio por ciento", "5 euros y medio por cien", "5 euros y medio %"] {
        assert_eq!(quantities(text), [("5 euros".into(), 5.0, "EUR".into())], "{text}");
    }
    // `por cien` before a unit counts that unit, a price per hundred
    // grams, so the half is the money's.
    assert_eq!(
        quantities("5 euros y medio por cien gramos"),
        [("5 euros y medio".into(), 5.5, "EUR".into()), ("cien gramos".into(), 100.0, "g".into())]
    );
    // So does a currency, percent or per mille sign after `por cien` in
    // one paragraph; past a paragraph break `por cien` is a percent.
    for (text, want) in [
        ("5 euros y medio por cien \u{20ac}", 5.5),
        ("5 euros y medio por cien\u{20ac}", 5.5),
        ("5 euros y medio por cien $", 5.5),
        ("5 euros y medio por cien %", 5.5),
        ("5 euros y medio por cien \u{2030}", 5.5),
        ("5 euros y medio por cien\n\n\u{20ac}", 5.0),
    ] {
        let got = quantities(text);
        assert_eq!(got.first().map(|g| (g.1, g.2.as_str())), Some((want, "EUR")), "{text}: {got:?}");
    }
}

#[test]
fn spanish_money_and_a_half_leaves_a_half_after_a_dash() {
    for text in
        ["5 euros y medio-litro", "5 euros y medio - kilo", "5 euros y medio\u{2014}hora", "5 euros y medio\n-kilo"]
    {
        let got = quantities(text);
        assert_eq!(got.first(), Some(&("5 euros".into(), 5.0, "EUR".into())), "{text}: {got:?}");
    }
    // A dash past a paragraph break, or with no word after it, is not the
    // half's.
    for text in
        ["5 euros y medio\n\n- kilo", "5 euros y medio -\n\nkilo", "5 euros y medio -- gracias", "5 euros y medio-"]
    {
        let got = quantities(text);
        assert_eq!(got.first(), Some(&("5 euros y medio".into(), 5.5, "EUR".into())), "{text}: {got:?}");
    }
}

#[test]
fn spanish_money_and_a_half_leaves_a_half_before_a_sign() {
    for (text, half) in [
        ("5 euros y medio $", ("medio $", "dollar")),
        ("5 euros y medio£", ("medio£", "pound")),
        ("50 € y medio $", ("medio $", "dollar")),
        // A spaced digit after the sign is no amount of the sign.
        ("5 euros y medio $ 3", ("medio $", "dollar")),
    ] {
        let money = if text.starts_with("50") { ("50 €", 50.0) } else { ("5 euros", 5.0) };
        let want = [(money.0.into(), money.1, "EUR".into()), (half.0.into(), 0.5, half.1.into())];
        assert_eq!(quantities(text), want, "{text}");
    }
    assert_eq!(quantities("5 euros y medio \u{2030}"), [("5 euros".into(), 5.0, "EUR".into())]);
    // A digit glued to the sign starts the next amount, and a sign past a
    // paragraph break is not the half's.
    assert_eq!(
        quantities("5 euros y medio $3"),
        [("5 euros y medio".into(), 5.5, "EUR".into()), ("$3".into(), 3.0, "dollar".into())]
    );
    assert_eq!(quantities("5 euros y medio\n\n$"), [("5 euros y medio".into(), 5.5, "EUR".into())]);
}

#[test]
fn spanish_money_and_a_half_leaves_a_half_before_a_noun_it_heads() {
    for (text, money) in [
        ("5 euros y medio ambiente", ("5 euros", 5.0)),
        ("cinco euros y medio ambiente", ("cinco euros", 5.0)),
        ("5 euros y medio Ambiente laboral", ("5 euros", 5.0)),
        ("5 euros y medio\nambiente", ("5 euros", 5.0)),
        ("80 euros y media pensión", ("80 euros", 80.0)),
        ("80 euros y media PENSION", ("80 euros", 80.0)),
        ("5 euros y medio plazo", ("5 euros", 5.0)),
    ] {
        assert_eq!(quantities(text), [(money.0.into(), money.1, "EUR".into())], "{text}");
    }
    // Past a comma or a paragraph break, before a word it heads no phrase
    // with, or before a plural the half stays the money's.
    for text in [
        "5 euros y medio, ambiente",
        "5 euros y medio\n\nambiente",
        "5 euros y medio de propina",
        "5 euros y medio ambientes",
    ] {
        assert_eq!(quantities(text), [("5 euros y medio".into(), 5.5, "EUR".into())], "{text}");
    }
}

#[test]
fn spanish_money_and_a_half_reads_no_end_of_a_count_after_a_minus_sign() {
    let got = quantities("cien \u{2212} 5 euros y medio");
    assert!(got.iter().all(|(_, v, _)| v.fract() == 0.0), "{got:?}");
}

#[test]
fn spanish_money_and_a_half_not_across_a_web_address() {
    for text in [
        "5 euros https://example.com y medio",
        "5 euros y https://example.com medio",
        "5 euros www.example.com y medio",
    ] {
        assert_eq!(quantities(text), [("5 euros".into(), 5.0, "EUR".into())], "{text}");
    }
}
