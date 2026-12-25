//! The bare-cents condition of the Spanish and Dutch money rules
//! mirrors the English one: a bare count after whole money is
//! hundredths only where it ends its clause, at the end of the text,
//! before punctuation other than a currency sign, or before a short
//! list of words. A count before another noun stays a count whatever
//! word switched the grammar on (#4863).

use turbo_grammar::{DUTCH_UNITS, Output, Parser, SPANISH_UNITS, Value};

fn quantities(grammar: &'static dyn turbo_grammar::Grammar, text: &str) -> Vec<(String, f64, String)> {
    let mut parser = Parser::new(grammar);
    parser.parse(text);
    let mut got = Vec::new();
    parser.select(text, Output::Quantity, &mut got);
    got.iter()
        .filter_map(|m| match m.value {
            Value::Quantity(q) => {
                Some((text[m.start as usize..m.end as usize].to_owned(), q.value().to_f64(), q.unit().to_string()))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn spanish_bare_counts_before_a_noun_stay_counts() {
    let es: &'static dyn turbo_grammar::Grammar = &SPANISH_UNITS;
    for (text, surface, whole) in [
        ("200000 euros con 3 habitaciones", "200000 euros", 200000.0),
        ("10000 euros 5 puertas", "10000 euros", 10000.0),
        ("100 euros 3 estrellas", "100 euros", 100.0),
        ("100 dolares 3 estrellas", "100 dolares", 100.0),
        ("hotel menos de 100 euros 3 estrellas por noche", "100 euros", 100.0),
        ("por lo menos 200 euros 2 adultos", "200 euros", 200.0),
        ("piso a menos 10 minutos del metro 900 euros 2 habitaciones", "900 euros", 900.0),
    ] {
        let unit = if surface.contains("dolares") { "Dollar" } else { "Euro" };
        assert_eq!(quantities(es, text), [(surface.to_owned(), whole, unit.to_owned())], "{text}");
    }
    // A temperature beside the money keeps its own reading.
    assert_eq!(
        quantities(es, "congelador menos 18 grados 300 euros 3 cajones"),
        [
            ("menos 18 grados".to_owned(), -18.0, "Degree".to_owned()),
            ("300 euros".to_owned(), 300.0, "Euro".to_owned()),
        ]
    );
}

#[test]
fn dutch_bare_counts_before_a_noun_stay_counts() {
    let nl: &'static dyn turbo_grammar::Grammar = &DUTCH_UNITS;
    for (text, surface, whole) in [
        ("huurwoning per direct 900 euro 2 slaapkamers", "900 euro", 900.0),
        ("auto 5000 euro 5 deurs per direct", "5000 euro", 5000.0),
        ("restaurant 30 euro 4 gangen per persoon", "30 euro", 30.0),
        ("hotel 100 euro 3 sterren 24 uur receptie", "100 euro", 100.0),
        ("private lease negatief bkr max 200 euro 5 deurs", "200 euro", 200.0),
        ("huurwoning negatief bkr 900 euro 2 slaapkamers", "900 euro", 900.0),
    ] {
        assert_eq!(quantities(nl, text), [(surface.to_owned(), whole, "Euro".to_owned())], "{text}");
    }
}

#[test]
fn bare_counts_ending_their_clause_stay_hundredths() {
    let es: &'static dyn turbo_grammar::Grammar = &SPANISH_UNITS;
    assert_eq!(quantities(es, "100 euros con 50"), [("100 euros con 50".to_owned(), 100.5, "Euro".to_owned())]);
    assert_eq!(quantities(es, "zapatos por 50 euros 42"), [("50 euros 42".to_owned(), 50.42, "Euro".to_owned())]);
    assert_eq!(quantities(es, "5 euros 50 la noche"), [("5 euros 50".to_owned(), 5.5, "Euro".to_owned())]);
    // The half-led dozen keeps its reading, and a named minor unit too.
    assert_eq!(quantities(es, "5 euros y media docena"), [("5 euros".to_owned(), 5.0, "Euro".to_owned())]);
    assert_eq!(
        quantities(es, "100 euros con 50 céntimos"),
        [("100 euros con 50 céntimos".to_owned(), 100.5, "Euro".to_owned())]
    );
    let nl: &'static dyn turbo_grammar::Grammar = &DUTCH_UNITS;
    assert_eq!(quantities(nl, "5 euro 50 per stuk"), [("5 euro 50".to_owned(), 5.5, "Euro".to_owned())]);
    assert_eq!(quantities(nl, "5 euro 50"), [("5 euro 50".to_owned(), 5.5, "Euro".to_owned())]);
    assert_eq!(quantities(nl, "5 euro en 50 cent"), [("5 euro en 50 cent".to_owned(), 5.5, "Euro".to_owned())]);
}
