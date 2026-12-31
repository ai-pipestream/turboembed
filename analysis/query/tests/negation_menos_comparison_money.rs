//! Spanish `menos de <money>` is a comparison (less than that
//! price), and `al menos <money>` a minimum: neither `menos` is a
//! sign, so neither may switch the grammar on and let its bare
//! count after money read the rooms, doors, stars or size after
//! the price as hundredths. The price stays exact and the count
//! stays in the free text, as on main. A `menos` that stands
//! before an amount it can sign (`menos €5`, `menos 5 euros`,
//! a subtraction) still signs it, and a named minor unit after
//! the price (`5 euros y 50 céntimos`) still compounds.
//! Reference date 2026-07-14.

use turbo_query::{
    Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

use QueryComparisonOp::{Eq, Gte, Lt, Lte};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The money filters of `query` as (surface, comparison, amount,
/// currency), with the free text. Other filters (a place) are
/// left out, as no row here turns on them.
fn money(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, f64, String)>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                Some((f.surface.clone(), f.comparison, *amount_f64, raw.currency.as_str().to_owned()))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

type Case<'a> = (&'a str, &'a [(&'a str, QueryComparisonOp, f64, &'a str)], &'a str);

fn rows(cases: &[Case<'_>]) {
    let analyzer = analyzer();
    for &(query, want, free) in cases {
        let want: Vec<(String, QueryComparisonOp, f64, String)> =
            want.iter().map(|&(s, op, v, c)| (s.to_owned(), op, v, c.to_owned())).collect();
        assert_eq!(money(&analyzer, query), (want, free.to_owned()), "{query}");
    }
}

/// The money readings of `query` through the profile API as
/// (surface, decimal text), with the free text.
fn profile_money(query: &str) -> (Vec<(String, String)>, String) {
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .filters
        .iter()
        .filter_map(|f| match &f.kind {
            FilterKind::Money(m) => Some((f.surface.clone(), m.decimal_text.clone())),
            _ => None,
        })
        .collect();
    (rows, analysis.free_text)
}

/// Every row of the round-6 BLOCK: `menos de` and `al menos`
/// hold a plain price, and the count after it is no hundredths.
#[test]
fn menos_de_money_keeps_the_count_after_it_a_count() {
    rows(&[
        (
            "piso menos de 200000 euros con 3 habitaciones",
            &[("menos de 200000 euros", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso menos de 800 euros 2 habitaciones madrid",
            &[("menos de 800 euros", Lt, 800.0, "EUR")],
            "piso 2 habitaciones",
        ),
        (
            "casa menos de 300000 euros con cuatro dormitorios",
            &[("menos de 300000 euros", Lt, 300000.0, "EUR")],
            "casa cuatro dormitorios",
        ),
        ("coche menos de 10000 euros 5 puertas", &[("menos de 10000 euros", Lt, 10000.0, "EUR")], "coche 5 puertas"),
        ("coche menos de 10000 euros y 5 puertas", &[("menos de 10000 euros", Lt, 10000.0, "EUR")], "coche 5 puertas"),
        ("hotel menos de 100€ 3 estrellas", &[("menos de 100€", Lt, 100.0, "EUR")], "hotel 3 estrellas"),
        ("hotel menos de €100 3 estrellas", &[("menos de €100", Lt, 100.0, "EUR")], "hotel 3 estrellas"),
        ("zapatos menos de 50 euros 42", &[("menos de 50 euros", Lt, 50.0, "EUR")], "zapatos 42"),
        ("vino menos de 10 euros 90 puntos", &[("menos de 10 euros", Lt, 10.0, "EUR")], "vino 90 puntos"),
        ("vuelo menos de 200 euros 2 adultos", &[("menos de 200 euros", Lt, 200.0, "EUR")], "vuelo 2 adultos"),
        ("piso al menos 900 euros con 2 baños", &[("al menos 900 euros", Gte, 900.0, "EUR")], "piso 2 baños"),
    ]);
    assert_eq!(
        profile_money("piso menos de 200000 euros con 3 habitaciones"),
        (vec![("200000 euros".to_owned(), "200000".to_owned())], "piso menos 3 habitaciones".to_owned())
    );
    assert_eq!(
        profile_money("hotel menos de €100 3 estrellas"),
        (vec![("€100".to_owned(), "100".to_owned())], "hotel menos 3 estrellas".to_owned())
    );
    assert_eq!(
        profile_money("piso al menos 900 euros con 2 baños"),
        (vec![("900 euros".to_owned(), "900".to_owned())], "piso menos 2 baños".to_owned())
    );
}

/// The same comparison in its other spellings: a code or a
/// symbol for the currency, a spelled count after the price,
/// `menos que`, `menos del`, and capitals. A price spelled
/// wholly in words under `menos de` keeps the reading main
/// gives it (no money filter), never a price with hundredths.
#[test]
fn menos_de_money_in_its_other_spellings_keeps_the_count() {
    rows(&[
        (
            "piso menos de 200000 EUR con 3 habitaciones",
            &[("menos de 200000 EUR", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso menos de EUR 200000 con 3 habitaciones",
            &[("menos de EUR 200000", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        ("hotel menos de $100 3 estrellas", &[("menos de $100", Lt, 100.0, "USD")], "hotel 3 estrellas"),
        (
            "piso menos de 200.000 euros con 3 habitaciones",
            &[("menos de 200.000 euros", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso menos de 200000€ con 3 habitaciones",
            &[("menos de 200000€", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso menos de 200000 euros con tres habitaciones",
            &[("menos de 200000 euros", Lt, 200000.0, "EUR")],
            "piso tres habitaciones",
        ),
        (
            "piso menos que 200000 euros con 3 habitaciones",
            &[("menos que 200000 euros", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        ("menos del 50 euros 3", &[("menos del 50 euros", Lt, 50.0, "EUR")], "3"),
        (
            "MENOS DE 200000 EUROS CON 3 HABITACIONES",
            &[("MENOS DE 200000 EUROS", Lt, 200000.0, "EUR")],
            "3 HABITACIONES",
        ),
        (
            "piso Menos de 200000 euros con 3 habitaciones",
            &[("Menos de 200000 euros", Lt, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso menos de doscientos mil euros con 3 habitaciones",
            &[],
            "piso menos doscientos mil euros 3 habitaciones",
        ),
        ("piso menos de mil euros con 3 habitaciones", &[], "piso menos mil euros 3 habitaciones"),
        ("menos de 5 euros 50", &[("menos de 5 euros", Lt, 5.0, "EUR")], "50"),
    ]);
}

/// The other words that hold a `menos` that is no sign (a
/// minimum, `about`, an ordinary `menos` elsewhere in the
/// query, a trailing `menos`) switch no grammar on either,
/// while the other comparison heads keep the reading they
/// already have at this head and on main.
#[test]
fn a_menos_that_signs_nothing_switches_no_grammar_on() {
    rows(&[
        ("no menos de 900 euros con 2 baños", &[("no menos de 900 euros", Gte, 900.0, "EUR")], "2 baños"),
        ("cuanto menos 900 euros con 2 baños", &[("900 euros", Eq, 900.0, "EUR")], "cuanto menos 2 baños"),
        ("lo menos 200 euros 2 adultos", &[("200 euros", Eq, 200.0, "EUR")], "menos 2 adultos"),
        ("ni menos 200 euros 2 adultos", &[("200 euros", Eq, 200.0, "EUR")], "menos 2 adultos"),
        ("más o menos 200 euros 2 adultos", &[("más o menos 200 euros", Eq, 200.0, "EUR")], "2 adultos"),
        ("precio más menos 200 euros 2 adultos", &[("200 euros", Eq, 200.0, "EUR")], "precio menos 2 adultos"),
        ("precio mas menos 200 euros 2 adultos", &[("200 euros", Eq, 200.0, "EUR")], "precio mas menos 2 adultos"),
        ("precio más y menos 200 euros 2 adultos", &[("200 euros", Eq, 200.0, "EUR")], "precio menos 2 adultos"),
        (
            "quiero menos ruido piso 200000 euros con 3 habitaciones",
            &[("200000 euros", Eq, 200000.0, "EUR")],
            "quiero menos ruido piso 3 habitaciones",
        ),
        (
            "piso 200000 euros con 3 habitaciones menos",
            &[("200000 euros", Eq, 200000.0, "EUR")],
            "piso 3 habitaciones menos",
        ),
        (
            "piso hasta 200000 euros con 3 habitaciones",
            &[("hasta 200000 euros", Lte, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
        (
            "piso como máximo 200000 euros con 3 habitaciones",
            &[("como máximo 200000 euros", Lte, 200000.0, "EUR")],
            "piso 3 habitaciones",
        ),
    ]);
}

/// Controls: a `menos` before an amount it can sign still
/// signs it (symbol, word, code and spelled spellings, and a
/// subtraction), a named minor unit still compounds under a
/// comparison and under a sign, and a paragraph break before
/// `menos` still ends the context of the word before it.
#[test]
fn signed_menos_money_and_named_cents_still_read_whole() {
    rows(&[
        ("menos €5", &[("menos €5", Eq, -5.0, "EUR")], ""),
        ("menos 5 euros", &[("menos 5 euros", Eq, -5.0, "EUR")], ""),
        ("menos €5 y medio", &[("menos €5 y medio", Eq, -5.5, "EUR")], ""),
        ("menos €5 y 50 centimos", &[("menos €5 y 50 centimos", Eq, -5.5, "EUR")], ""),
        ("menos EUR 5", &[("menos EUR 5", Eq, -5.0, "EUR")], ""),
        ("menos cinco euros", &[("menos cinco euros", Eq, -5.0, "EUR")], ""),
        ("menos un euro", &[("menos un euro", Eq, -1.0, "EUR")], ""),
        ("100 euros menos 20 euros", &[("100 euros", Eq, 100.0, "EUR"), ("menos 20 euros", Eq, -20.0, "EUR")], ""),
        ("menos de 5 euros y 50 céntimos", &[("menos de 5 euros y 50 céntimos", Lt, 5.5, "EUR")], ""),
        ("5 euros y 50 céntimos", &[("5 euros y 50 céntimos", Eq, 5.5, "EUR")], ""),
        ("al menos 5 euros y 50 céntimos", &[("al menos 5 euros y 50 céntimos", Gte, 5.5, "EUR")], ""),
        (
            "menos de 100 euros con 50 céntimos 3 estrellas",
            &[("menos de 100 euros con 50 céntimos", Lt, 100.5, "EUR")],
            "3 estrellas",
        ),
        ("más\n\nmenos €5", &[("menos €5", Eq, -5.0, "EUR")], ""),
    ]);
    assert_eq!(
        profile_money("menos €5 y medio"),
        (vec![("menos €5 y medio".to_owned(), "-5.5".to_owned())], String::new())
    );
    assert_eq!(
        profile_money("menos de 5 euros y 50 céntimos"),
        (vec![("5 euros y 50 céntimos".to_owned(), "5.5".to_owned())], "menos".to_owned())
    );
}
