//! A bare count after a Spanish or Dutch price is hundredths only
//! where it ends its clause, as English reads it: at the end of the
//! text, before punctuation, or before a short list of words. Whatever
//! word switched the grammar on (`por`, `menos de`, the currency word
//! itself, Dutch `per`, `uur` or `negatief`), `200000 euros con 3
//! habitaciones` keeps its `3 habitaciones` and `900 euro 2
//! slaapkamers` keeps its `2 slaapkamers`; the count is no longer read
//! as cents and the price stays whole. Issue #4863, reference date
//! 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The money filters of `query` as (surface, comparison, amount,
/// currency), with the free text.
fn money(a: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, f64, String)>, String) {
    let plan = a.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                Some((f.surface.clone(), f.comparison, *amount_f64, raw.currency.as_str().to_owned()))
            }
            _ => None,
        })
        .collect();
    (filters, plan.free_text)
}

fn whole(a: &OnePassQueryAnalyzer, cases: &[(&str, &str, QueryComparisonOp, f64, &str, &str)]) {
    for &(query, surface, op, amount, currency, free) in cases {
        assert_eq!(
            money(a, query),
            (vec![(surface.to_owned(), op, amount, currency.to_owned())], free.to_owned()),
            "{query}"
        );
    }
}

#[test]
fn spanish_counts_after_a_price_stay_counts() {
    let es = analyzer("es");
    whole(
        &es,
        &[
            (
                "piso por menos de 200000 euros con 3 habitaciones",
                "menos de 200000 euros",
                QueryComparisonOp::Lt,
                200000.0,
                "EUR",
                "piso 3 habitaciones",
            ),
            (
                "coche por 10000 euros 5 puertas",
                "10000 euros",
                QueryComparisonOp::Eq,
                10000.0,
                "EUR",
                "coche 5 puertas",
            ),
            ("hotel por 100 euros 3 estrellas", "100 euros", QueryComparisonOp::Eq, 100.0, "EUR", "hotel 3 estrellas"),
            // The currency word itself switches the grammar on.
            (
                "hotel menos de 100 dolares 3 estrellas",
                "menos de 100 dolares",
                QueryComparisonOp::Lt,
                100.0,
                "USD",
                "hotel 3 estrellas",
            ),
            (
                "hotel menos de 100 euros 3 estrellas por noche",
                "menos de 100 euros",
                QueryComparisonOp::Lt,
                100.0,
                "EUR",
                "hotel 3 estrellas noche",
            ),
            (
                "por lo menos 200 euros 2 adultos",
                "por lo menos 200 euros",
                QueryComparisonOp::Gte,
                200.0,
                "EUR",
                "2 adultos",
            ),
            ("más/menos 200 euros 2 adultos", "200 euros", QueryComparisonOp::Eq, 200.0, "EUR", "menos 2 adultos"),
            (
                "tren a las siete menos cinco 40 euros 2 adultos",
                "40 euros",
                QueryComparisonOp::Eq,
                40.0,
                "EUR",
                "tren 2 adultos",
            ),
            (
                "congelador menos 18 grados 300 euros 3 cajones",
                "300 euros",
                QueryComparisonOp::Eq,
                300.0,
                "EUR",
                "congelador 3 cajones",
            ),
            (
                "piso a menos 10 minutos del metro 900 euros 2 habitaciones",
                "900 euros",
                QueryComparisonOp::Eq,
                900.0,
                "EUR",
                "piso menos metro 2 habitaciones",
            ),
        ],
    );
}

#[test]
fn dutch_counts_after_a_price_stay_counts() {
    let nl = analyzer("nl");
    whole(
        &nl,
        &[
            (
                "huurwoning per direct 900 euro 2 slaapkamers",
                "900 euro",
                QueryComparisonOp::Eq,
                900.0,
                "EUR",
                "huurwoning per direct 2 slaapkamers",
            ),
            (
                "auto 5000 euro 5 deurs per direct",
                "5000 euro",
                QueryComparisonOp::Eq,
                5000.0,
                "EUR",
                "auto 5 deurs per direct",
            ),
            (
                "restaurant 30 euro 4 gangen per persoon",
                "30 euro",
                QueryComparisonOp::Eq,
                30.0,
                "EUR",
                "restaurant 4 gangen per persoon",
            ),
            (
                "hotel 100 euro 3 sterren 24 uur receptie",
                "100 euro",
                QueryComparisonOp::Eq,
                100.0,
                "EUR",
                "hotel 3 sterren receptie",
            ),
            (
                "private lease negatief bkr max 200 euro 5 deurs",
                "max 200 euro",
                QueryComparisonOp::Lte,
                200.0,
                "EUR",
                "private lease negatief bkr 5 deurs",
            ),
            (
                "huurwoning negatief bkr 900 euro 2 slaapkamers",
                "900 euro",
                QueryComparisonOp::Eq,
                900.0,
                "EUR",
                "huurwoning negatief bkr 2 slaapkamers",
            ),
        ],
    );
}

/// The controls: every reading that must not move.
#[test]
fn controls_keep_their_readings() {
    let es = analyzer("es");
    whole(
        &es,
        &[
            // A count that ends its clause is still hundredths.
            ("zapatos por 50 euros 42", "50 euros 42", QueryComparisonOp::Eq, 50.42, "EUR", "zapatos"),
            // `42` can be cents or a size; this reading stands.
            ("100 euros con 50 céntimos", "100 euros con 50 céntimos", QueryComparisonOp::Eq, 100.5, "EUR", ""),
        ],
    );
    // A bare count before a unit word or with no trigger keeps the
    // reading it has on main.
    assert_eq!(
        money(&es, "100 euros con 50"),
        (vec![("100 euros".to_owned(), QueryComparisonOp::Eq, 100.0, "EUR".to_owned())], "50".to_owned()),
    );
    assert_eq!(
        money(&es, "5 euros 50 la noche"),
        (vec![("5 euros".to_owned(), QueryComparisonOp::Eq, 5.0, "EUR".to_owned())], "50 noche".to_owned()),
    );
    let nl = analyzer("nl");
    whole(&nl, &[("5 euro 50 per stuk", "5 euro 50", QueryComparisonOp::Eq, 5.5, "EUR", "per stuk")]);
    // No trigger word: the grammar stays off and the bare count keeps
    // the reading it has on main, as `5 euros 50 la noche` does above.
    assert_eq!(
        money(&nl, "5 euro 50"),
        (vec![("5 euro".to_owned(), QueryComparisonOp::Eq, 5.0, "EUR".to_owned())], "50".to_owned()),
    );
}
