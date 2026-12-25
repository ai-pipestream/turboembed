//! A price that opens the query with a space after its sign is read,
//! in English, Spanish and Dutch: `€ 1200 huur`, `€ 1200 alquiler`
//! and `$ 1200 rent` are 1200 EUR and 1200 USD, not the year 1200,
//! and `€ 100 korting`, `€ 25 cadeaubon` and `$ 100 shoes` read their
//! price instead of nothing. The tokenizer keeps no token for the
//! sign, so the money scan extends its window across the space to the
//! sign; a paragraph break keeps the sign outside. Glued signs
//! (`€1200`), signs inside the query (`huur € 1200`) and a bare
//! `€ 1200` keep the reading they have. Issue #4863, reference date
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
        .map(|f| match &f.payload {
            StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                (f.surface.clone(), f.comparison, *amount_f64, raw.currency.as_str().to_owned())
            }
            p => panic!("{query}: not money: {p:?}"),
        })
        .collect();
    (filters, plan.free_text)
}

fn price(a: &OnePassQueryAnalyzer, cases: &[(&str, &str, f64, &str, &str)]) {
    for &(query, surface, amount, currency, free) in cases {
        assert_eq!(
            money(a, query),
            (vec![(surface.to_owned(), QueryComparisonOp::Eq, amount, currency.to_owned())], free.to_owned()),
            "{query}"
        );
    }
}

#[test]
fn a_spaced_sign_opens_the_query_in_all_three_languages() {
    price(
        &analyzer("nl"),
        &[
            ("€ 1200 huur", "€ 1200", 1200.0, "EUR", "huur"),
            ("€ 100 korting", "€ 100", 100.0, "EUR", "korting"),
            ("€ 25 cadeaubon", "€ 25", 25.0, "EUR", "cadeaubon"),
            ("€ 100", "€ 100", 100.0, "EUR", ""),
            ("€ 1200", "€ 1200", 1200.0, "EUR", ""),
            ("$ 1200 huur", "$ 1200", 1200.0, "USD", "huur"),
        ],
    );
    price(
        &analyzer("es"),
        &[("€ 1200 alquiler", "€ 1200", 1200.0, "EUR", "alquiler"), ("€ 1200", "€ 1200", 1200.0, "EUR", "")],
    );
    price(
        &analyzer("en"),
        &[("$ 1200 rent", "$ 1200", 1200.0, "USD", "rent"), ("$ 100 shoes", "$ 100", 100.0, "USD", "shoes")],
    );
}

#[test]
fn glued_signs_and_signs_inside_the_query_keep_their_readings() {
    price(
        &analyzer("nl"),
        &[
            ("€1200 huur", "€1200", 1200.0, "EUR", "huur"),
            ("huur € 1200", "€ 1200", 1200.0, "EUR", "huur"),
            ("€\u{a0}1200 huur", "€\u{a0}1200", 1200.0, "EUR", "huur"),
        ],
    );
    // A maximum beside the price keeps its bound.
    assert_eq!(
        money(&analyzer("nl"), "max € 1200 huur"),
        (vec![("max € 1200".to_owned(), QueryComparisonOp::Lte, 1200.0, "EUR".to_owned())], "huur".to_owned()),
    );
    // A sign after a newline still joins the price.
    price(&analyzer("nl"), &[("€\n1200 huur", "€\n1200", 1200.0, "EUR", "huur")]);
}

#[test]
fn a_sign_across_a_paragraph_break_opens_nothing() {
    // The year 1200 keeps its reading when a blank line stands
    // between the sign and the number, and so does a bare sign-less
    // number.
    let plan = analyzer("nl").analyze("€\n\n1200 huur").unwrap();
    let mut kinds = plan.filters.iter();
    let first = kinds.next().unwrap();
    assert!(matches!(&first.payload, turbo_query::StructuredFilterPayload::Temporal(_)), "{:?}", plan.filters);
    assert_eq!(first.surface, "1200");
    assert!(kinds.next().is_none(), "{:?}", plan.filters);
    assert_eq!(plan.free_text, "huur");
    let plan = analyzer("nl").analyze("1200 huur").unwrap();
    assert!(
        matches!(&plan.filters[0].payload, turbo_query::StructuredFilterPayload::Temporal(_)),
        "{:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, "huur");
}
