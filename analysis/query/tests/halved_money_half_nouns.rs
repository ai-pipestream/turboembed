//! A Spanish half right before a noun it heads in the same paragraph is
//! the noun's, not the money's: `5 euros y medio ambiente` is 5 euros and
//! the whole `medio ambiente` (the environment) in the free text, and `80
//! euros y media pensión` is 80 euros and half board. Before any other
//! word, past a comma or past a paragraph break the half stays the
//! money's (`5 euros y medio de propina` is 5.5 euros).

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter of `query` as its surface and, for money or a quantity,
/// its decimal and currency or unit, with the free text left over.
type Read = (Vec<(String, Option<(String, String)>)>, String);

fn read(analyzer: &OnePassQueryAnalyzer, query: &str) -> Read {
    let plan = analyzer.analyze(query).unwrap();
    let filters = plan
        .filters
        .iter()
        .map(|filter| {
            let amount = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.currency.as_str().to_owned()))
                }
                StructuredFilterPayload::Quantity { raw, .. } => Some((raw.decimal_text.clone(), raw.unit.clone())),
                _ => None,
            };
            (filter.surface.clone(), amount)
        })
        .collect();
    (filters, plan.free_text)
}

fn money(surface: &str, decimal: &str, code: &str) -> (String, Option<(String, String)>) {
    (surface.to_owned(), Some((decimal.to_owned(), code.to_owned())))
}

#[test]
fn a_spanish_half_before_a_noun_it_heads_is_the_nouns() {
    let es = analyzer("es");
    let mut failures = Vec::new();
    for (query, amount, free) in [
        ("5 euros y medio ambiente", money("5 euros", "5", "EUR"), "medio ambiente"),
        ("cinco euros y medio ambiente", money("cinco euros", "5", "EUR"), "medio ambiente"),
        ("cinco dólares y medio ambiente", money("cinco dólares", "5", "USD"), "medio ambiente"),
        ("5 euros y medio Ambiente", money("5 euros", "5", "EUR"), "medio Ambiente"),
        ("5 euros y media ambiente", money("5 euros", "5", "EUR"), "media ambiente"),
        ("5 euros y medio\nambiente", money("5 euros", "5", "EUR"), "medio ambiente"),
        ("5 euros y medio ambiente laboral", money("5 euros", "5", "EUR"), "medio ambiente laboral"),
        ("€5 y medio ambiente", money("€5", "5", "EUR"), "medio ambiente"),
        ("80 euros y media pensión", money("80 euros", "80", "EUR"), "media pensión"),
        ("80 euros y media pension", money("80 euros", "80", "EUR"), "media pension"),
        ("900 euros y media jornada", money("900 euros", "900", "EUR"), "media jornada"),
        ("5 euros y medio plazo", money("5 euros", "5", "EUR"), "medio plazo"),
        ("5 euros y medio oriente", money("5 euros", "5", "EUR"), "medio oriente"),
        ("10 euros y medio precio", money("10 euros", "10", "EUR"), "medio precio"),
        ("3 euros y media ración", money("3 euros", "3", "EUR"), "media ración"),
        ("3 km y medio ambiente", ("3 km".to_owned(), Some(("3".to_owned(), "km".to_owned()))), "medio ambiente"),
    ] {
        let want = (vec![amount], free.to_owned());
        let got = read(&es, query);
        if got != want {
            failures.push(format!("{query:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_spanish_half_before_any_other_word_is_the_moneys() {
    let es = analyzer("es");
    let mut failures = Vec::new();
    for (query, free) in [
        ("5 euros y medio", ""),
        ("5 euros y medio de propina", "propina"),
        ("5 euros y medio IVA incluido", "IVA incluido"),
        ("5 euros y medio, ambiente", "ambiente"),
        ("5 euros y medio\n\nambiente", "ambiente"),
        ("5 euros y medio ambientes", "ambientes"),
    ] {
        let want = (vec![money("5 euros y medio", "5.5", "EUR")], free.to_owned());
        let got = read(&es, query);
        if got != want {
            failures.push(format!("{query:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The nouns are Spanish: after the English or Dutch joining word the
/// half before `ambiente` is still the money's.
#[test]
fn the_half_nouns_are_spanish_only() {
    for (language, query, surface, code) in [
        ("en", "5 dollars and a half ambiente", "5 dollars and a half", "USD"),
        ("nl", "3 euro en een half ambiente", "3 euro en een half", "EUR"),
    ] {
        let got = read(&analyzer(language), query);
        let decimal = if language == "en" { "5.5" } else { "3.5" };
        assert_eq!(got.0.first(), Some(&money(surface, decimal, code)), "{language} {query:?}: got {got:?}");
    }
}
