//! A web address between money and its half (`$5 https://example.com
//! and a half`, `5 dollars https://example.com and a half`) keeps them
//! apart: no reading joins the half across the address, so the money
//! keeps its own amount and the half stays free text.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each money filter of `query` as its decimal, currency and rate.
fn money(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Currency, Option<String>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|filter| match &filter.payload {
            StructuredFilterPayload::Money { raw, .. } => {
                Some((raw.decimal_text.clone(), raw.currency, raw.per.clone()))
            }
            _ => None,
        })
        .collect()
}

/// muse's rows on #4183, with the sign forms: the money is its whole
/// count in every profile, with no rate, wherever the address stands
/// between it and the half.
#[test]
fn an_address_between_money_and_its_half_keeps_the_money_whole() {
    let (usd, eur) = (Currency::parse("USD").unwrap(), Currency::parse("EUR").unwrap());
    let mut failures = Vec::new();
    for profile in ["en", "es", "nl"] {
        let a = analyzer(profile);
        for (query, currency) in [
            ("$5 https://example.com and a half", usd),
            ("\u{20ac}5 https://example.com and a half", eur),
            ("$5 www.example.com and a half per hour", usd),
            ("5 dollars https://example.com and a half", usd),
            ("5 dollars and https://example.com a half", usd),
            ("5 dollars and a https://example.com half", usd),
            ("5 dollars www.example.com and a half per hour", usd),
            ("5 dollars user@example.com and a half", usd),
            ("5 dollars https://example.com", usd),
        ] {
            let got = money(&a, query);
            if got != [("5".to_owned(), currency, None)] {
                failures.push(format!("{profile} {query:?}: got {got:?}; want 5 {currency:?}"));
            }
        }
    }
    // With no address the half joins the money, in the grammar (`en`)
    // and in the query (`nl`).
    for profile in ["en", "nl"] {
        let a = analyzer(profile);
        for query in ["$5 and a half", "5 dollars and a half"] {
            let got = money(&a, query);
            if got != [("5.5".to_owned(), usd, None)] {
                failures.push(format!("{profile} {query:?}: got {got:?}; want 5.5 USD"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
