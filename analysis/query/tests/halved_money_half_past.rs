//! A half before `past` and an hour is the clock's (`5 dollars and a half
//! past six` is 5 dollars and half past six), in `en` as in `nl`, where
//! the query never joined it to the money. After `past` with no hour the
//! clock rules read (`past due`, `past 25`, `past thirteen`), or past a
//! paragraph break, the half stays the money's.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter of `query` as its surface and, for money, its decimal and
/// currency, or `None` for a temporal.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, Option<(String, Currency)>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|filter| match &filter.payload {
            StructuredFilterPayload::Money { raw, .. } => {
                Some((filter.surface.clone(), Some((raw.decimal_text.clone(), raw.currency))))
            }
            StructuredFilterPayload::Temporal(_) => Some((filter.surface.clone(), None)),
            _ => None,
        })
        .collect()
}

#[test]
fn a_half_before_past_and_an_hour_is_the_clocks() {
    let usd = Currency::parse("USD").unwrap();
    let mut failures = Vec::new();
    for language in ["en", "nl"] {
        let a = analyzer(language);
        for (query, clock) in [
            ("5 dollars and a half past six", "half past six"),
            ("5 dollars and a half past noon", "half past noon"),
            ("5 dollars and a half past midnight", "half past midnight"),
            ("5 dollars and a half past mid night", "half past mid night"),
            ("5 dollars and a half past 12", "half past 12"),
            ("5 dollars and a half past 00", "half past 00"),
            ("5 dollars and a half past 24", "half past 24"),
            ("5 dollars and a half past 6 pm", "half past 6 pm"),
            ("5 dollars and a half past 6:30", "half past 6"),
            ("5 dollars and a half past a dozen", "half past a dozen"),
            ("5 dollars and a half past two dozen", "half past two"),
            ("5 dollars and a half past one hundred", "half past one"),
            ("5 dollars and a half Past Six", "half Past Six"),
            ("5 dollars and half past six", "half past six"),
            ("5 dollars and a half past six per hour", "half past six"),
        ] {
            let want = vec![("5 dollars".to_owned(), Some(("5".to_owned(), usd))), (clock.to_owned(), None)];
            let got = filters(&a, query);
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_half_before_past_and_no_hour_is_the_moneys() {
    let usd = Currency::parse("USD").unwrap();
    let en = analyzer("en");
    let mut failures = Vec::new();
    for query in [
        "5 dollars and a half past due",
        "5 dollars and a half past 25",
        "5 dollars and a half past 007",
        "5 dollars and a half past thirteen",
        "5 dollars and a half past zero",
        "5 dollars and a half past midday",
        "5 dollars and a half past dozen",
        "5 dollars and a half\n\npast six",
    ] {
        let got = filters(&en, query);
        if got.first() != Some(&("5 dollars and a half".to_owned(), Some(("5.5".to_owned(), usd)))) {
            failures.push(format!("{query:?}: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
