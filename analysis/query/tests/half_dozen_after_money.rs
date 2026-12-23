//! A dozen count after money is a count of items, never hundredths
//! of the money: `3 euros and a half dozen` is 3 EUR with the dozen
//! count left outside the money reading, not 3.06 EUR. A bare spelled
//! hundredths count still folds (`15 dollars fifty` is 15.5), and a
//! dozen before the currency still counts the money itself (`a dozen
//! dollars and fifty` is 12.5). Reference date 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one money filter of `query` as (surface, amount, currency),
/// with the free text.
fn money(analyzer: &OnePassQueryAnalyzer, query: &str) -> ((String, f64, String), String) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(filter.comparison, QueryComparisonOp::Eq, "{query}");
    let StructuredFilterPayload::Money { raw, amount_f64, .. } = &filter.payload else { panic!("{query}: {filter:?}") };
    ((filter.surface.clone(), *amount_f64, raw.currency.as_str().to_owned()), plan.free_text)
}

fn rows(analyzer: &OnePassQueryAnalyzer, cases: &[(&str, &str, f64, &str, &str)]) {
    for &(query, surface, amount, currency, free) in cases {
        assert_eq!(
            money(analyzer, query),
            ((surface.to_owned(), amount, currency.to_owned()), free.to_owned()),
            "{query}"
        );
    }
}

#[test]
fn english_dozen_counts_stay_out_of_the_money() {
    let en = analyzer("en");
    rows(
        &en,
        &[
            // The issue rows.
            ("3 euros and a half dozen", "3 euros", 3.0, "EUR", "half dozen"),
            ("$5 and a half dozen", "$5", 5.0, "USD", "half dozen"),
            // Every dozen spelling after the money.
            ("5 dollars and a half dozen", "5 dollars", 5.0, "USD", "half dozen"),
            ("5 dollars and half a dozen", "5 dollars", 5.0, "USD", "half dozen"),
            ("5 dollars and a dozen", "5 dollars", 5.0, "USD", "dozen"),
            ("$5 a dozen", "$5", 5.0, "USD", "dozen"),
            ("5 dollars and two dozen", "5 dollars", 5.0, "USD", "two dozen"),
            ("5 dollars a half dozen", "5 dollars", 5.0, "USD", "half dozen"),
            ("5 dollars and a half dozen eggs", "5 dollars", 5.0, "USD", "half dozen eggs"),
            // Bare spelled hundredths and the half still fold, and a
            // dozen counting the money itself still reads.
            ("5 dollars and six", "5 dollars and six", 5.06, "USD", ""),
            ("15 dollars fifty", "15 dollars fifty", 15.5, "USD", ""),
            ("5 dollars and a half", "5 dollars and a half", 5.5, "USD", ""),
            ("a dozen dollars and fifty", "a dozen dollars and fifty", 12.5, "USD", ""),
        ],
    );
}

#[test]
fn dutch_dozen_counts_stay_out_of_the_money() {
    let nl = analyzer("nl");
    rows(
        &nl,
        &[
            // The issue row and its neighbours.
            ("5 euro en een half dozijn", "5 euro", 5.0, "EUR", "half dozijn"),
            ("€5 en een half dozijn", "€5", 5.0, "EUR", "half dozijn"),
            ("5 euro en een half dozijn eieren", "5 euro", 5.0, "EUR", "half dozijn eieren"),
            ("5 euro en een dozijn", "5 euro", 5.0, "EUR", "dozijn"),
            ("5 euro en twee dozijn", "5 euro", 5.0, "EUR", "twee dozijn"),
            // The half still folds.
            ("5 euro en een half", "5 euro en een half", 5.5, "EUR", ""),
        ],
    );
}

/// Spanish already reads these rows with the dozen count outside the
/// money; pin that behaviour beside the fixed languages.
#[test]
fn spanish_dozen_counts_stay_out_of_the_money() {
    let es = analyzer("es");
    rows(
        &es,
        &[
            ("5 euros y media docena", "5 euros", 5.0, "EUR", "media docena"),
            ("5 euros y una docena", "5 euros", 5.0, "EUR", "docena"),
            ("3 euros y media docena de huevos", "3 euros", 3.0, "EUR", "media docena huevos"),
            ("5 euros y medio", "5 euros y medio", 5.5, "EUR", ""),
        ],
    );
}
