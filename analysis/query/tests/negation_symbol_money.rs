//! A negation word right before money written with a currency symbol
//! or code keeps its sign, as it does before money written with a
//! currency word: `minus $5 and a half` is -5.5 USD over the whole
//! query, in English, Spanish and Dutch. Dutch `min` directly before
//! money is that negation, as it is before word money (`min 5 euro`),
//! never a minimum; English `min` keeps its minimum reading.
//! Reference date 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The one money filter of `query` as (surface, comparison, amount,
/// currency), with the free text.
fn money(analyzer: &OnePassQueryAnalyzer, query: &str) -> ((String, QueryComparisonOp, f64, String), String) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Money { raw, amount_f64, .. } = &filter.payload else { panic!("{query}: {filter:?}") };
    ((filter.surface.clone(), filter.comparison, *amount_f64, raw.currency.as_str().to_owned()), plan.free_text)
}

fn negated(analyzer: &OnePassQueryAnalyzer, cases: &[(&str, f64, &str)]) {
    for &(query, amount, currency) in cases {
        assert_eq!(
            money(analyzer, query),
            ((query.to_owned(), QueryComparisonOp::Eq, amount, currency.to_owned()), String::new()),
            "{query}"
        );
    }
}

#[test]
fn english_negation_words_before_symbol_money_keep_the_sign() {
    let en = analyzer("en");
    negated(
        &en,
        &[
            // The issue rows.
            ("minus $5 and a half", -5.5, "USD"),
            ("minus $5", -5.0, "USD"),
            ("minus €5 and a half", -5.5, "EUR"),
            // The same sign word in its other spellings and spacings.
            ("negative $5", -5.0, "USD"),
            ("negative €5 and a half", -5.5, "EUR"),
            ("minus $ 5", -5.0, "USD"),
            ("minus $ five", -5.0, "USD"),
            ("minus $5.50", -5.5, "USD"),
            ("minus £5", -5.0, "GBP"),
            ("minus USD 5", -5.0, "USD"),
            ("minus US$5", -5.0, "USD"),
            ("minus C$5", -5.0, "CAD"),
            ("minus $3.5m", -3_500_000.0, "USD"),
            ("minus $5 million", -5_000_000.0, "USD"),
            // The word-money twins, unchanged.
            ("minus 5 dollars and a half", -5.5, "USD"),
            ("minus 5 dollars", -5.0, "USD"),
            ("minus 5 USD", -5.0, "USD"),
            ("minus five dollars", -5.0, "USD"),
        ],
    );
    // Zero negated is zero, still over the whole query.
    let ((surface, op, amount, _), free) = money(&en, "minus $0");
    assert_eq!((surface.as_str(), op, amount, free.as_str()), ("minus $0", QueryComparisonOp::Eq, 0.0, ""));
}

#[test]
fn english_min_and_at_least_stay_minimums() {
    let en = analyzer("en");
    for query in ["min $5", "at least $5"] {
        assert_eq!(
            money(&en, query),
            ((query.to_owned(), QueryComparisonOp::Gte, 5.0, "USD".to_owned()), String::new()),
            "{query}"
        );
    }
}

#[test]
fn spanish_menos_before_symbol_money_keeps_the_sign() {
    let es = analyzer("es");
    negated(
        &es,
        &[
            // The issue row and its neighbours.
            ("menos €5 y medio", -5.5, "EUR"),
            ("menos €5", -5.0, "EUR"),
            ("menos € 5", -5.0, "EUR"),
            ("menos $5", -5.0, "USD"),
            ("menos €5,50", -5.5, "EUR"),
            // The word-money twins, with and without the half.
            ("menos 5 euros y medio", -5.5, "EUR"),
            ("menos 5 euros", -5.0, "EUR"),
        ],
    );
    // `al menos` is a minimum, never a negation.
    assert_eq!(
        money(&es, "al menos €5"),
        (("al menos €5".to_owned(), QueryComparisonOp::Gte, 5.0, "EUR".to_owned()), String::new()),
        "al menos"
    );
}

#[test]
fn dutch_min_before_money_is_the_negation() {
    let nl = analyzer("nl");
    negated(
        &nl,
        &[
            // The issue row: no longer a minimum of +5.5.
            ("min € 5 en een half", -5.5, "EUR"),
            ("min €5 en een half", -5.5, "EUR"),
            ("min €5", -5.0, "EUR"),
            ("min € 5", -5.0, "EUR"),
            ("min $5", -5.0, "USD"),
            ("negatief €5", -5.0, "EUR"),
            // The word-money twins, with and without the half.
            ("min 5 euro en een half", -5.5, "EUR"),
            ("min 5 euro", -5.0, "EUR"),
        ],
    );
    let ((surface, op, amount, _), free) = money(&nl, "min € 0");
    assert_eq!((surface.as_str(), op, amount, free.as_str()), ("min € 0", QueryComparisonOp::Eq, 0.0, ""));
}

/// The symbol and word spellings of one amount give the same value in
/// every language, and a negated plain quantity is untouched.
#[test]
fn symbol_and_word_spellings_agree() {
    for (language, symbol, word) in [
        ("en", "minus $5 and a half", "minus 5 dollars and a half"),
        ("en", "minus $5", "minus 5 dollars"),
        ("es", "menos €5 y medio", "menos 5 euros y medio"),
        ("es", "menos €5", "menos 5 euros"),
        ("nl", "min € 5 en een half", "min 5 euro en een half"),
        ("nl", "min €5", "min 5 euro"),
    ] {
        let a = analyzer(language);
        let amount = |q: &str| money(&a, q).0;
        let (s, w) = (amount(symbol), amount(word));
        assert_eq!((s.1, s.2, s.3), (w.1, w.2, w.3), "{language} {symbol:?} vs {word:?}");
    }
    for (language, query) in [("en", "minus 5 kg"), ("nl", "min 5 kg")] {
        let a = analyzer(language);
        let plan = a.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Quantity { si_value_f64, .. } = &filter.payload else {
            panic!("{query}: {filter:?}")
        };
        assert_eq!((filter.surface.as_str(), *si_value_f64, plan.free_text.as_str()), (query, -5.0, ""), "{query}");
    }
}

/// A Dutch minimum said in full keeps its current reading: `minimaal`
/// is no negation word and no cue, so it stays in free text.
#[test]
fn dutch_minimaal_is_no_negation() {
    let nl = analyzer("nl");
    assert_eq!(
        money(&nl, "minimaal €5"),
        (("€5".to_owned(), QueryComparisonOp::Eq, 5.0, "EUR".to_owned()), "minimaal".to_owned()),
        "minimaal"
    );
}
