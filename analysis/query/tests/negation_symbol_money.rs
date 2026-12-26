//! A negation word right before money written with a currency symbol
//! or code keeps its sign, as it does before money written with a
//! currency word: `minus $5 and a half` is -5.5 USD over the whole
//! query, in English, Spanish and Dutch. Dutch `min` before money is
//! that negation where the amount's own grammar cue carries it
//! (`min € 5 en een half`); a bare `min €5` with no such cue is the
//! minimum it is on main, as it is beside a maximum. English `min`
//! keeps its minimum reading.
//! Reference date 2026-07-14.

use turbo_query::{
    Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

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

/// Dutch `min` negates where the amount's own grammar cue carries it:
/// the halved issue row and its word twin, and the minor-unit forms
/// below. A bare `min €5` with no such cue is the minimum it reads on
/// main, as English `min $5` is in `english_min_and_at_least_stay_minimums`.
#[test]
fn dutch_min_before_money_is_the_negation() {
    let nl = analyzer("nl");
    negated(
        &nl,
        &[
            // The issue row: no longer a minimum of +5.5.
            ("min € 5 en een half", -5.5, "EUR"),
            ("min €5 en een half", -5.5, "EUR"),
            ("negatief €5", -5.0, "EUR"),
            // The word-money twin with the half.
            ("min 5 euro en een half", -5.5, "EUR"),
        ],
    );
    for query in ["min €5", "min € 5", "min 5 euro"] {
        assert_eq!(
            money(&nl, query),
            ((query.to_owned(), QueryComparisonOp::Gte, 5.0, "EUR".to_owned()), String::new()),
            "{query}"
        );
    }
    assert_eq!(
        money(&nl, "min $5"),
        (("min $5".to_owned(), QueryComparisonOp::Gte, 5.0, "USD".to_owned()), String::new())
    );
    let ((surface, op, amount, _), free) = money(&nl, "min € 0");
    assert_eq!((surface.as_str(), op, amount, free.as_str()), ("min € 0", QueryComparisonOp::Gte, 0.0, ""));
}

/// Dutch subtraction signs the prefix spelling as it signs the word
/// spelling: after a first amount, `min` before symbol or code money
/// is no minimum, as in the grammar. The rate rows hold the grammar
/// trigger `per`, so the signed grammar reading is the query reading
/// there. With no trigger word in the query, both spellings keep the
/// bound reading of a bare `min €5`, as they do with no first amount.
#[test]
fn dutch_subtraction_before_prefix_money_keeps_its_sign() {
    split_rows(
        &analyzer("nl"),
        &[
            ("10 euro min €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Eq, -5.0)], ""),
            ("10 euro min 5 euro per maand", &[("10 euro", Eq, 10.0), ("min 5 euro per maand", Eq, -5.0)], ""),
            ("10 euro min €5,50 per maand", &[("10 euro", Eq, 10.0), ("min €5,50 per maand", Eq, -5.5)], ""),
            ("10 euro min EUR 5 per maand", &[("10 euro", Eq, 10.0), ("min EUR 5 per maand", Eq, -5.0)], ""),
            ("100 euro min €20 per dag", &[("100 euro", Eq, 100.0), ("min €20 per dag", Eq, -20.0)], ""),
            // Controls: no first amount of money, no sign.
            ("huur min €500 per maand", &[("min €500 per maand", Gte, 500.0)], "huur"),
            ("10 kg min €5 per maand", &[("10 kg", Eq, 10.0), ("min €5 per maand", Gte, 5.0)], ""),
            ("min € 5 en een half", &[("min € 5 en een half", Eq, -5.5)], ""),
            ("min €5 één cent", &[("min €5 één cent", Eq, -5.01)], ""),
            // No grammar trigger word: the bound reading stands,
            // for the prefix and word spellings alike.
            ("10 euro min €5", &[("10 euro", Eq, 10.0), ("min €5", Gte, 5.0)], ""),
            ("10 euro min 5 euro", &[("10 euro", Eq, 10.0), ("min 5 euro", Gte, 5.0)], ""),
        ],
    );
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

/// Every filter of `query` as (surface, comparison, reading), with the
/// free text. A reading is the amount for money, the SI value for a
/// quantity, and the duration in milliseconds for a duration.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<(String, QueryComparisonOp, f64)>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|f| {
            let value = match &f.payload {
                StructuredFilterPayload::Money { amount_f64, .. } => *amount_f64,
                StructuredFilterPayload::Quantity { si_value_f64, .. } => *si_value_f64,
                StructuredFilterPayload::Temporal(t) => t.duration_ms.unwrap_or_default() as f64,
                other => panic!("{query}: {other:?}"),
            };
            (f.surface.clone(), f.comparison, value)
        })
        .collect();
    (rows, plan.free_text)
}

type SplitCase<'a> = (&'a str, &'a [(&'a str, QueryComparisonOp, f64)], &'a str);

fn split_rows(analyzer: &OnePassQueryAnalyzer, cases: &[SplitCase<'_>]) {
    for &(query, want, free) in cases {
        let want: Vec<(String, QueryComparisonOp, f64)> =
            want.iter().map(|&(s, op, v)| (s.to_owned(), op, v)).collect();
        assert_eq!(filters(analyzer, query), (want, free.to_owned()), "{query}");
    }
}

use QueryComparisonOp::{Eq, Gte, Lt, Lte, Range};

/// A half before a unit of its own is that unit's, as after word money:
/// the symbol form splits into the negated amount and the half, where
/// the bare halved form stays one negated amount.
#[test]
fn a_half_before_its_own_unit_splits_from_negated_symbol_money() {
    split_rows(
        &analyzer("en"),
        &[
            ("minus $5 and a half dollars", &[("minus $5", Eq, -5.0), ("a half dollars", Eq, 0.5)], ""),
            ("negative $5 and a half dollars", &[("negative $5", Eq, -5.0), ("a half dollars", Eq, 0.5)], ""),
            ("minus 5 dollars and a half dollars", &[("minus 5 dollars", Eq, -5.0), ("a half dollars", Eq, 0.5)], ""),
            ("minus $5 and a half hour", &[("minus $5", Eq, -5.0), ("a half hour", Eq, 1_800_000.0)], ""),
            ("minus $5 and a half liter", &[("minus $5", Eq, -5.0), ("a half liter", Eq, 0.0005)], ""),
            ("minus $5 and a half", &[("minus $5 and a half", Eq, -5.5)], ""),
        ],
    );
    split_rows(
        &analyzer("es"),
        &[
            ("menos €5 y medio litro", &[("menos €5", Eq, -5.0), ("medio litro", Eq, 0.0005)], ""),
            ("menos €5 y medio-litro", &[("menos €5", Eq, -5.0)], "medio litro"),
            ("menos 5 euros y medio litro", &[("menos 5 euros", Eq, -5.0), ("medio litro", Eq, 0.0005)], ""),
            ("menos €5 y medio", &[("menos €5 y medio", Eq, -5.5)], ""),
        ],
    );
    split_rows(
        &analyzer("nl"),
        &[
            ("min €5 en een half uur", &[("min €5", Gte, 5.0), ("een half uur", Eq, 1_800_000.0)], ""),
            ("min 5 euro en een half uur", &[("min 5 euro", Gte, 5.0), ("een half uur", Eq, 1_800_000.0)], ""),
            ("min €5 en een half procent", &[("min €5", Gte, 5.0), ("een half procent", Eq, 0.5)], ""),
            ("min 5 euro en een half procent", &[("min 5 euro", Gte, 5.0), ("een half procent", Eq, 0.5)], ""),
            ("min €5 en een half", &[("min €5 en een half", Eq, -5.5)], ""),
        ],
    );
}

/// A cents count after Dutch money a negation word opens does not take
/// the amount back unsigned: a named minor unit goes under the sign,
/// so `min €5 één cent` is -5.01 and `min €5 en 50 cent` -5.50,
/// through both query APIs, never an unsigned 5.01. The bare count in
/// `min €5 één` carries no minor-unit cue, so the minimum of the bare
/// form stands with `één` free. The grammar still reads plain `€5
/// één` as 5.01, as the grammar suite pins.
#[test]
fn a_dutch_cents_count_does_not_unsigned_negated_money() {
    let nl = analyzer("nl");
    assert_eq!(money(&nl, "min €5 één"), (("min €5".to_owned(), Gte, 5.0, "EUR".to_owned()), "één".to_owned()));
    for (query, amount) in [("min €5 één cent", -5.01), ("min €5 en 50 cent", -5.5), ("min 5 euro en 50 cent", -5.5)]
    {
        assert_eq!(money(&nl, query), ((query.to_owned(), Eq, amount, "EUR".to_owned()), String::new()), "{query}");
    }
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let analysis = profile.analyze("min €5 één cent").unwrap();
    let rows: Vec<_> = analysis
        .filters
        .iter()
        .map(|f| {
            let FilterKind::Money(m) = &f.kind else { panic!("{f:?}") };
            (f.surface.clone(), m.decimal_text.clone())
        })
        .collect();
    assert_eq!((rows, analysis.free_text.as_str()), (vec![("min €5 één cent".to_owned(), "-5.01".to_owned())], ""));
}

/// Spanish `no menos` (no less than) is a minimum for symbol money and
/// word money alike, never a negative amount.
#[test]
fn spanish_no_menos_stays_a_minimum() {
    let es = analyzer("es");
    for (query, amount, currency) in
        [("no menos €5", 5.0, "EUR"), ("no menos 5 euros", 5.0, "EUR"), ("no menos $5 y medio", 5.5, "USD")]
    {
        assert_eq!(money(&es, query), ((query.to_owned(), Gte, amount, currency.to_owned()), String::new()), "{query}");
    }
    assert_eq!(
        money(&es, "no menos de €5"),
        (("no menos de €5".to_owned(), Gte, 5.0, "EUR".to_owned()), String::new())
    );
}

/// A minor-unit or bare-hundredths count after English money a
/// negation word opens does not take the amount back unsigned. A named
/// minor unit goes under the sign, one amount: `minus $5 one cent` is
/// -5.01 and `minus 5 dollars and 50 cents` -5.50, never -5 beside a
/// positive 0.50. A bare hundredths count stays in free text, through
/// both query APIs. Plain compounds still read whole, as the grammar
/// suite pins too.
#[test]
fn an_english_minor_count_does_not_unsigned_negated_money() {
    let en = analyzer("en");
    split_rows(
        &en,
        &[
            ("minus $5 one cent", &[("minus $5 one cent", Eq, -5.01)], ""),
            ("negative $5 one cent", &[("negative $5 one cent", Eq, -5.01)], ""),
            ("minus $5 and 50 cents", &[("minus $5 and 50 cents", Eq, -5.5)], ""),
            ("minus $5 and 50", &[("minus $5", Eq, -5.0)], "50"),
            ("minus 5 dollars and 50 cents", &[("minus 5 dollars and 50 cents", Eq, -5.5)], ""),
            ("minus five dollars and fifty cents", &[("minus five dollars and fifty cents", Eq, -5.5)], ""),
            ("price minus 5 dollars 50 cents", &[("minus 5 dollars 50 cents", Eq, -5.5)], "price"),
            ("minus $5 and 150 cents", &[("minus $5", Eq, -5.0), ("150 cents", Eq, 1.5)], ""),
            ("minus $5 and a half", &[("minus $5 and a half", Eq, -5.5)], ""),
        ],
    );
    for (query, amount) in [("$5 one cent", 5.01), ("$5 and 50 cents", 5.5), ("5 dollars and 50 cents", 5.5)] {
        assert_eq!(money(&en, query), ((query.to_owned(), Eq, amount, "USD".to_owned()), String::new()), "{query}");
    }
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let analysis = profile.analyze("minus $5 one cent").unwrap();
    let rows: Vec<_> = analysis
        .filters
        .iter()
        .map(|f| {
            let FilterKind::Money(m) = &f.kind else { panic!("{f:?}") };
            (f.surface.clone(), m.decimal_text.clone())
        })
        .collect();
    assert_eq!((rows, analysis.free_text.as_str()), (vec![("minus $5 one cent".to_owned(), "-5.01".to_owned())], ""));
}

/// The Spanish hundredths count after an opening `menos` keeps the
/// signed reading too, through both query APIs, and a named minor unit
/// goes under the sign (`menos $5 y 50 centavos` is -5.50), while `al
/// menos` stays a minimum over the compound and plain compounds read
/// whole.
#[test]
fn a_spanish_hundredths_count_does_not_unsigned_negated_money() {
    let es = analyzer("es");
    split_rows(
        &es,
        &[
            ("menos €5 con 50", &[("menos €5", Eq, -5.0)], "50"),
            ("menos $5 y 50 centavos", &[("menos $5 y 50 centavos", Eq, -5.5)], ""),
            ("menos €5 y 50 centimos", &[("menos €5 y 50 centimos", Eq, -5.5)], ""),
            ("menos 5 euros y 50 céntimos", &[("menos 5 euros y 50 céntimos", Eq, -5.5)], ""),
            ("menos 5 euros con 50", &[("menos 5 euros", Eq, -5.0)], "50"),
            ("menos €5 y medio", &[("menos €5 y medio", Eq, -5.5)], ""),
        ],
    );
    assert_eq!(
        money(&es, "$5 y 50 centavos"),
        (("$5 y 50 centavos".to_owned(), Eq, 5.5, "USD".to_owned()), String::new())
    );
    assert_eq!(
        money(&es, "al menos $5 y 50 centavos"),
        (("al menos $5 y 50 centavos".to_owned(), Gte, 5.5, "USD".to_owned()), String::new())
    );
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let analysis = profile.analyze("menos €5 con 50").unwrap();
    let rows: Vec<_> = analysis
        .filters
        .iter()
        .map(|f| {
            let FilterKind::Money(m) = &f.kind else { panic!("{f:?}") };
            (f.surface.clone(), m.decimal_text.clone())
        })
        .collect();
    assert_eq!((rows, analysis.free_text.as_str()), (vec![("menos €5".to_owned(), "-5".to_owned())], "50"));
}

/// A half glued to its unit after prefix money splits from the signed
/// amount as the spaced half does, in English and Dutch; a hyphen
/// quantity without prefix money before it keeps its 5.5 reading.
#[test]
fn a_glued_half_unit_splits_from_negated_symbol_money() {
    split_rows(
        &analyzer("en"),
        &[
            ("minus $5 and a half-liter", &[("minus $5", Eq, -5.0), ("a half-liter", Eq, 0.0005)], ""),
            ("minus $5 and a half-dollar", &[("minus $5", Eq, -5.0), ("a half-dollar", Eq, 0.5)], ""),
            ("5 and a half-liter", &[("5 and a half-liter", Eq, 0.0055)], ""),
        ],
    );
    split_rows(
        &analyzer("nl"),
        &[
            ("min €5 en een half-liter", &[("min €5", Gte, 5.0), ("een half-liter", Eq, 0.0005)], ""),
            ("5 en een half-liter", &[("5 en een half-liter", Eq, 0.0055)], ""),
        ],
    );
}

/// A Dutch minimum said in full keeps its own reading: `minimaal` is
/// no negation word, so `minimaal €5` is the lower bound and never a
/// negative amount.
#[test]
fn dutch_minimaal_is_no_negation() {
    let nl = analyzer("nl");
    assert_eq!(
        money(&nl, "minimaal €5"),
        (("minimaal €5".to_owned(), QueryComparisonOp::Gte, 5.0, "EUR".to_owned()), String::new()),
        "minimaal"
    );
}

/// The count of a price before Dutch `min` is no count of minutes:
/// a temperature after a glued price keeps its sign, and after a
/// spaced price the price itself stands and the amount after `min`
/// is its minimum, exactly as the comma, word and reversed twins
/// read. A sign that closes its own amount leaves real minutes
/// alone, and a plain subtraction still signs.
#[test]
fn dutch_a_price_before_min_is_no_minutes() {
    split_rows(
        &analyzer("nl"),
        &[
            ("vriezer max €200 min 18 graden", &[("max €200", Lte, 200.0), ("min 18 graden", Eq, -18.0)], "vriezer"),
            ("vriezer max $200 min 18 graden", &[("max $200", Lte, 200.0), ("min 18 graden", Eq, -18.0)], "vriezer"),
            ("vriezer €200 min 18 graden", &[("€200", Eq, 200.0), ("min 18 graden", Eq, -18.0)], "vriezer"),
            (
                "winterjas max €100 min 20 graden",
                &[("max €100", Lte, 100.0), ("min 20 graden", Eq, -20.0)],
                "winterjas",
            ),
            ("slaapzak max €50 min 5 graden", &[("max €50", Lte, 50.0), ("min 5 graden", Eq, -5.0)], "slaapzak"),
            // The twins that already read so.
            ("vriezer max €200, min 18 graden", &[("max €200", Lte, 200.0), ("min 18 graden", Eq, -18.0)], "vriezer"),
            (
                "vriezer max 200 euro min 18 graden",
                &[("max 200 euro", Lte, 200.0), ("min 18 graden", Eq, -18.0)],
                "vriezer",
            ),
            ("vriezer min 18 graden max €200", &[("min 18 graden", Eq, -18.0), ("max €200", Lte, 200.0)], "vriezer"),
            // The spaced spelling keeps its price too.
            ("vriezer max € 200 min 18 graden", &[("max € 200", Lte, 200.0), ("min 18 graden", Eq, -18.0)], "vriezer"),
            (
                "appartement max € 1200 min 60 m2",
                &[("max € 1200", Lte, 1200.0), ("min 60 m2", Gte, 60.0)],
                "appartement",
            ),
            ("tv max € 800 min 55 inch", &[("max € 800", Lte, 800.0), ("min 55 inch", Gte, 1.397)], "tv"),
            ("kabel max € 20 min 5 meter", &[("max € 20", Lte, 20.0), ("min 5 meter", Gte, 5.0)], "kabel"),
            ("hond max € 500 min 10 kg", &[("max € 500", Lte, 500.0), ("min 10 kg", Gte, 10.0)], "hond"),
            ("max € 300000 min 100 m2", &[("max € 300000", Lte, 300_000.0), ("min 100 m2", Gte, 100.0)], ""),
            // The price that opens the query reads too (#4863).
            ("€ 200 min € 50", &[("€ 200", Eq, 200.0), ("min € 50", Gte, 50.0)], ""),
            // Controls: real minutes and a plain subtraction stand.
            ("taxi 20 € 30 min", &[("30 min", Eq, 1_800_000.0)], "taxi 20"),
            ("massage 30 min € 45", &[("30 min", Eq, 1_800_000.0), ("€ 45", Eq, 45.0)], "massage"),
            ("oven 30 min 180 graden", &[("30 min", Eq, 1_800_000.0), ("180 graden", Eq, 180.0)], "oven"),
            ("10 euro min €5 per stuk", &[("10 euro", Eq, 10.0), ("min €5", Eq, -5.0)], "per stuk"),
        ],
    );
}

/// Beside money, every Dutch word for an upper bound is a maximum:
/// the price after `min` is the minimum of the range and subtracts
/// nothing, as it already is beside `max`. Without such a word the
/// subtraction of `10 euro min €5` still signs.
#[test]
fn dutch_every_upper_bound_word_makes_min_the_minimum_beside_money() {
    let nacht = ("nacht", Range, 14_400_000.0);
    split_rows(
        &analyzer("nl"),
        &[
            (
                "huur tot 1500 euro min €800 per maand",
                &[("tot 1500 euro", Lte, 1500.0), ("min €800 per maand", Gte, 800.0)],
                "huur",
            ),
            (
                "huur onder 1500 euro min €800 per maand",
                &[("onder 1500 euro", Lt, 1500.0), ("min €800 per maand", Gte, 800.0)],
                "huur",
            ),
            (
                "hotel tot 100 euro min €50 per nacht",
                &[("tot 100 euro", Lte, 100.0), ("min €50", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "hotel onder de 100 euro min €50 per nacht",
                &[("onder de 100 euro", Lt, 100.0), ("min €50", Gte, 50.0), nacht],
                "hotel per",
            ),
            (
                "minder dan 100 euro min €50 per nacht",
                &[("minder dan 100 euro", Lt, 100.0), ("min €50", Gte, 50.0), nacht],
                "per",
            ),
            (
                "niet meer dan 100 euro min €50 per nacht",
                &[("niet meer dan 100 euro", Lte, 100.0), ("min €50", Gte, 50.0), nacht],
                "per",
            ),
            (
                "kamer goedkoper dan 80 euro min €40 per persoon",
                &[("goedkoper dan 80 euro", Lt, 80.0), ("min €40", Gte, 40.0)],
                "kamer per persoon",
            ),
            ("wijn tot 20 euro min €5 per fles", &[("tot 20 euro", Lte, 20.0), ("min €5", Gte, 5.0)], "wijn per fles"),
            (
                "huur tot 1500 euro min 800 euro per maand",
                &[("tot 1500 euro", Lte, 1500.0), ("min 800 euro per maand", Gte, 800.0)],
                "huur",
            ),
            // Controls: `max` already reads so, and no bound word
            // leaves the subtraction signed.
            (
                "hotel max 100 euro min €50 per nacht",
                &[("max 100 euro", Lte, 100.0), ("min €50", Gte, 50.0), nacht],
                "hotel per",
            ),
            ("10 euro min €5 per stuk", &[("10 euro", Eq, 10.0), ("min €5", Eq, -5.0)], "per stuk"),
        ],
    );
}

/// A `min` that opens a new paragraph never inherits a subtraction
/// from an amount in the paragraph before it: the price there is
/// the minimum, exactly as the same-line `huur tot` twin and a bare
/// `min €5` read. In one paragraph, on one line or across a single
/// newline, the subtraction still signs.
#[test]
fn dutch_min_after_a_paragraph_break_is_the_minimum_not_a_subtraction() {
    split_rows(
        &analyzer("nl"),
        &[
            ("10 euro\n\nmin €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Gte, 5.0)], ""),
            ("10 euro\n\nmin 5 euro per maand", &[("10 euro", Eq, 10.0), ("min 5 euro per maand", Gte, 5.0)], ""),
            (
                "huur tot 1500 euro\n\nmin €800 per maand",
                &[("tot 1500 euro", Lte, 1500.0), ("min €800 per maand", Gte, 800.0)],
                "huur",
            ),
            ("10 euro\r\n\r\nmin €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Gte, 5.0)], ""),
            ("10 euro\u{2029}min €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Gte, 5.0)], ""),
            // Controls: the same-line and single-newline twins.
            (
                "huur tot 1500 euro min €800 per maand",
                &[("tot 1500 euro", Lte, 1500.0), ("min €800 per maand", Gte, 800.0)],
                "huur",
            ),
            ("10 euro min €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Eq, -5.0)], ""),
            ("10 euro\nmin €5 per maand", &[("10 euro", Eq, 10.0), ("min €5 per maand", Eq, -5.0)], ""),
            ("10 euro min 5 euro per maand", &[("10 euro", Eq, 10.0), ("min 5 euro per maand", Eq, -5.0)], ""),
            ("huur min €500 per maand", &[("min €500 per maand", Gte, 500.0)], "huur"),
        ],
    );
}
