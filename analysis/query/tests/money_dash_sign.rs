//! Only a dash that touches the amount is a minus in a query: `-1,200
//! dollars`, `-$5`, `-five dollars per hour` and `-cinco euros y medio`
//! are negative, with the sign in the filter's span. A dash set off by a
//! space separates or lists (`laptop - 500 dollars`, `- 5 dollars and a
//! half`), a dash glued to what stands before it joins (`under-50
//! dollars`, `5-10 euros`), and the amount after either is positive.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// One money row: the surface, the comparison, the sign, the decimal
/// text, the currency and the rate.
type Row = (String, QueryComparisonOp, bool, String, Currency, Option<String>);

/// Each filter of `query` with the free text left over.
fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer(language).analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    (raw.negative, raw.decimal_text.clone(), raw.currency, raw.per.clone())
                }
                _ => panic!("{query}: {:?}", filter.payload),
            };
            (filter.surface.clone(), filter.comparison, money.0, money.1, money.2, money.3)
        })
        .collect();
    (rows, plan.free_text)
}

/// One money filter over the whole query: the surface, the sign, the
/// decimal text, the currency and the rate.
fn one(surface: &str, negative: bool, amount: &str, code: &str, per: Option<&str>, free: &str) -> (Vec<Row>, String) {
    let money = (negative, amount.to_owned(), Currency::parse(code).unwrap(), per.map(str::to_owned));
    (vec![(surface.to_owned(), QueryComparisonOp::Eq, money.0, money.1, money.2, money.3)], free.to_owned())
}

/// One row of [`check`]: the language, the query, the surface, the amount
/// (negative with its sign), the currency, the rate and the free text.
type Case<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str, Option<&'a str>, &'a str);

/// Checks every row before it fails.
fn check(cases: &[Case<'_>]) {
    let mut misses = Vec::new();
    for &(language, query, surface, amount, code, per, free) in cases {
        let got = rows(language, query);
        let want = one(surface, amount.starts_with('-'), amount, code, per, free);
        if got != want {
            misses.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(misses.is_empty(), "{} wrong:\n{}", misses.len(), misses.join("\n"));
}

#[test]
fn a_glued_dash_negates_an_amount() {
    check(&[
        ("en", "-1,200 dollars", "-1,200 dollars", "-1200", "USD", None, ""),
        ("en", "-5 dollars", "-5 dollars", "-5", "USD", None, ""),
        ("en", "-5.5 dollars", "-5.5 dollars", "-5.5", "USD", None, ""),
        ("en", "-0.5 dollars", "-0.5 dollars", "-0.5", "USD", None, ""),
        ("en", "-0.5 cents", "-0.5 cents", "-0.005", "USD", None, ""),
        ("en", "-0 dollars and a half", "-0 dollars and a half", "-0.5", "USD", None, ""),
        ("en", "\u{2212}1,200 dollars", "\u{2212}1,200 dollars", "-1200", "USD", None, ""),
        ("en", "laptop -500 dollars", "-500 dollars", "-500", "USD", None, "laptop"),
        ("en", "laptop \u{2212}500 dollars", "\u{2212}500 dollars", "-500", "USD", None, "laptop"),
        ("en", "-five dollars", "-five dollars", "-5", "USD", None, ""),
        ("en", "\u{2212}five dollars", "\u{2212}five dollars", "-5", "USD", None, ""),
        ("en", "laptop -five hundred dollars", "-five hundred dollars", "-500", "USD", None, "laptop"),
        ("en", "-5 dollars and a half", "-5 dollars and a half", "-5.5", "USD", None, ""),
        ("en", "-five dollars and a half", "-five dollars and a half", "-5.5", "USD", None, ""),
        (
            "en",
            "-1,200 dollars and a half per hour",
            "-1,200 dollars and a half per hour",
            "-1200.5",
            "USD",
            Some("h"),
            "",
        ),
        ("en", "-five dollars per hour", "-five dollars per hour", "-5", "USD", Some("h"), ""),
        ("en", "-five dollars and twenty cents", "-five dollars and twenty cents", "-5.2", "USD", None, ""),
        ("en", "-5 dollars and 20 cents", "-5 dollars and 20 cents", "-5.2", "USD", None, ""),
        ("es", "-5 euros", "-5 euros", "-5", "EUR", None, ""),
        ("es", "-1.200 euros", "-1.200 euros", "-1200", "EUR", None, ""),
        ("es", "-cinco euros y medio", "-cinco euros y medio", "-5.5", "EUR", None, ""),
        ("es", "-cinco euros por hora", "-cinco euros por hora", "-5", "EUR", Some("h"), ""),
        ("nl", "-5 euro", "-5 euro", "-5", "EUR", None, ""),
        ("nl", "-vijf euro en een half", "-vijf euro en een half", "-5.5", "EUR", None, ""),
        ("nl", "-vijf euro en een half per uur", "-vijf euro en een half per uur", "-5.5", "EUR", Some("h"), ""),
    ]);
}

#[test]
fn a_bound_takes_the_negative_amount() {
    for query in ["< -5 dollars", "under -$5", "under -five dollars"] {
        let (bounds, free) = rows("en", query);
        let [(surface, op, negative, amount, ..)] = &bounds[..] else { panic!("{query}: {bounds:?}") };
        let got = (surface.as_str(), *op, *negative, amount.as_str(), free.as_str());
        assert_eq!(got, (query, QueryComparisonOp::Lt, true, "-5", ""), "{query}");
    }
}

#[test]
fn a_glued_dash_negates_symbol_money() {
    check(&[
        ("en", "-$5", "-$5", "-5", "USD", None, ""),
        ("en", "\u{2212}$5", "\u{2212}$5", "-5", "USD", None, ""),
        ("en", "-$0.5", "-$0.5", "-0.5", "USD", None, ""),
        ("en", "-$1,200.50", "-$1,200.50", "-1200.50", "USD", None, ""),
        ("en", "-$2k", "-$2k", "-2000", "USD", None, ""),
        ("en", "-US$5", "-US$5", "-5", "USD", None, ""),
        ("en", "-USD 5", "-USD 5", "-5", "USD", None, ""),
        ("en", "(-$5)", "-$5", "-5", "USD", None, ""),
        ("en", "laptop -$500", "-$500", "-500", "USD", None, "laptop"),
        ("en", "-$5 and a half", "-$5 and a half", "-5.5", "USD", None, ""),
        ("en", "-$5 per hour", "-$5 per hour", "-5", "USD", Some("h"), ""),
        ("en", "rent -$2000 per month", "-$2000 per month", "-2000", "USD", Some("mo"), "rent"),
        ("es", "-€5", "-€5", "-5", "EUR", None, ""),
        ("es", "-€5 por hora", "-€5 por hora", "-5", "EUR", Some("h"), ""),
        ("nl", "-€5", "-€5", "-5", "EUR", None, ""),
        ("nl", "-€5 per uur", "-€5 per uur", "-5", "EUR", Some("h"), ""),
    ]);
    // A dash between the symbol and the digits reads no money, as before.
    assert_eq!(rows("en", "$-5"), (vec![], "5".to_owned()));
}

#[test]
fn a_spaced_dash_separates_and_the_amount_is_positive() {
    check(&[
        ("en", "- 5 dollars", "5 dollars", "5", "USD", None, ""),
        ("en", "- 1,200 dollars", "1,200 dollars", "1200", "USD", None, ""),
        ("en", "\u{2212} 5 dollars", "5 dollars", "5", "USD", None, ""),
        ("en", "- five dollars", "five dollars", "5", "USD", None, ""),
        ("en", "- $5", "$5", "5", "USD", None, ""),
        ("en", "- 5 dollars and a half", "5 dollars and a half", "5.5", "USD", None, ""),
        ("en", "- five dollars and a half", "five dollars and a half", "5.5", "USD", None, ""),
        ("en", "- $5 and a half", "$5 and a half", "5.5", "USD", None, ""),
        ("en", "- 5 dollars per hour", "5 dollars per hour", "5", "USD", Some("h"), ""),
        ("en", "- 0 dollars and a half", "0 dollars and a half", "0.5", "USD", None, ""),
        ("en", "laptop - 500 dollars", "500 dollars", "500", "USD", None, "laptop"),
        ("en", "laptop - five hundred dollars", "five hundred dollars", "500", "USD", None, "laptop"),
        ("en", "laptop - $500", "$500", "500", "USD", None, "laptop"),
        ("en", "used car - 10 thousand dollars", "10 thousand dollars", "10000", "USD", None, "used car"),
        ("en", "rent - 2000 dollars per month", "2000 dollars per month", "2000", "USD", Some("mo"), "rent"),
        ("en", "nurse jobs - forty dollars an hour", "forty dollars an hour", "40", "USD", Some("h"), "nurse jobs"),
        ("en", "ten - twenty dollars", "twenty dollars", "20", "USD", None, "ten"),
        ("en", "10 - 5 dollars", "5 dollars", "5", "USD", None, "10"),
        ("en", "twenty and - 5 dollars and a half", "5 dollars and a half", "5.5", "USD", None, "twenty"),
        ("en", "twenty and - five dollars and a half", "five dollars and a half", "5.5", "USD", None, "twenty"),
        ("es", "- 5 euros", "5 euros", "5", "EUR", None, ""),
        ("es", "- cinco euros y medio", "cinco euros y medio", "5.5", "EUR", None, ""),
        ("es", "alquiler - 500 euros por mes", "500 euros por mes", "500", "EUR", Some("mo"), "alquiler"),
        ("es", "alquiler - quinientos euros por mes", "quinientos euros por mes", "500", "EUR", Some("mo"), "alquiler"),
        ("nl", "- 5 euro", "5 euro", "5", "EUR", None, ""),
        ("nl", "- vijf euro en een half", "vijf euro en een half", "5.5", "EUR", None, ""),
        ("nl", "huur - 500 euro per maand", "500 euro per maand", "500", "EUR", Some("mo"), "huur"),
    ]);
}

#[test]
fn a_dash_glued_to_the_word_before_it_is_no_sign() {
    check(&[
        ("en", "under-50 dollars", "50 dollars", "50", "USD", None, ""),
        ("en", "under-$50", "$50", "50", "USD", None, ""),
        ("en", "covid-19 dollars", "19 dollars", "19", "USD", None, "covid"),
        ("en", "twenty-five dollars", "twenty-five dollars", "25", "USD", None, ""),
        ("en", "--5 dollars", "5 dollars", "5", "USD", None, ""),
    ]);
}

#[test]
fn zero_negation_words_and_untriggered_words_keep_their_readings() {
    // A zero has no sign, and the dash stays in its surface as it does
    // after another word (`laptop -0 dollars`).
    check(&[
        ("en", "- 0 dollars", "0 dollars", "0", "USD", None, ""),
        ("en", "-0 dollars", "-0 dollars", "0", "USD", None, ""),
        ("en", "minus 0.5 dollars", "minus 0.5 dollars", "-0.5", "USD", None, ""),
        ("en", "minus five dollars and a half", "minus five dollars and a half", "-5.5", "USD", None, ""),
    ]);
    // A bare amount in words in es and nl stays free text: the query
    // grammars do not run for it and the money reader reads no words.
    assert_eq!(rows("es", "- cinco euros"), (vec![], "cinco euros".to_owned()));
    assert_eq!(rows("nl", "- vijf euro"), (vec![], "vijf euro".to_owned()));
}

#[test]
fn a_dash_before_an_amount_of_time_is_no_minus() {
    for (language, query, surface) in [
        ("en", "-30 min walk", "30 min"),
        ("en", "-5 hours", "5 hours"),
        ("en", "-48 hour shipping", "48 hour"),
        ("en", "-5 days", "5 days"),
        ("es", "-5 horas", "5 horas"),
        ("nl", "-5 uur", "5 uur"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        let [filter] = &plan.filters[..] else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(filter.surface, surface, "{query}");
        assert!(matches!(filter.payload, StructuredFilterPayload::Temporal(_)), "{query}: {:?}", filter.payload);
    }
}

#[test]
fn a_measure_reads_the_dash_as_money_does() {
    for (language, query, surface, amount, free) in [
        ("en", "- 2 pounds of flour", "2 pounds", "2", "flour"),
        ("en", "- two pounds of flour", "two pounds", "2", "flour"),
        ("en", "-2 pounds of flour", "-2 pounds", "-2", "flour"),
        ("en", "-two pounds of flour", "-two pounds", "-2", "flour"),
        ("en", "-five feet six inches", "-five feet six inches", "-5.5", ""),
        ("en", "-5 feet 6 inches", "-5 feet 6 inches", "-5.5", ""),
        ("es", "- 2 kilos de harina", "2 kilos", "2", "harina"),
        ("nl", "- 2 kilo meel", "2 kilo", "2", "meel"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        let [filter] = &plan.filters[..] else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Quantity { raw, .. } = &filter.payload else {
            panic!("{query}: {:?}", filter.payload)
        };
        assert_eq!((filter.surface.as_str(), raw.decimal_text.as_str()), (surface, amount), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn a_comparison_keeps_the_spaced_minus_after_it() {
    for (query, op, amount) in [
        ("returns below - 5%", QueryComparisonOp::Lt, "-5"),
        ("growth more than - 2 percent", QueryComparisonOp::Gt, "-2"),
        ("growth >= - 5 percent", QueryComparisonOp::Gte, "-5"),
        ("elevation under - 100 meters", QueryComparisonOp::Lt, "-100"),
        ("altitude at least - 30 feet", QueryComparisonOp::Gte, "-30"),
    ] {
        let plan = analyzer("en").analyze(query).unwrap();
        let [filter] = &plan.filters[..] else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Quantity { raw, .. } = &filter.payload else {
            panic!("{query}: {:?}", filter.payload)
        };
        assert_eq!((filter.comparison, raw.decimal_text.as_str()), (op, amount), "{query}");
    }
}

/// The cues of the comparison table that the filter step reads: each
/// keeps its comparison and the minus, in the three languages.
#[test]
fn a_cue_of_the_comparison_table_keeps_the_spaced_minus_after_it() {
    use QueryComparisonOp::{Gte, Lte};
    for (language, query, op) in [
        ("en", "growth up to - 5%", Lte),
        ("en", "growth min - 5%", Gte),
        ("en", "growth minimum - 5 percent", Gte),
        ("en", "growth max - 5%", Lte),
        ("en", "a maximum of - 5 kg", Lte),
        ("en", "a minimum of - 5 kg", Gte),
        ("es", "al menos - 5%", Gte),
        ("es", "por lo menos - 5 kg", Gte),
        ("es", "como m\u{e1}ximo - 5%", Lte),
        ("es", "como m\u{ed}nimo - 5%", Gte),
        ("es", "un m\u{e1}ximo de - 5 kg", Lte),
        ("nl", "minstens - 5%", Gte),
        ("nl", "ten minste - 5%", Gte),
        ("nl", "minimaal - 5%", Gte),
        ("nl", "hoogstens - 5%", Lte),
        ("nl", "hooguit - 5 kg", Lte),
        ("nl", "ten hoogste - 5%", Lte),
        ("nl", "maximaal - 5 kg", Lte),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        let [filter] = &plan.filters[..] else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Quantity { raw, .. } = &filter.payload else {
            panic!("{query}: {:?}", filter.payload)
        };
        assert_eq!((filter.comparison, raw.decimal_text.as_str()), (op, "-5"), "{query}");
    }
    // The minutes of a duration are no minimum: the dash separates.
    let plan = analyzer("en").analyze("walk 30 min - 5 km").unwrap();
    let Some(StructuredFilterPayload::Quantity { raw, .. }) = plan.filters.last().map(|f| &f.payload) else {
        panic!("{:?}", plan.filters)
    };
    assert_eq!(raw.decimal_text, "5");
}

/// Both bounds of a range that a word opened keep their spaced minus, in
/// the one filter they make.
#[test]
fn both_bounds_of_an_opened_range_keep_the_spaced_minus() {
    for (language, query) in [
        ("en", "between - 10% and - 5%"),
        ("en", "from - 10 meters to - 5 meters"),
        ("es", "entre - 10% y - 5%"),
        ("es", "desde - 10 kg hasta - 5 kg"),
        ("nl", "tussen - 10% en - 5%"),
        ("nl", "vanaf - 10 kg tot - 5 kg"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        let amounts: Vec<&str> = plan
            .filters
            .iter()
            .flat_map(|filter| match &filter.payload {
                StructuredFilterPayload::Quantity { raw, upper: Some(upper), .. } => {
                    [raw.decimal_text.as_str(), upper.raw.decimal_text.as_str()]
                }
                other => panic!("{query}: {other:?}"),
            })
            .collect();
        assert_eq!(amounts, ["-10", "-5"], "{query}");
        assert_eq!(plan.filters[0].comparison, QueryComparisonOp::Range, "{query}");
    }
}
