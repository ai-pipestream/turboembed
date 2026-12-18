//! Money with a half after its unit and a rate after the half (`5
//! dollars and a half per hour`, `5 dollars and a half an hour`) reads
//! as its decimal twin does (`5.5 dollars per hour`): in `en` one money
//! filter of 5.5 dollars per hour over the whole query, with the rate on
//! the next line as the twin's is. In `es` and `nl` a rate in the
//! profile's own words reads the same way (`5 euros y medio por hora`,
//! `3 euro en een half per uur`), as it does after a written count in
//! `en` (`three dollars and a half per hour`). The twin of an English
//! rate reads no rate in `es` and `nl`, and neither does the half.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The decimal, currency and rate of a money filter.
type Money = Option<(String, Currency, Option<String>)>;

/// A filter as its surface and comparison, and for money its decimal,
/// currency and rate.
type Row = (String, QueryComparisonOp, Money);

/// Each filter of `query` with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((raw.decimal_text.clone(), raw.currency, raw.per.clone()))
                }
                _ => None,
            };
            (filter.surface.clone(), filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

/// The rows of `query` with each surface replaced by whether it is the
/// whole query, so a query and its twin compare filter by filter.
fn shape(query: &str, (rows, free): (Vec<Row>, String)) -> (Vec<(bool, QueryComparisonOp, Money)>, String) {
    (rows.into_iter().map(|(surface, op, money)| (surface == query, op, money)).collect(), free)
}

/// In `en` each query is one money rate over all of it, 5.5 dollars per
/// hour or per day, as its decimal twin is.
#[test]
fn a_rate_after_a_halved_money_amount_reads_as_its_decimal_twin() {
    let usd = Currency::parse("USD").unwrap();
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for (query, twin, per) in [
        ("5 dollars and a half per hour", "5.5 dollars per hour", "h"),
        ("5 dollars and a half an hour", "5.5 dollars an hour", "h"),
        ("5 dollars and half per hour", "5.5 dollars per hour", "h"),
        ("5 Dollars And A Half Per Hour", "5.5 Dollars Per Hour", "h"),
        ("5 dollars and a half a day", "5.5 dollars a day", "d"),
        ("5 dollars and a half per day", "5.5 dollars per day", "d"),
        ("3 USD and a half per hour", "3.5 USD per hour", "h"),
        ("-3 dollars and a half per hour", "-3.5 dollars per hour", "h"),
        ("-0 dollars and a half per hour", "-0.5 dollars per hour", "h"),
        ("−0 dollars and a half per hour", "-0.5 dollars per hour", "h"),
        ("-0 USD and half a day", "-0.5 USD a day", "d"),
        ("0 dollars and a half per hour", "0.5 dollars per hour", "h"),
        ("5 dollars and a half\nper hour", "5.5 dollars\nper hour", "h"),
        // The half on the next line is still the money's half, as it is
        // with no rate after it.
        ("5 dollars\nand a half per hour", "5.5 dollars\nper hour", "h"),
        ("5 dollars\r\nand a half per hour", "5.5 dollars\r\nper hour", "h"),
        ("5 dollars and\na half per hour", "5.5 dollars\nper hour", "h"),
        ("5 dollars and a\nhalf per hour", "5.5 dollars\nper hour", "h"),
    ] {
        let want =
            (vec![(true, QueryComparisonOp::Eq, Some((decimal(twin), usd, Some(per.to_owned()))))], String::new());
        let got = shape(query, rows(&analyzer, query));
        let twin_got = shape(twin, rows(&analyzer, twin));
        if got != want || twin_got != want {
            failures.push(format!("en {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In `es` and `nl`, and after a written count in `en`, each query is one
/// money rate over all of it, as its decimal twin is.
#[test]
fn a_rate_after_a_halved_money_amount_reads_as_its_twin_in_es_nl_and_after_a_written_count() {
    let mut failures = Vec::new();
    for (language, query, twin, amount, code) in [
        ("es", "5 euros y medio por hora", "5,5 euros por hora", "5.5", "EUR"),
        ("es", "cinco euros y medio por hora", "5,5 euros por hora", "5.5", "EUR"),
        ("es", "treinta y cinco euros y medio por hora", "35,5 euros por hora", "35.5", "EUR"),
        ("es", "5 dólares y medio por hora", "5,5 dólares por hora", "5.5", "USD"),
        ("es", "5 Euros Y Medio Por Hora", "5,5 Euros Por Hora", "5.5", "EUR"),
        ("nl", "3 euro en een half per uur", "3,5 euro per uur", "3.5", "EUR"),
        ("nl", "3 euro en half per uur", "3,5 euro per uur", "3.5", "EUR"),
        ("nl", "drie euro en een half per uur", "3,5 euro per uur", "3.5", "EUR"),
        ("en", "three dollars and a half per hour", "3.5 dollars per hour", "3.5", "USD"),
        ("en", "three dollars and a half an hour", "3.5 dollars an hour", "3.5", "USD"),
        ("en", "twenty-five dollars and a half per hour", "25.5 dollars per hour", "25.5", "USD"),
        // The half on the next line is still the money's half, as in `en`
        // after digits.
        ("es", "5 euros\ny medio por hora", "5,5 euros\npor hora", "5.5", "EUR"),
        ("nl", "3 euro\nen een half per uur", "3,5 euro\nper uur", "3.5", "EUR"),
        ("en", "three dollars\nand a half per hour", "3.5 dollars\nper hour", "3.5", "USD"),
    ] {
        let analyzer = analyzer(language);
        let money = Some((amount.to_owned(), Currency::parse(code).unwrap(), Some("h".to_owned())));
        let want = (vec![(true, QueryComparisonOp::Eq, money)], String::new());
        let got = shape(query, rows(&analyzer, query));
        let twin_got = shape(twin, rows(&analyzer, twin));
        if got != want || twin_got != want {
            failures.push(format!("{language} {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The amount of a twin: its first word.
fn decimal(twin: &str) -> String {
    twin.split(' ').next().unwrap().to_owned()
}

/// A written sign word before the count signs the halved rate, as it
/// signs the decimal twin.
#[test]
fn a_written_sign_before_a_halved_money_amount_reads_as_its_decimal_twin() {
    let usd = Currency::parse("USD").unwrap();
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for (query, twin, decimal) in [
        ("minus 5 dollars and a half per hour", "minus 5.5 dollars per hour", "-5.5"),
        ("negative 5 dollars and a half per hour", "negative 5.5 dollars per hour", "-5.5"),
        ("Minus 5 dollars and a half per hour", "minus 5.5 dollars per hour", "-5.5"),
        ("negative 0 dollars and a half per hour", "negative 0.5 dollars per hour", "-0.5"),
    ] {
        let money = Some((decimal.to_owned(), usd, Some("h".to_owned())));
        let want = (vec![(true, QueryComparisonOp::Eq, money)], String::new());
        let got = shape(query, rows(&analyzer, query));
        let twin_got = shape(twin, rows(&analyzer, twin));
        if got != want || twin_got != want {
            failures.push(format!("en {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// In `es` and `nl` the rate words after the half stay free text, as
/// they do after the decimal twin.
#[test]
fn a_rate_after_a_halved_money_amount_matches_its_twin_in_every_profile() {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("5 dollars and a half per hour", "5.5 dollars per hour"),
            ("more than 5 dollars and a half per hour", "more than 5.5 dollars per hour"),
        ] {
            let got = rows(&analyzer, query);
            let twin_got = rows(&analyzer, twin);
            let values = |(rows, free): &(Vec<Row>, String)| {
                (rows.iter().map(|(_, op, money)| (*op, money.clone())).collect::<Vec<_>>(), free.clone())
            };
            if values(&got) != values(&twin_got) {
                failures.push(format!("{language} {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half after a rate, a half after an amount that is no whole count
/// (a fraction or a scale), a half past a paragraph break and a half
/// before another unit or a percent word are unchanged: refused, or the
/// half and the rate words left apart from the money. A half after a
/// written hundred joins the money as it does with no rate after it, and
/// the rate words stay apart.
#[test]
fn neighbouring_forms_are_unchanged() {
    let mut failures = Vec::new();
    for (language, query, want_filters, want_free) in [
        ("en", "5 dollars per hour and a half", 0, "5 dollars per hour half"),
        ("en", "3.5 dollars and a half per hour", 0, "3.5 dollars half per hour"),
        ("en", "5 million dollars and a half per hour", 0, "5 million dollars half per hour"),
        ("en", "three hundred dollars and a half per hour", 1, "per hour"),
        ("en", "5 dollars\n\nand a half per hour", 1, "half per hour"),
        ("en", "5 dollars and\n\na half per hour", 1, "half per hour"),
        ("en", "5 dollars and a\n\nhalf per hour", 1, "half per hour"),
        ("en", "three dollars\n\nand a half per hour", 1, "half per hour"),
        ("en", "3 dollars and a half liter per hour", 2, "per hour"),
        ("en", "5 dollars and a half percent per hour", 2, "per hour"),
        ("es", "5 euros por hora y medio", 0, "5 euros hora medio"),
        ("es", "5,5 euros y medio por hora", 0, "5,5 euros medio hora"),
        ("es", "5 millones de euros y medio por hora", 0, "5 millones euros medio hora"),
        ("es", "5 euros\n\ny medio por hora", 1, "medio hora"),
        ("es", "5 euros y medio litro por hora", 2, "hora"),
        ("nl", "3 euro per uur en een half", 0, "3 euro per uur half"),
        ("nl", "3,5 euro en een half per uur", 0, "3,5 euro half per uur"),
        ("nl", "3 miljoen euro en een half per uur", 0, "3 miljoen euro half per uur"),
        ("nl", "honderd euro en een half per uur", 1, "per uur"),
        ("nl", "3 euro\n\nen een half per uur", 1, "half per uur"),
        ("nl", "3 euro en een half liter per uur", 2, "per uur"),
    ] {
        let (got, free) = rows(&analyzer(language), query);
        if got.len() != want_filters || free != want_free {
            failures.push(format!(
                "{language} {query:?}: got {got:?}, free {free:?}; want {want_filters} filters, free {want_free:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half that opens another unit's count is no hundredths of the money:
/// `5 euros y media docena` is 5 euros and half a dozen, not 5.06.
#[test]
fn a_half_before_another_units_count_is_no_hundredths() {
    let eur = Currency::parse("EUR").unwrap();
    let analyzer = analyzer("es");
    for (query, free) in
        [("5 euros y media docena", "media docena"), ("5 euros y media docena de huevos", "media docena huevos")]
    {
        let want = vec![("5 euros".to_owned(), QueryComparisonOp::Eq, Some(("5".to_owned(), eur, None)))];
        assert_eq!(rows(&analyzer, query), (want, free.to_owned()), "{query}");
    }
}

/// When `a`/`an` + time word is followed by a temporal reference (`ago`,
/// `earlier`, `later`, `before`, `after`, `prior`, `hence`), the half
/// stays with the temporal phrase instead of attaching to the money.
#[test]
fn a_temporal_reference_after_the_half_keeps_its_filter() {
    let usd = Currency::parse("USD").unwrap();
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for (query, want_second_surface) in [
        ("5 dollars and a half an hour ago", "half an hour ago"),
        ("5 dollars and half an hour ago", "half an hour ago"),
        ("5 dollars and a half a year earlier", "half a year"),
        ("5 dollars and a half an hour later", "half an hour"),
        ("5 dollars and a half an hour before", "half an hour"),
    ] {
        let (got, _) = rows(&analyzer, query);
        let first_ok =
            got.first() == Some(&("5 dollars".to_owned(), QueryComparisonOp::Eq, Some(("5".to_owned(), usd, None))));
        let second_ok =
            got.get(1).is_some_and(|(surface, _, money)| money.is_none() && surface.contains(want_second_surface));
        if got.len() != 2 || !first_ok || !second_ok {
            failures.push(format!(
                "en {query:?}: got {got:?}; want money 5 USD plus temporal filter containing {want_second_surface:?}"
            ));
        }
    }
    // A rate followed by an independent temporal clause still reads the rate.
    let (got, _) = rows(&analyzer, "5 dollars and a half an hour since yesterday");
    let rate_ok = got.first()
        == Some(&(
            "5 dollars and a half an hour".to_owned(),
            QueryComparisonOp::Eq,
            Some(("5.5".to_owned(), usd, Some("h".to_owned()))),
        ));
    if got.len() != 2 || !rate_ok || got[1].2.is_some() {
        failures.push(format!(
            "en \"5 dollars and a half an hour since yesterday\": got {got:?}; want rate 5.5 USD/h plus temporal filter"
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Negation words (`minus`, `menos`, `min`) preserve the negative sign on
/// halved money rates, matching their decimal twins.
#[test]
fn negation_words_keep_the_negative_sign_on_halved_money_rates() {
    let mut failures = Vec::new();
    for (language, query, twin, amount, code) in [
        ("en", "minus 3 dollars and a half per hour", "minus 3.5 dollars per hour", "-3.5", "USD"),
        ("en", "minus 0 dollars and a half per hour", "minus 0.5 dollars per hour", "-0.5", "USD"),
        ("es", "menos 0 euros y medio por hora", "menos 0,5 euros por hora", "-0.5", "EUR"),
        ("nl", "min 0 euro en een half per uur", "min 0,5 euro per uur", "-0.5", "EUR"),
        ("en", "minus three dollars and a half per hour", "minus 3.5 dollars per hour", "-3.5", "USD"),
        ("es", "menos 5 euros y medio por hora", "menos 5,5 euros por hora", "-5.5", "EUR"),
        ("es", "menos treinta y cinco euros y medio por hora", "menos 35,5 euros por hora", "-35.5", "EUR"),
        ("nl", "min 3 euro en een half per uur", "min 3,5 euro per uur", "-3.5", "EUR"),
        ("nl", "min drie euro en een half per uur", "min 3,5 euro per uur", "-3.5", "EUR"),
    ] {
        let analyzer = analyzer(language);
        let money = Some((amount.to_owned(), Currency::parse(code).unwrap(), Some("h".to_owned())));
        let want = (vec![(true, QueryComparisonOp::Eq, money)], String::new());
        let got = shape(query, rows(&analyzer, query));
        let twin_got = shape(twin, rows(&analyzer, twin));
        if got != want || twin_got != want {
            failures.push(format!("{language} {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Written counts of 100 or more that end in a count below 100 never
/// truncate to the trailing count.
#[test]
fn written_counts_at_least_one_hundred_never_truncate() {
    let mut failures = Vec::new();
    for (language, query, forbidden_amount) in [
        ("en", "one hundred and five dollars and a half per hour", "5.5"),
        ("en", "two hundred twenty-five dollars and a half per hour", "25.5"),
        ("en", "one hundred and twenty-five dollars and a half per hour", "25.5"),
        ("en", "one thousand five dollars and a half per hour", "5.5"),
        ("es", "ciento cinco euros y medio por hora", "5.5"),
        ("es", "ciento cinco euros y medio", "5.5"),
        ("es", "doscientos treinta y cinco euros y medio por hora", "35.5"),
        ("es", "dos mil cinco euros y medio por hora", "5.5"),
        ("nl", "honderd en drie euro en een half per uur", "3.5"),
        ("nl", "duizend en drie euro en een half per uur", "3.5"),
        ("nl", "tweehonderdvijfentwintig euro en een half per uur", "25.5"),
    ] {
        let (got, _) = rows(&analyzer(language), query);
        let truncated = got.iter().any(|(_, _, money)| {
            money.as_ref().is_some_and(|(amount, _, _)| {
                amount == forbidden_amount || amount == "5.5" && forbidden_amount == "25.5"
            })
        });
        if truncated {
            failures.push(format!("{language} {query:?}: silently truncated to {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Spanish written-count slash rates, bare halved amounts, and disjunctions
/// with `o` all trigger the grammar and preserve the half.
#[test]
fn spanish_written_slash_rates_bare_halves_and_disjunctions_read_the_half() {
    let eur = Currency::parse("EUR").unwrap();
    let analyzer = analyzer("es");
    let mut failures = Vec::new();
    for (query, twin, amount, per) in [
        ("cinco euros y medio/hora", "5,5 euros/hora", "5.5", "h"),
        ("cinco euros y medio/día", "5,5 euros/día", "5.5", "d"),
        ("treinta y cinco euros y medio/hora", "35,5 euros/hora", "35.5", "h"),
    ] {
        let money = Some((amount.to_owned(), eur, Some(per.to_owned())));
        let want = (vec![(true, QueryComparisonOp::Eq, money)], String::new());
        let got = shape(query, rows(&analyzer, query));
        let twin_got = shape(twin, rows(&analyzer, twin));
        if got != want || twin_got != want {
            failures.push(format!("es {query:?}: got {got:?}; twin {twin:?} got {twin_got:?}; want {want:?}"));
        }
    }
    let bare = shape("cinco euros y medio", rows(&analyzer, "cinco euros y medio"));
    let want_bare = (vec![(true, QueryComparisonOp::Eq, Some(("5.5".to_owned(), eur, None)))], String::new());
    if bare != want_bare {
        failures.push(format!("es \"cinco euros y medio\": got {bare:?}; want {want_bare:?}"));
    }
    let (got, _) = rows(&analyzer, "5 euros y medio o 6 euros");
    let want = vec![
        ("5 euros y medio".to_owned(), QueryComparisonOp::Eq, Some(("5.5".to_owned(), eur, None))),
        ("6 euros".to_owned(), QueryComparisonOp::Eq, Some(("6".to_owned(), eur, None))),
    ];
    if got != want {
        failures.push(format!("es \"5 euros y medio o 6 euros\": got {got:?}; want {want:?}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half before a percent word is half a percent, an amount of its own
/// next to the money, as it is with no rate rule: the money keeps its
/// whole count.
#[test]
fn a_half_before_a_percent_word_stays_with_the_percent() {
    let usd = Currency::parse("USD").unwrap();
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for word in ["percent", "percents", "percentage", "percentages"] {
        for half in ["a half", "half"] {
            let query = format!("5 dollars and {half} {word}");
            let (got, free) = rows(&analyzer, &query);
            let want = [
                ("5 dollars".to_owned(), QueryComparisonOp::Eq, Some(("5".to_owned(), usd, None))),
                (format!("{half} {word}"), QueryComparisonOp::Eq, None),
            ];
            if got != want || !free.is_empty() {
                failures.push(format!("en {query:?}: got {got:?}, free {free:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A percent sign after the half is a percent as the word is, though the
/// sign is no word: glued, spaced or on the next line, the money keeps
/// its whole count. A sign past a comma or a paragraph break is not the
/// half's, and there the money has its half.
#[test]
fn a_half_before_a_percent_sign_stays_with_the_percent() {
    let usd = Currency::parse("USD").unwrap();
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for (query, amount) in [
        ("5 dollars and a half %", "5"),
        ("5 dollars and a half%", "5"),
        ("5 dollars and half %", "5"),
        ("5 Dollars And A Half %", "5"),
        ("5 dollars and a half\n%", "5"),
        ("5 dollars and a half % per hour", "5"),
        ("5 dollars and a half, 3%", "5.5"),
        ("5 dollars and a half\n\n% of sales", "5.5"),
    ] {
        let (got, _) = rows(&analyzer, query);
        let money: Vec<_> = got.iter().filter_map(|(_, _, money)| money.clone()).collect();
        if money != [(amount.to_owned(), usd, None)] {
            failures.push(format!("en {query:?}: got {got:?}; want one money, {amount} USD"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A percent after the half is a percent in two words too (`per cent`,
/// `por ciento`, `por cien`), and the sign counts in Spanish and Dutch as
/// in English: the money keeps its whole count. The rate words that start
/// like a percent keep the half, and `por cien` before a unit is that
/// unit's count (a price per hundred grams), so there the money has its
/// half too.
#[test]
fn a_half_before_a_percent_in_two_words_or_in_es_and_nl_stays_with_the_percent() {
    let mut failures = Vec::new();
    for (language, query, amount, code, per) in [
        ("en", "5 dollars and a half per cent", "5", "USD", None),
        ("en", "5 dollars and a half Per Cent", "5", "USD", None),
        ("es", "5 euros y medio por ciento", "5", "EUR", None),
        ("es", "5 euros y medio por cien", "5", "EUR", None),
        ("es", "5 euros y medio Por Ciento", "5", "EUR", None),
        ("es", "5 euros y medio %", "5", "EUR", None),
        ("es", "5 euros y medio%", "5", "EUR", None),
        ("nl", "5 euro en een half %", "5", "EUR", None),
        ("nl", "5 euro en een half procent", "5", "EUR", None),
        ("en", "5 dollars and a half per hour", "5.5", "USD", Some("h")),
        ("es", "5 euros y medio por hora", "5.5", "EUR", Some("h")),
        ("es", "5 euros y medio por cien gramos", "5.5", "EUR", None),
        // After a sign the half is joined by the query alone.
        ("es", "5€ y medio por ciento", "5", "EUR", None),
        ("es", "5€ y medio por cien gramos", "5.5", "EUR", None),
        ("es", "5 euros y medio por\n\nciento de descuento", "5.5", "EUR", None),
        // Where the grammar does not join the half, the query's own check
        // of the unit after `por cien` decides.
        ("en", "5 euros y medio por cien gramos", "5.5", "EUR", None),
        ("nl", "5 euros y medio por cien gramos", "5.5", "EUR", None),
        ("es", "1 200 euros y medio por cien gramos", "1200.5", "EUR", None),
        ("nl", "5 euro en een half per uur", "5.5", "EUR", Some("h")),
    ] {
        let (got, _) = rows(&analyzer(language), query);
        let money: Vec<_> = got.iter().filter_map(|(_, _, money)| money.clone()).collect();
        let want = (amount.to_owned(), Currency::parse(code).unwrap(), per.map(str::to_owned));
        if money != [want] {
            failures.push(format!("{language} {query:?}: got {got:?}; want one money, {amount} {code} per {per:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The whole count a money surface starts with, as its decimal text.
fn surface_count(surface: &str) -> &str {
    match surface.split(' ').next().unwrap() {
        "five" | "cinco" => "5",
        "drie" => "3",
        digits => digits,
    }
}

/// A half that starts a count of its own (`half a dozen`, `a half
/// million`) is not the money's: the money keeps its whole count. An
/// article alone after the half does not start a count, so the rate of
/// `and a half an hour` still reads.
#[test]
fn a_half_that_starts_a_count_is_not_the_moneys() {
    let usd = Currency::parse("USD").unwrap();
    let mut failures = Vec::new();
    for query in [
        "5 dollars and half a dozen eggs",
        "5 dollars and a half dozen eggs",
        "5 dollars and half a million views",
        "5 dollars and a half million views",
        "5 dollars and a half thousand views",
    ] {
        let (got, _) = rows(&analyzer("en"), query);
        let whole = ("5 dollars".to_owned(), QueryComparisonOp::Eq, Some(("5".to_owned(), usd, None)));
        if got.first() != Some(&whole) || got.iter().skip(1).any(|(_, _, money)| money.is_some()) {
            failures.push(format!("en {query:?}: got {got:?}; want the money 5 USD and no other money"));
        }
    }
    let (got, _) = rows(&analyzer("en"), "5 dollars and a half a dozen hours");
    if got.first().and_then(|(_, _, money)| money.clone()) != Some(("5".to_owned(), usd, None)) {
        failures.push(format!("en \"5 dollars and a half a dozen hours\": got {got:?}; want the money 5 USD"));
    }
    // In Spanish and Dutch the count word stands right after the half.
    let eur = Currency::parse("EUR").unwrap();
    for (language, query, surface) in [
        ("es", "5 euros y medio millón de visitas", "5 euros"),
        ("es", "cinco euros y medio millón de visitas", "cinco euros"),
        ("nl", "3 euro en een half miljoen", "3 euro"),
        ("nl", "drie euro en een half miljoen", "drie euro"),
        ("en", "five dollars and a half dozen eggs", "five dollars"),
        ("en", "five dollars and half a dozen eggs", "five dollars"),
    ] {
        let (got, _) = rows(&analyzer(language), query);
        let code = if language == "en" { usd } else { eur };
        let whole = (surface.to_owned(), QueryComparisonOp::Eq, Some((surface_count(surface).to_owned(), code, None)));
        if got.first() != Some(&whole) || got.iter().skip(1).any(|(_, _, money)| money.is_some()) {
            failures.push(format!(
                "{language} {query:?}: got {got:?}; want the whole money {surface:?} and no other money"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A dash after the half joins it to what follows (`a half-hour`, `a
/// half-liter`, `a half - hour`, `half-price`): the half is no part of
/// the money, which keeps its whole count, and the half's own reading
/// stands as it does with no money before it. In `es` and `nl` the money
/// keeps its whole count too.
#[test]
fn a_dash_after_the_half_keeps_it_out_of_the_money() {
    let usd = Currency::parse("USD").unwrap();
    let mut failures = Vec::new();
    let en = analyzer("en");
    for (query, whole, other, free) in [
        ("5 dollars and a half-hour", "5", Some("a half-hour"), ""),
        ("5 dollars and half-hour", "5", Some("half-hour"), ""),
        ("5 dollars and a half-day", "5", Some("a half-day"), ""),
        ("5 dollars and a half-hour ago", "5", Some("a half-hour ago"), ""),
        ("10 dollars and a half-hour lunch", "10", Some("a half-hour"), "lunch"),
        ("5 dollars and a half-liter", "5", Some("a half-liter"), ""),
        ("5 dollars and a half-mile", "5", Some("a half-mile"), ""),
        ("5 dollars and a half - hour", "5", Some("a half - hour"), ""),
        ("5 dollars and a half-dozen eggs", "5", None, "half dozen eggs"),
        ("5 dollars and a half-price", "5", None, "half price"),
        ("5 dollars and a half-hearted", "5", None, "half hearted"),
        ("5 dollars and a half\u{2010}hour", "5", None, "half hour"),
        ("5 dollars and a half\u{2014}hour", "5", None, "half hour"),
        ("5 dollars and a half\n-hour", "5", Some("a half\n-hour"), ""),
    ] {
        let money = ("5 dollars".replace('5', whole), QueryComparisonOp::Eq, Some((whole.to_owned(), usd, None)));
        let want: Vec<Row> =
            [Some(money), other.map(|s| (s.to_owned(), QueryComparisonOp::Eq, None))].into_iter().flatten().collect();
        let got = rows(&en, query);
        let same = got.0.len() == want.len()
            && got.0.iter().zip(&want).all(|(g, w)| g.0 == w.0 && g.2 == w.2)
            && got.1 == free;
        if !same {
            failures.push(format!("en {query:?}: got {got:?}; want {want:?}, free {free:?}"));
        }
    }
    // A dash past a paragraph break, or with no word after it, is not the
    // half's: the money has its half. In `nl` the query's own half path
    // reads these, with no English grammar before it.
    for profile in ["en", "nl"] {
        let a = analyzer(profile);
        for query in [
            "5 dollars and a half\n\n- hour",
            "5 dollars and a half -\n\nhour",
            "5 dollars and a half -- thanks",
            "5 dollars and a half - ",
        ] {
            let (got, _) = rows(&a, query);
            if got.first().and_then(|(_, _, money)| money.clone()) != Some(("5.5".to_owned(), usd, None)) {
                failures.push(format!("{profile} {query:?}: got {got:?}; want the money 5.5 USD first"));
            }
        }
    }
    for profile in ["es", "nl"] {
        let a = analyzer(profile);
        for query in ["5 dollars and a half-liter", "5 dollars and a half-price", "5 dollars and a half\u{2014}hour"] {
            let (got, _) = rows(&a, query);
            let money: Vec<_> = got.iter().filter_map(|(_, _, money)| money.clone()).collect();
            if money != [("5".to_owned(), usd, None)] {
                failures.push(format!("{profile} {query:?}: got {got:?}; want one money, 5 USD"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
