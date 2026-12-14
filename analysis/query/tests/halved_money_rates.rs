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
        ("5 dollars and a half\nper hour", "5.5 dollars\nper hour", "h"),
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
/// (a fraction, a scale or a hundred), a half on the next line and a half
/// before another unit are unchanged: refused, or the half and the rate
/// words left apart from the money.
#[test]
fn neighbouring_forms_are_unchanged() {
    let mut failures = Vec::new();
    for (language, query, want_filters, want_free) in [
        ("en", "5 dollars per hour and a half", 0, "5 dollars per hour half"),
        ("en", "3.5 dollars and a half per hour", 0, "3.5 dollars half per hour"),
        ("en", "5 million dollars and a half per hour", 0, "5 million dollars half per hour"),
        ("en", "three hundred dollars and a half per hour", 0, "three hundred dollars half per hour"),
        ("en", "5 dollars\nand a half per hour", 1, "half per hour"),
        ("en", "three dollars\nand a half per hour", 1, "half per hour"),
        ("en", "3 dollars and a half liter per hour", 2, "per hour"),
        ("es", "5 euros por hora y medio", 0, "5 euros hora medio"),
        ("es", "5,5 euros y medio por hora", 0, "5,5 euros medio hora"),
        ("es", "5 millones de euros y medio por hora", 0, "5 millones euros medio hora"),
        ("es", "5 euros\ny medio por hora", 1, "medio hora"),
        ("es", "5 euros y medio litro por hora", 2, "hora"),
        ("nl", "3 euro per uur en een half", 0, "3 euro per uur half"),
        ("nl", "3,5 euro en een half per uur", 0, "3,5 euro half per uur"),
        ("nl", "3 miljoen euro en een half per uur", 0, "3 miljoen euro half per uur"),
        ("nl", "honderd euro en een half per uur", 0, "honderd euro half per uur"),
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
