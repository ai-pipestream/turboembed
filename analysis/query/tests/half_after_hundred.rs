//! A half right after a hundred or a thousand may be half of the hundred
//! (`ciento y medio` is 150), so it has no reading, outside money as in
//! it (#4242): a quantity or a length with such a half is refused and
//! stays free text, in `en`, `es` and `nl`. After a million the half is
//! the million's, and after a count with no hundred, or after digits, it
//! is half of one.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// A filter as its surface, comparison and kind with its amount: a
/// quantity's decimal and unit, money's decimal and currency, a length's
/// milliseconds.
type Row = (String, QueryComparisonOp, String);

/// The filters and the free text of a query.
type Reading = (Vec<Row>, String);

/// Each filter of `query` with the free text left over.
fn rows(language: &str, query: &str) -> Reading {
    let plan = analyzer(language).analyze(query).unwrap();
    for pair in plan.filters.windows(2) {
        assert!(pair[0].span.end <= pair[1].span.start, "{query}: overlapping filters {:?}", plan.filters);
    }
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let amount = match &filter.payload {
                StructuredFilterPayload::Quantity { raw, .. } => format!("quantity {} {}", raw.decimal_text, raw.unit),
                StructuredFilterPayload::Money { raw, .. } => format!("money {} {}", raw.decimal_text, raw.currency),
                StructuredFilterPayload::Temporal(t) => format!("length {:?}", t.duration_ms),
                _ => "other".to_owned(),
            };
            (filter.surface.clone(), filter.comparison, amount)
        })
        .collect();
    (rows, plan.free_text)
}

fn check(cases: &[(&str, &str, Reading)]) {
    let mut failures = Vec::new();
    for (language, query, want) in cases {
        let got = rows(language, query);
        if &got != want {
            failures.push(format!("{language} {query:?}\n  got:  {got:?}\n  want: {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{} wrong:\n{}", failures.len(), failures.join("\n"));
}

fn free(text: &str) -> Reading {
    (Vec::new(), text.to_owned())
}

fn one(query: &str, op: QueryComparisonOp, amount: &str) -> Reading {
    (vec![(query.to_owned(), op, amount.to_owned())], String::new())
}

#[test]
fn a_half_after_a_hundred_has_no_reading_outside_money() {
    check(&[
        ("en", "a hundred and a half kilometers", free("hundred half kilometers")),
        ("en", "A Hundred And A Half Kilometers", free("Hundred Half Kilometers")),
        ("en", "a hundred and a half\nkilometers", free("hundred half kilometers")),
        ("en", "one hundred and a half km", free("one hundred half km")),
        ("en", "two hundred and a half kilometers", free("two hundred half kilometers")),
        ("en", "a hundred and half kilometers", free("hundred half kilometers")),
        ("en", "a hundred and one half kilometers", free("hundred one half kilometers")),
        ("en", "a hundred and one-half kilometers", free("hundred one half kilometers")),
        ("en", "a thousand and a half meters", free("thousand half meters")),
        ("en", "one hundred and a half percent", free("one hundred half percent")),
        ("en", "more than a hundred and a half kilometers", free("hundred half kilometers")),
        ("en", "a hundred and a half days", free("hundred half days")),
        ("en", "a hundred and one-half days", free("hundred one half days")),
        ("en", "a hundred and a half hours", free("hundred half hours")),
        ("nl", "honderd en een half kilometer", free("honderd half kilometer")),
        ("nl", "tweehonderd en een half kilometer", free("tweehonderd half kilometer")),
        ("nl", "duizend en een half meter", free("duizend half meter")),
        ("nl", "tweeduizend en een half meter", free("tweeduizend half meter")),
        ("nl", "honderdduizend en een half meter", free("honderdduizend half meter")),
        ("nl", "honderd en een half uur", free("honderd half uur")),
        ("nl", "tweehonderd en een half uur", free("tweehonderd half uur")),
        ("nl", "honderd en een halve dag", free("honderd halve dag")),
        ("nl", "honderd en een halve uur", free("honderd halve uur")),
        ("nl", "tweehonderd en een halve dag", free("tweehonderd halve dag")),
        ("nl", "over honderd en een half dag", free("honderd half dag")),
        ("es", "ciento y medio kilómetros", free("ciento medio kilómetros")),
        ("es", "mil y medio kilómetros", free("mil medio kilómetros")),
        // Money already has none.
        ("en", "a hundred and a half dollars", free("hundred half dollars")),
        ("nl", "tweehonderd en een half euro", free("tweehonderd half euro")),
    ]);
}

#[test]
fn a_half_after_a_million_a_count_or_digits_keeps_its_reading() {
    use QueryComparisonOp::Eq;
    check(&[
        (
            "en",
            "one million and a half kilometers",
            one("one million and a half kilometers", Eq, "quantity 1500000 km"),
        ),
        (
            "nl",
            "een miljoen en een half kilometer",
            one("een miljoen en een half kilometer", Eq, "quantity 1500000 km"),
        ),
        ("en", "one million and a half dollars", one("one million and a half dollars", Eq, "money 1500000 USD")),
        ("en", "three and a half kilometers", one("three and a half kilometers", Eq, "quantity 3.5 km")),
        ("en", "5 and a half kilometers", one("5 and a half kilometers", Eq, "quantity 5.5 km")),
        ("en", "100 and a half kilometers", one("100 and a half kilometers", Eq, "quantity 100.5 km")),
        ("en", "1,000 and a half meters", one("1,000 and a half meters", Eq, "quantity 1000.5 m")),
        ("en", "a hundred and fifty kilometers", one("a hundred and fifty kilometers", Eq, "quantity 150 km")),
        ("en", "three and a half days", one("three and a half days", Eq, "length Some(302400000)")),
    ]);
}
