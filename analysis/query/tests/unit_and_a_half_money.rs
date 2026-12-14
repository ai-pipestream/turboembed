//! Money with a half after its unit (`5 dollars and a half`, `5 euros y
//! medio`, `3 euro en een half`) is the amount and half of its unit: 5.5
//! dollars, as `5.5 dollars` reads. A half after an amount that is no
//! whole count of the unit (`3.5 dollars and a half`, `5 million dollars
//! and a half`) is refused, and a half that starts another unit or sits
//! after a paragraph break leaves the money before it as it is. One line
//! break between the unit and the half reads as a space.

use turbo_query::{Currency, Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// A filter as its surface, comparison, and for money its decimal and
/// currency.
type Row = (String, QueryComparisonOp, Option<(String, Currency)>);

/// Each filter of `query` with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let money = match &filter.payload {
                StructuredFilterPayload::Money { raw, .. } => Some((raw.decimal_text.clone(), raw.currency)),
                _ => None,
            };
            (filter.surface.clone(), filter.comparison, money)
        })
        .collect();
    (rows, plan.free_text)
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

fn usd() -> Currency {
    Currency::parse("USD").unwrap()
}

fn eur() -> Currency {
    Currency::parse("EUR").unwrap()
}

/// Each query is one money filter over all of it, with the amount and a
/// half of its unit, and no free text.
#[test]
fn money_with_a_half_after_its_unit_reads_the_half() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, decimal, currency) in [
            ("3 dollars and a half", "3.5", usd()),
            ("5 dollars and a half", "5.5", usd()),
            ("5 Dollars And A Half", "5.5", usd()),
            ("5 DOLLARS AND A HALF", "5.5", usd()),
            ("3 dollars and half", "3.5", usd()),
            ("3 USD and a half", "3.5", usd()),
            ("120 dollars and a half", "120.5", usd()),
            ("5 euros y medio", "5.5", eur()),
            ("5 euros y media", "5.5", eur()),
            ("3 euros  y medio", "3.5", eur()),
            ("3 euro en een half", "3.5", eur()),
            ("3 euro en half", "3.5", eur()),
            ("3 EURO EN EEN HALF", "3.5", eur()),
            ("3 dollars\nand a half", "3.5", usd()),
        ] {
            let (got, free) = rows(&analyzer, query);
            let want = vec![(query.to_owned(), QueryComparisonOp::Eq, Some((decimal.to_owned(), currency)))];
            if got != want || !free.is_empty() {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A comparison before the money bounds the amount with its half, as it
/// bounds the decimal: `more than 5 dollars and a half` is above 5.5.
#[test]
fn a_comparison_bounds_the_amount_with_its_half() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, twin) in [
            ("more than 5 dollars and a half", "more than 5.5 dollars"),
            ("less than 3 euros y medio", "less than 3.5 euros"),
        ] {
            let (got, free) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, twin);
            let values = |r: &[Row]| r.iter().map(|(_, op, m)| (*op, m.clone())).collect::<Vec<_>>();
            let whole = got.len() == 1 && query.ends_with(got[0].0.as_str()) && free.is_empty();
            if want.is_empty() || values(&got) != values(&want) || !whole {
                failures.push(format!(
                    "{language} {query:?}: got {got:?}, free {free:?}; want the values of {twin:?}: {want:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half after an amount that is no whole count of the unit right
/// before it has no one reading: it leaves no money filter, and the
/// whole query stays free text.
#[test]
fn a_half_after_a_fraction_or_a_scale_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for query in ["3.5 dollars and a half", "5 million dollars and a half", "3,5 euro en een half"] {
            let (got, free) = rows(&analyzer, query);
            let words = query.split(' ').filter(|w| !matches!(*w, "and" | "a" | "en" | "een")).collect::<Vec<_>>();
            if !got.is_empty() || words.iter().any(|w| !free.contains(w)) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A half that starts another unit, or one after a paragraph break or a
/// comma, leaves the money before it as the query's first part reads
/// alone.
#[test]
fn money_before_another_half_keeps_its_amount() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, first) in [
            ("3 dollars", "3 dollars"),
            ("3 dollars and a half liter", "3 dollars"),
            ("3 euros y medio litro", "3 euros"),
            ("3 euro en een half liter", "3 euro"),
            ("3 dollars\n\nand a half", "3 dollars"),
            ("3 dollars, and a half", "3 dollars"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let (want, _) = rows(&analyzer, first);
            if want.is_empty() || got.first() != want.first() {
                failures.push(format!("{language} {query:?}: got {got:?}; want first {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
