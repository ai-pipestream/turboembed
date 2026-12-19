//! A half right after a hundred or a thousand may be half of the hundred
//! (`ciento y medio` is 150), so it has no reading, outside money as in
//! it (#4242): a quantity or a length with such a half is refused and
//! stays free text, in `en`, `es` and `nl`. After a million the half is
//! the million's, and after a count with no hundred, or after digits, it
//! is half of one. A half after the unit of a length counted with a
//! hundred or a scale (`a hundred days and a half`) has no reading
//! either, as in money.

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
        ("nl", "honderd en één half kilometer", free("honderd één half kilometer")),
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
        ("nl", "honderd en één half euro", free("honderd één half euro")),
        ("nl", "tweehonderd en één half euro", free("tweehonderd één half euro")),
    ]);
}

/// A half after the unit of a length counted with a hundred or a scale
/// has no reading, as in money (`three hundred dollars and a half`): it
/// may be half of the hundred. The comparison goes with the length.
#[test]
fn a_half_after_the_unit_of_a_hundred_has_no_reading_in_a_length() {
    check(&[
        ("en", "a hundred days and a half", free("hundred days half")),
        ("en", "one hundred days and a half", free("one hundred days half")),
        ("en", "two hundred days and a half", free("two hundred days half")),
        ("en", "a thousand hours and a half", free("thousand hours half")),
        ("en", "a hundred and one days and a half", free("hundred one days half")),
        ("en", "one million days and a half", free("one million days half")),
        ("en", "more than a hundred days and a half", free("hundred days half")),
        // A word after the half that is no unit of time does not make
        // the half its own (`of` and `in` are units in other grammars).
        ("en", "a hundred days and a half of work", free("hundred days half work")),
        ("en", "a hundred days and a half in total", free("hundred days half total")),
        // A unit of time after the half makes it that unit's half, as
        // after any count (`two days and a half months`).
        (
            "en",
            "a hundred days and a half months",
            (
                vec![("a half months".to_owned(), QueryComparisonOp::Eq, "length Some(1296000000)".to_owned())],
                "hundred days".to_owned(),
            ),
        ),
        ("es", "cien días y medio", free("cien días medio")),
        ("es", "ciento un días y medio", free("ciento días medio")),
        ("nl", "honderd dagen en een half", free("honderd dagen half")),
        ("nl", "honderd dagen en één half", free("honderd dagen één half")),
        ("nl", "tweehonderd dagen en een half", free("tweehonderd dagen half")),
        ("nl", "duizend uur en een half", free("duizend uur half")),
    ]);
}

/// A hundred or a scale that goes on into the count before a length, over
/// a joining word, a dash or both, holds the count as in money (`three
/// hundred - 5 dollars and a half`, `hundred and - 5 dollars and a
/// half`), so the half after the unit has no reading there either. A
/// paragraph break ends the count; with no half, or after a count with
/// no hundred, the length reads as before. A negation word keeps a
/// signed amount of money off the count, but a length holds no sign:
/// `minus 5 days and a half` reads the length with `minus` left over,
/// after a hundred too.
#[test]
fn a_hundred_that_goes_on_into_the_count_keeps_the_half_off_the_length() {
    use QueryComparisonOp::Eq;
    let length = |surface: &str, ms: u64, free: &str| -> Reading {
        (vec![(surface.to_owned(), Eq, format!("length Some({ms})"))], free.to_owned())
    };
    check(&[
        ("en", "a hundred - 5 days and a half", free("hundred 5 days half")),
        ("en", "a hundred-5 days and a half", free("hundred 5 days half")),
        ("en", "a hundred - - 5 days and a half", free("hundred 5 days half")),
        ("en", "in a hundred \u{2013} 5 days and a half", free("hundred 5 days half")),
        ("en", "three hundred and 5 days and a half", free("three hundred 5 days half")),
        ("es", "cien y 5 días y medio", free("cien 5 días medio")),
        ("es", "ciento - 5 días y medio", free("ciento 5 días medio")),
        ("nl", "honderd - 5 dagen en een half", free("honderd 5 dagen half")),
        ("en", "a hundred and - 5 days and a half", free("hundred 5 days half")),
        ("en", "a hundred and -5 days and a half", free("hundred 5 days half")),
        ("en", "three hundred and - - 5 hours and a half", free("three hundred 5 hours half")),
        ("es", "cien y - 5 días y medio", free("cien 5 días medio")),
        ("es", "cien y -5 días y medio", free("cien 5 días medio")),
        ("nl", "honderd en - 5 dagen en een half", free("honderd 5 dagen half")),
        ("nl", "honderd en -5 dagen en een half", free("honderd 5 dagen half")),
        ("en", "a hundred and\n\n5 days and a half", length("5 days and a half", 475_200_000, "hundred")),
        ("en", "a hundred -\n\n5 days and a half", length("5 days and a half", 475_200_000, "hundred")),
        ("en", "a hundred - 5 days", length("5 days", 432_000_000, "hundred")),
        ("en", "twenty - 5 days and a half", length("5 days and a half", 475_200_000, "twenty")),
        ("es", "cien y\n\n5 días y medio", length("5 días y medio", 475_200_000, "cien")),
        ("en", "a hundred and -\n\n5 days and a half", length("5 days and a half", 475_200_000, "hundred")),
        ("en", "twenty and - 5 days and a half", length("5 days and a half", 475_200_000, "twenty")),
        ("en", "hundred minus 5 days and a half", length("5 days and a half", 475_200_000, "hundred minus")),
        ("en", "minus 5 days and a half", length("5 days and a half", 475_200_000, "minus")),
        ("es", "cien menos 5 días y medio", length("5 días y medio", 475_200_000, "cien menos")),
    ]);
}

/// The refusal covers every time reading of such a length, not only the
/// length alone: one counted back from now and one counted ahead.
#[test]
fn a_half_after_a_hundred_moves_no_day_either() {
    check(&[
        ("en", "a hundred and a half days ago", free("hundred half days ago")),
        ("en", "in a hundred and a half days", free("hundred half days")),
        ("nl", "een maand en één half na vandaag", free("maand één half vandaag")),
        ("nl", "in 1 maand en één half", free("1 maand één half")),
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
        // After the unit, a half of one unit: digits, or a count with no
        // hundred. A half that opens the next unit is that unit's.
        ("en", "100 days and a half", one("100 days and a half", Eq, "length Some(8683200000)")),
        ("en", "three days and a half", one("three days and a half", Eq, "length Some(302400000)")),
        ("en", "twenty days and a half", one("twenty days and a half", Eq, "length Some(1771200000)")),
        ("en", "a hundred days and a half hour", one("a hundred days and a half hour", Eq, "length Some(8641800000)")),
        ("es", "tres días y medio", one("tres días y medio", Eq, "length Some(302400000)")),
        ("nl", "drie dagen en een half", one("drie dagen en een half", Eq, "length Some(302400000)")),
    ]);
}
