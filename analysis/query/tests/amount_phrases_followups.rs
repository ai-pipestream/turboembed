//! Follow-up cases for joiner bounds after a rejected range, shared scale
//! on bare numbers, descending ranges with codes or signs, and hyphenated
//! negations before range openers and rough words.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan};

use QueryComparisonOp::{Eq, Gte, Lte, Range};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn value(filter: &StructuredFilterPlan) -> String {
    let (one, upper, rough) = match &filter.payload {
        StructuredFilterPayload::Money { raw, upper, approximate, .. } => {
            let text = |m: &turbo_query::MoneyFilter| {
                let per = m.per.as_deref().map(|p| format!("/{p}")).unwrap_or_default();
                format!("{} {}{per}", m.decimal_text, m.currency.as_str())
            };
            (text(raw), upper.as_ref().map(|u| text(&u.raw)), *approximate)
        }
        StructuredFilterPayload::Quantity { raw, upper, approximate, .. } => {
            let text = |q: &turbo_query::QuantityFilter| format!("{} {}", q.decimal_text, q.unit);
            (text(raw), upper.as_ref().map(|u| text(&u.raw)), *approximate)
        }
        other => (format!("{other:?}").split(['(', ' ']).next().unwrap().to_owned(), None, false),
    };
    let upper = upper.map(|u| format!("..{u}")).unwrap_or_default();
    format!("{}{one}{upper}", if rough { "~" } else { "" })
}

type Case<'a> = (&'a str, &'a str, &'a [(&'a str, QueryComparisonOp, &'a str)], &'a str);

fn check(cases: &[Case<'_>]) {
    let mut analyzers: Vec<(&str, OnePassQueryAnalyzer)> = Vec::new();
    let mut wrong = Vec::new();
    for &(lang, query, want, free) in cases {
        if !analyzers.iter().any(|(l, _)| *l == lang) {
            analyzers.push((lang, analyzer(lang)));
        }
        let plan = analyzers.iter().find(|(l, _)| *l == lang).unwrap().1.analyze(query).unwrap();
        let values: Vec<String> = plan.filters.iter().map(value).collect();
        let got: Vec<_> = plan
            .filters
            .iter()
            .zip(&values)
            .map(|(f, v)| {
                assert_eq!(f.surface, query[f.span.range()], "{query}");
                assert!(f.span.start <= f.value_span.start && f.value_span.end <= f.span.end, "{query}");
                (f.surface.as_str(), f.comparison, v.as_str())
            })
            .collect();
        if got != want || plan.free_text != free {
            wrong.push(format!("{lang} {query:?}\n  got:  {got:?} {:?}\n  want: {want:?} {free:?}", plan.free_text));
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn upper_joiners_after_unrelated_numbers_or_amounts_stay_bounds() {
    #[rustfmt::skip]
    check(&[
        ("en", "iphone 15 up to $500", &[("up to $500", Lte, "500 USD")], "iphone 15"),
        ("en", "playstation 5 up to $400", &[("up to $400", Lte, "400 USD")], "playstation 5"),
        ("en", "table for 4 up to $200", &[("up to $200", Lte, "200 USD")], "table 4"),
        ("en", "room 5 up to 6 ft 2 in",
            &[("up to 6 ft 2 in", Lte, "6.1666666666666666666666666666666667 ft")], "room 5"),
        ("en", "100 - 200 up to 300 kg", &[("up to 300 kg", Lte, "300 kg")], "100 200"),
        ("en", "boeing 747 up to 25 kg", &[("up to 25 kg", Lte, "25 kg")], "boeing 747"),
        ("es", "iphone 15 hasta $500", &[("hasta $500", Lte, "500 USD")], "iphone 15"),
        ("nl", "iphone 15 tot €500", &[("tot €500", Lte, "500 EUR")], "iphone 15"),
        ("de", "iphone 15 bis $500", &[("bis $500", Lte, "500 USD")], "iphone 15"),
        ("en", "laptops $1000 up to 2 kg",
            &[("$1000", Eq, "1000 USD"), ("up to 2 kg", Lte, "2 kg")], "laptops"),
        ("en", "flight 500 km up to 20 kg",
            &[("500 km", Eq, "500 km"), ("up to 20 kg", Lte, "20 kg")], "flight"),
        ("en", "transfer $100 up to €50",
            &[("$100", Eq, "100 USD"), ("up to €50", Lte, "50 EUR")], "transfer"),
        ("es", "vuelos 200 euros hasta 10 kg",
            &[("200 euros", Eq, "200 EUR"), ("hasta 10 kg", Lte, "10 kg")], "vuelos"),
        ("nl", "pakket €10 tot 5 kg",
            &[("€10", Eq, "10 EUR"), ("tot 5 kg", Lte, "5 kg")], "pakket"),
        ("de", "paket 10 euro bis 5 kg",
            &[("10 euro", Eq, "10 EUR"), ("bis 5 kg", Lte, "5 kg")], "paket"),
    ]);
}

#[test]
fn bare_lower_numbers_with_a_shared_scale_do_not_collapse() {
    #[rustfmt::skip]
    check(&[
        ("en", "1 to 1 million dollars", &[("1 to 1 million dollars", Range, "1 USD..1000000 USD")], ""),
        ("en", "from 1 to 1 million dollars", &[("from 1 to 1 million dollars", Range, "1 USD..1000000 USD")], ""),
        ("en", "between 1 and 1 million dollars",
            &[("between 1 and 1 million dollars", Range, "1 USD..1000000 USD")], ""),
        ("en", "1-1 million dollars", &[("1-1 million dollars", Range, "1 USD..1000000 USD")], ""),
        ("en", "between 1 and $1 million", &[("between 1 and $1 million", Range, "1 USD..1000000 USD")], ""),
        ("en", "5 to 5 million dollars", &[("5 to 5 million dollars", Range, "5 USD..5000000 USD")], ""),
        ("en", "1-1k euros", &[("1-1k euros", Range, "1 EUR..1000 EUR")], ""),
        ("en", "5-5k euros", &[("5-5k euros", Range, "5 EUR..5000 EUR")], ""),
        ("de", "von 1 bis 1 Million Euro", &[("von 1 bis 1 Million Euro", Range, "1 EUR..1000000 EUR")], ""),
        ("en", "1 to 1 million kg", &[("1 to 1 million kg", Range, "1 kg..1000000 kg")], ""),
        ("en", "1 to 1 thousand kg", &[("1 to 1 thousand kg", Range, "1 kg..1000 kg")], ""),
        ("en", "1-1k kg", &[("1-1k kg", Range, "1 kg..1000 kg")], ""),
        ("en", "10 to 10 dollars", &[("10 to 10 dollars", Range, "10 USD..10 USD")], ""),
        ("en", "10-10 kg", &[("10-10 kg", Range, "10 kg..10 kg")], ""),
        ("en", "10 to 25 million dollars", &[("10 to 25 million dollars", Range, "10000000 USD..25000000 USD")], ""),
    ]);
}

#[test]
fn rejected_ranges_drop_joiner_bounds_despite_earlier_filters_codes_or_rough_words() {
    #[rustfmt::skip]
    check(&[
        ("es", "vuelos en mayo desde 25 hasta 10 kg",
            &[("mayo", QueryComparisonOp::Range, "Temporal"), ("10 kg", Eq, "10 kg")], "vuelos 25"),
        ("en", "flights tomorrow from 25 up to 10 kg",
            &[("tomorrow", QueryComparisonOp::Range, "Temporal"), ("10 kg", Eq, "10 kg")], "flights 25 up to"),
        ("en", "hotels $200 from 25 up to 10 kg",
            &[("$200", Eq, "200 USD"), ("10 kg", Eq, "10 kg")], "hotels 25 up to"),
        ("en", "from USD 7000 to USD 5000",
            &[("USD 7000", Eq, "7000 USD"), ("USD 5000", Eq, "5000 USD")], ""),
        ("en", "from USD 7000 up to USD 5000",
            &[("USD 7000", Eq, "7000 USD"), ("USD 5000", Eq, "5000 USD")], "up to"),
        ("es", "desde EUR 7000 hasta EUR 5000",
            &[("EUR 7000", Eq, "7000 EUR"), ("EUR 5000", Eq, "5000 EUR")], ""),
        ("en", "from 10 °C to -5 °C",
            &[("10 °C", Eq, "10 °C"), ("-5 °C", Eq, "-5 °C")], ""),
        ("es", "desde $7000 hasta unos $5000",
            &[("$7000", Eq, "7000 USD"), ("unos $5000", Eq, "~5000 USD")], ""),
        ("en", "from $7000 up to about $5000",
            &[("$7000", Eq, "7000 USD"), ("about $5000", Eq, "~5000 USD")], "up to"),
        // Ascending and already bounded controls keep their readings.
        ("en", "from USD 5000 to USD 7000", &[("from USD 5000 to USD 7000", Range, "5000 USD..7000 USD")], ""),
        ("en", "from -10 °C to 25 °C", &[("from -10 °C to 25 °C", Range, "-10 °C..25 °C")], ""),
        ("en", "from $7000 up to $5000",
            &[("$7000", Eq, "7000 USD"), ("$5000", Eq, "5000 USD")], "up to"),
        ("en", "min €50 up to €100", &[("min €50", Gte, "50 EUR"), ("up to €100", Lte, "100 EUR")], ""),
    ]);
}

#[test]
fn hyphenated_negations_before_from_and_rough_words_cancel_them() {
    for (lang, query, surface, val) in [
        ("en", "not-from $5000", "$5000", "5000 USD"),
        ("es", "no-desde $5000", "$5000", "5000 USD"),
        ("es", "nunca-a partir de 25 kg", "25 kg", "25 kg"),
        ("en", "not\u{2060}from $5000", "$5000", "5000 USD"),
        ("en", "not-about $5000", "$5000", "5000 USD"),
        ("es", "no-unos 25 kg", "25 kg", "25 kg"),
    ] {
        let plan = analyzer(lang).analyze(query).unwrap();
        assert_eq!(plan.filters.len(), 1, "{query}: {:?}", plan.filters);
        let f = &plan.filters[0];
        assert_eq!((f.surface.as_str(), f.comparison, value(f).as_str()), (surface, Eq, val), "{query}");
        assert_eq!(f.surface, query[f.span.range()], "{query}");
    }
    // A hyphen after a non-negation or a spaced/double hyphen does not glue a negation to `from`.
    check(&[
        ("es", "no-más de $5000", &[("no-más de $5000", Lte, "5000 USD")], ""),
        ("nl", "niet-meer dan 25 kg", &[("niet-meer dan 25 kg", Lte, "25 kg")], ""),
    ]);
}

/// An end with no unit takes all of a unit of two words. With a part of it
/// (`10 miles` of `10 nautical miles`) a range went up that goes down.
#[test]
fn a_unit_of_two_words_is_lent_whole() {
    #[rustfmt::skip]
    check(&[
        ("en", "10 to 10 square kilometers", &[("10 to 10 square kilometers", Range, "10 km²..10 km²")], ""),
        ("en", "1 to 1 square kilometer", &[("1 to 1 square kilometer", Range, "1 km²..1 km²")], ""),
        ("en", "10 to 10 cubic kilometers", &[("10 to 10 cubic kilometers", Range, "10 km³..10 km³")], ""),
        ("en", "10 to 10 square miles", &[("10 to 10 square miles", Range, "10 mi²..10 mi²")], ""),
        ("nl", "10 tot 10 vierkante kilometer", &[("10 tot 10 vierkante kilometer", Range, "10 km²..10 km²")], ""),
        ("en", "10 to 10 metric tons", &[("10 to 10 metric tons", Range, "10 t..10 t")], ""),
        ("en", "ten to ten metric tons", &[("ten to ten metric tons", Range, "10 t..10 t")], ""),
        ("en", "10 to 10 long tons", &[("10 to 10 long tons", Range, "10 long tn..10 long tn")], ""),
        ("en", "10 to 10 nautical miles", &[("10 to 10 nautical miles", Range, "10 nmi..10 nmi")], ""),
        ("en", "10.5 to 10 metric tons", &[("10 metric tons", Eq, "10 t")], "10.5"),
        ("en", "11 to 10 nautical miles", &[("10 nautical miles", Eq, "10 nmi")], "11"),
        ("en", "from 11 up to 10 nautical miles", &[("10 nautical miles", Eq, "10 nmi")], "11 up to"),
        ("en", "eleven to ten nautical miles", &[("ten nautical miles", Eq, "10 nmi")], "eleven"),
        ("en", "10 m2-25 m2", &[("10 m2-25 m2", Range, "10 m²..25 m²")], ""),
        // Number and scale words are no part of the unit.
        ("en", "five to ten nautical miles", &[("five to ten nautical miles", Range, "5 nmi..10 nmi")], ""),
        ("en", "5 to 10 thousand metric tons", &[("5 to 10 thousand metric tons", Range, "5000 t..10000 t")], ""),
        ("en", "1 to 1 million kg", &[("1 to 1 million kg", Range, "1 kg..1000000 kg")], ""),
    ]);
}

/// The words behind the second end of a range that goes down count, as
/// they do after `to` and `a`.
#[test]
fn a_rejected_range_keeps_the_words_behind_it() {
    #[rustfmt::skip]
    check(&[
        ("es", "desde $7000 hasta $5000 más o menos", &[("$7000", Eq, "7000 USD"), ("$5000 más o menos", Eq, "~5000 USD")], ""),
        ("es", "desde 25 hasta 10 kg más o menos", &[("10 kg más o menos", Eq, "~10 kg")], "25"),
        ("en", "from $7000 up to $5000 or so", &[("$7000", Eq, "7000 USD"), ("$5000 or so", Eq, "~5000 USD")], "up to"),
        ("nl", "van €7000 tot €5000 of zo", &[("€7000", Eq, "7000 EUR"), ("€5000 of zo", Eq, "~5000 EUR")], ""),
        ("es", "desde $7000 hasta $5000 o menos", &[("$7000", Eq, "7000 USD"), ("$5000 o menos", Lte, "5000 USD")], ""),
        ("en", "from $7000 up to $5000 or less", &[("$7000", Eq, "7000 USD"), ("$5000 or less", Lte, "5000 USD")], "up to"),
        ("en", "from $7000 up to $5000 max", &[("$7000", Eq, "7000 USD"), ("$5000 max", Lte, "5000 USD")], "up to"),
        ("es", "desde 25 hasta 10 kg como máximo", &[("10 kg como máximo", Lte, "10 kg")], "25"),
        ("en", "from $7000 up to $5000+", &[("$7000", Eq, "7000 USD"), ("$5000+", Gte, "5000 USD")], "up to"),
        ("es", "desde $7000 hasta $5000 o más", &[("$7000", Eq, "7000 USD"), ("$5000 o más", Gte, "5000 USD")], ""),
        ("en", "iphone 15 up to $500 or so", &[("up to $500 or so", Lte, "~500 USD")], "iphone 15"),
    ]);
}

/// Every phrase that names a first end opens a range, with all its words.
#[test]
fn a_range_takes_in_the_whole_opener() {
    #[rustfmt::skip]
    check(&[
        ("de", "ab 25 bis 10 kg", &[("10 kg", Eq, "10 kg")], "ab 25"),
        ("de", "ab 10 bis €20", &[("ab 10 bis €20", Range, "10 EUR..20 EUR")], ""),
        ("de", "ab 10 kg bis 25 kg", &[("ab 10 kg bis 25 kg", Range, "10 kg..25 kg")], ""),
        ("de", "ab 10-25 kg", &[("ab 10-25 kg", Range, "10 kg..25 kg")], ""),
        ("de", "Laptop ab €500", &[("ab €500", Gte, "500 EUR")], "Laptop"),
        ("en", "starting at $10 up to $20", &[("starting at $10 up to $20", Range, "10 USD..20 USD")], ""),
        ("en", "starting from 10 to 25 kg", &[("starting from 10 to 25 kg", Range, "10 kg..25 kg")], ""),
        ("es", "a partir de 10 hasta 25 kg", &[("a partir de 10 hasta 25 kg", Range, "10 kg..25 kg")], ""),
        ("fr", "à partir de 10 à 25 kg", &[("à partir de 10 à 25 kg", Range, "10 kg..25 kg")], ""),
        ("nl", "tussen de 10 en 25 kg", &[("tussen de 10 en 25 kg", Range, "10 kg..25 kg")], ""),
        ("nl", "pakket tussen de 10 en 25 kg", &[("tussen de 10 en 25 kg", Range, "10 kg..25 kg")], "pakket"),
    ]);
}
