//! Dollar amounts with a written currency in both query APIs (#5125).
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn written_dollars_are_one_price_filter() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (surface, iso, value) in [
        ("minus $A1 200e2", "AUD", -120000.0),
        ("minus $A1 200.50e2", "AUD", -120050.0),
        ("minus $A0.00 and 50 cents", "AUD", -0.5),
        ("$A1 23 cents", "AUD", 1.23),
        ("minus $A４０", "AUD", -40.0),
        ("minus $A1'234.56", "AUD", -1234.56),
        ("minus $A1'234,56", "AUD", -1234.56),
        ("minus $US١٬٢٣٤٫٥٦", "USD", -1234.56),
        ("minus $A١\u{2009}٢٠٠٫٥٥ per hour", "AUD", -1200.55),
        ("minus $US١ ٢٣٤ ٥٦٧٫٨٩ per hour", "USD", -1234567.89),
        ("minus CDN$١\u{a0}٢٠٠٫٥٥", "CAD", -1200.55),
        ("minus $A١\u{202f}٢٠٠٫٥٥", "AUD", -1200.55),
        ("minus $A1'200", "AUD", -1200.0),
        ("minus $A１'２００", "AUD", -1200.0),
        ("minus $A1’200", "AUD", -1200.0),
        ("minus $A٤٠٫٥٠", "AUD", -40.5),
        ("minus CDN$٤٠٫٥٠", "CAD", -40.5),
        ("minus $A1'200 and a half", "AUD", -1200.5),
        ("minus $A١٬٢٠٠ and a half", "AUD", -1200.5),
        ("minus $A40 ５０ cents", "AUD", -40.5),
        ("minus $A４０ 5 cents", "AUD", -40.05),
        ("minus $A４０ 50 cents per hour", "AUD", -40.5),
        ("minus $A４０ and a half", "AUD", -40.5),
        ("minus $A０ and a half", "AUD", -0.5),
        ("minus $A１,２００ and a half", "AUD", -1200.5),
        ("minus Cdn$١,٢٠٠ and a half", "CAD", -1200.5),
        ("minus $A1 200．55", "AUD", -1200.55),
        ("minus $A１，２００．５０", "AUD", -1200.50),
        ("minus $A40.00 and ５０ cents", "AUD", -40.5),
        ("$US１００k", "USD", 100_000.0),
        ("minus $A４０k", "AUD", -40_000.0),
        ("negative CDN$٤٠", "CAD", -40.0),
        ("$A４０ and a half", "AUD", 40.5),
        ("$A٤٠ per hour", "AUD", 40.0),
        ("CDN$４０ per month", "CAD", 40.0),
        ("$A４０", "AUD", 40.0),
        ("$US٤٠", "USD", 40.0),
        ("CDN$４０", "CAD", 40.0),
        ("$A40 and a half", "AUD", 40.5),
        ("$US40 and a half", "USD", 40.5),
        ("CDN$40 per month", "CAD", 40.0),
        ("Cdn$40 per hour", "CAD", 40.0),
        ("$A40 per month", "AUD", 40.0),
        ("$US40 per hour", "USD", 40.0),
        ("$A40", "AUD", 40.0),
        ("$US40", "USD", 40.0),
        ("$US40 million", "USD", 40_000_000.0),
        ("CDN$40", "CAD", 40.0),
        ("Cdn$1,234.50", "CAD", 1234.5),
        ("A$40", "AUD", 40.0),
        ("US$40", "USD", 40.0),
        ("C$40", "CAD", 40.0),
    ] {
        let text = format!("books under {surface}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 1, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 1, "{text}");
        let price = &plan.filters[0];
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &price.payload else { panic!("{text}") };
        assert_eq!((raw.currency.as_str(), *amount_f64), (iso, value), "{text}");
        let unit = surface.split_once(" per ").map(|(_, unit)| if unit == "hour" { "h" } else { "mo" });
        assert_eq!(raw.per_unit(), unit, "{text}");
        assert_eq!(price.comparison, QueryComparisonOp::Lt);
        assert_eq!(&text[price.span.range()], &text[6..]);
        assert_eq!(&text[price.value_span.range()], surface);
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
        assert_eq!(plain.filters[0].surface, surface);
        assert_eq!(plan.free_text, "books");
        assert_eq!(plain.free_text, "books");
    }
}

#[test]
fn product_codes_are_not_dollar_prices() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for text in [
        "2024 catalog for part XCDN$40",
        "2024 catalog for part _CDN$40",
        "2024 catalog for part XUS$40",
        "_$A40",
        "(_$A40)",
        "_CDN$40",
        "(_Cdn$40)",
        "part 型号CDN$40",
        "part 型号Cdn$40",
        "part 型号CDN$40 per hour",
        "_$A40 per hour",
        "2024 catalog for part XCDN$40 per month",
        "2024 catalog for my part _$A40",
        "books under cdn$40 per month",
        "books under cDn$40 per month",
        "part _CDN$40 per hour",
        "part _AU$40 per hour",
        "part $A40_1",
        "part $US40_1",
        "part CDN$40_1 per hour",
        "part $A4４ per hour",
        "minus $A4０ and a half",
        "jobs under $A1,２00",
        "jobs under $A1'23",
        "jobs under $A1’23",
        "jobs under $A1,２30",
        "jobs under $A40٫٥٠ per hour",
        "jobs under $A1'２00",
        "jobs under $A١٬200",
        "jobs under $US1e２",
        "jobs under minus $A1 ２００",
        "jobs under minus $A40 and 5０ cents",
        "jobs under minus $A40 AND 5０ CENTS",
        "jobs under minus $A40 And 5０ cents",
        "jobs under minus $A40 and 5０ Cents",
        "jobs under minus $A1 200 ０００",
        "jobs under minus $A1 200.５５",
        "jobs under minus $A1 200 and 5０ cents",
        "jobs under minus $A1,200 And 5０ cents",
        "jobs under minus $A1'200 and 5０ cents",
        "jobs under $A1’２00",
        "jobs under $A40.５０ per hour",
        "jobs under $US４０.50",
        "jobs under Cdn$٤٠.５０",
        "jobs under CDN$4,0０0.50",
        "minus $A4.０1 and a half",
        "minus $A４0 per hour",
        "part 7$_A40",
        "part 7$É40",
        "part 9CDN$40",
        "part XCDN$40 per hour",
        "part XCDN$40",
        "part 7$A40",
        "part $A",
        "part CDN$",
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert!(
            !plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Money { .. })),
            "{text}: {:?}",
            plan.filters
        );
        assert!(!plain.filters.iter().any(|f| matches!(f.kind, FilterKind::Money(_))), "{text}: {:?}", plain.filters);
    }
}

#[test]
fn every_regional_dollar_rate_keeps_its_region() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    for (mark, currency) in turbo_numeric::money::DOLLAR_PREFIXES {
        let letters = std::str::from_utf8(&mark[..mark.len() - 1]).unwrap();
        for text in [
            format!("jobs under ${letters}40 per hour"),
            format!("jobs under {letters}$40 per hour"),
            format!("jobs under {letters}$ 40 per hour"),
        ] {
            let plan = query.analyze(&text).unwrap();
            assert_eq!(plan.free_text, "jobs", "{text}");
            assert_eq!(plan.filters.len(), 1, "{text}");
            let price = &plan.filters[0];
            let StructuredFilterPayload::Money { raw, .. } = &price.payload else { panic!("{text}") };
            assert_eq!((raw.currency, raw.per_unit()), (currency, Some("h")), "{text}");
            assert_eq!(price.comparison, QueryComparisonOp::Lt);
        }
    }
}

#[test]
fn rates_in_two_digit_scripts_keep_their_positions() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (first, second) in [("$A４０ per hour", "CDN$20 per hour"), ("CDN$20 per hour", "$A４０ per hour")] {
        let text = format!("under {first} and {second}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 2);
        assert_eq!(plain.filters.len(), 2);
        for (i, surface) in [first, second].into_iter().enumerate() {
            let price = &plan.filters[i];
            assert_eq!(&text[price.value_span.range()], surface);
            assert_eq!(plain.filters[i].surface, surface);
            let StructuredFilterPayload::Money { raw, .. } = &price.payload else { panic!("{text}") };
            assert_eq!(raw.per_unit(), Some("h"));
            assert_eq!(raw.currency.as_str(), if surface.starts_with('$') { "AUD" } else { "CAD" });
            assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()));
        }
    }
}

#[test]
fn a_service_acronym_stays_in_the_query() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for words in ["cloudflare CDN", "fast cdn"] {
        let text = format!("{words} $40 per month");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.free_text, words);
        assert_eq!(plain.free_text, words);
        assert_eq!(plan.filters.len(), 1);
        assert_eq!(plain.filters.len(), 1);
        let StructuredFilterPayload::Money { raw, .. } = &plan.filters[0].payload else { panic!("{text}") };
        assert_eq!((raw.currency.as_str(), raw.per_unit()), ("USD", Some("mo")));
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
        assert_eq!(plain.filters[0].surface, "$40 per month");
    }
}

#[test]
fn a_numeric_window_keeps_the_entire_price() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (surface, iso) in [("CDN$40", "CAD"), ("Cdn$40", "CAD"), ("CAN$40", "CAD"), ("A$40", "AUD"), ("$A40", "AUD")] {
        let text = format!("2024 catalog for job {surface}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.free_text, "catalog job", "{text}");
        assert_eq!(plain.free_text, "catalog job", "{text}");
        let prices: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Money { raw, .. } => {
                    Some((&text[f.value_span.range()], raw.currency.as_str()))
                }
                _ => None,
            })
            .collect();
        let plain_prices: Vec<_> = plain
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Money(raw) => Some((f.surface.as_str(), raw.currency.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(prices, [(surface, iso)], "{text}");
        assert_eq!(plain_prices, prices, "{text}");
    }
}

#[test]
fn a_number_before_a_regional_price_is_not_part_of_it() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (mark, expected) in turbo_numeric::money::DOLLAR_PREFIXES {
        let letters = std::str::from_utf8(&mark[..mark.len() - 1]).unwrap();
        for (words, remaining) in [("books 2024", "books"), ("tickets 2", "tickets 2")] {
            for surface in [format!("${letters}40"), format!("{letters}$40"), format!("${letters}40 per hour")] {
                let text = format!("{words} {surface}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                let prices: Vec<_> = plan
                    .filters
                    .iter()
                    .filter_map(|f| match &f.payload {
                        StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                            Some((&text[f.value_span.range()], raw.currency, *amount_f64))
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(prices, [(surface.as_str(), expected, 40.0)], "{text}");
                let other: Vec<_> = plain
                    .filters
                    .iter()
                    .filter_map(|f| match &f.kind {
                        FilterKind::Money(raw) => Some((f.surface.as_str(), raw.currency, raw.decimal_text.as_str())),
                        _ => None,
                    })
                    .collect();
                assert_eq!(other, [(surface.as_str(), expected, "40")], "{text}");
                assert_eq!(plan.free_text, remaining, "{text}");
                assert_eq!(plain.free_text, remaining, "{text}");
            }
        }
    }
}

#[test]
fn counts_years_and_signs_stay_on_their_own_side_of_a_price() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (prefix, surface, iso, value, rest) in [
        ("salary 100k ", "$A40", "AUD", 40.0, "salary 100k"),
        ("budget 5bn ", "$US40", "USD", 40.0, "budget 5bn"),
        ("model 2m ", "$A40", "AUD", 40.0, "model"),
        ("books 2024 ", "$A４０", "AUD", 40.0, "books"),
        ("books 2024 ", "$US٤٠", "USD", 40.0, "books"),
        ("16gb books 2024 ", "$４０", "USD", 40.0, "books"),
        ("books ", "minus $A４０ and a half", "AUD", -40.5, "books"),
        ("", "negative $US٤٠ and a half", "USD", -40.5, ""),
        ("", "minus CDN$４０ and a half", "CAD", -40.5, ""),
        ("", "minus $A４０", "AUD", -40.0, ""),
        ("", "minus $A４０ per hour", "AUD", -40.0, ""),
        ("", "minus $A４０ million", "AUD", -40_000_000.0, ""),
        ("", "$A４０ and ５０ cents", "AUD", 40.5, ""),
        ("", "minus $A４０ and ５０ cents", "AUD", -40.5, ""),
        ("", "minus $A４０ and 50 cents", "AUD", -40.5, ""),
        ("", "minus $A40 and ５０ cents", "AUD", -40.5, ""),
        ("", "minus CDN$٤٠ and ５０ cents", "CAD", -40.5, ""),
        ("books ", "minus $A40 and a half", "AUD", -40.5, "books"),
        ("", "negative $US40 and a half", "USD", -40.5, ""),
        ("tickets 2 ", "Cdn$40 and a half", "CAD", 40.5, "tickets 2"),
        ("tickets two ", "CAN$40 and a half", "CAD", 40.5, "tickets two"),
        ("books 2024 ", "CDN$40 and a half", "CAD", 40.5, "books"),
        ("tickets 2 ", "A$40 and a half", "AUD", 40.5, "tickets 2"),
        ("three hundred and ", "CDN$5 and a half", "CAD", 5.5, "three hundred"),
    ] {
        let text = format!("{prefix}{surface}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.free_text, rest, "{text}");
        assert_eq!(plain.free_text, rest, "{text}");
        let prices: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                    Some((&text[f.value_span.range()], raw.currency.as_str(), *amount_f64))
                }
                _ => None,
            })
            .collect();
        assert_eq!(prices, [(surface, iso, value)], "{text}");
        let values: Vec<_> = plain
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Money(raw) => {
                    Some((f.surface.as_str(), raw.currency.as_str(), raw.decimal_text.parse::<f64>().unwrap()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(values, prices, "{text}");
        for other in ["2024", "2m", "16gb"] {
            if prefix.contains(other) {
                assert!(plain.filters.iter().any(|f| f.surface == other), "{text}");
                assert!(plan.filters.iter().any(|f| &text[f.value_span.range()] == other), "{text}");
            }
        }
    }
}

#[test]
fn an_invalid_mixed_numeral_leaves_the_other_prices_alone() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for text in [
        "$US10 and minus $A1 200e２ and CAD 20",
        "$US10 and minus $A1\u{2009}200 ０００ and CAD 20",
        "$US10 and $A1,234,56 and CAD 20",
        "$US10 and minus $A1\u{2009}200'34 and CAD 20",
        "$US10 and minus $A1 200．５５ and CAD 20",
        "$US10 and minus $A40.00 and 5０ cents and CAD 20",
        "$US10 and $A1,２00 and CAD 20",
        "$US10 and $A40.５０ per hour and CAD 20",
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let surfaces: Vec<_> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Money { .. }))
            .map(|f| &text[f.value_span.range()])
            .collect();
        assert_eq!(surfaces, ["$US10", "CAD 20"], "{text}");
        let other: Vec<_> = plain
            .filters
            .iter()
            .filter(|f| matches!(f.kind, FilterKind::Money(_)))
            .map(|f| f.surface.as_str())
            .collect();
        assert_eq!(other, surfaces, "{text}");
    }
}

#[test]
fn a_following_count_is_separate_from_a_decimal_price_or_another_unit() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (surface, other, value) in [
        ("minus $A40", "and 5０ centimeters", -40.0),
        ("minus $A1.40", "２００ novels", -1.4),
        ("$US40.50", "２００ pages", 40.5),
        ("$US４０.５０", "200 pages", 40.5),
        ("$US40.50", "２００ USD", 40.5),
    ] {
        let text = format!("books under {surface} {other}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let price =
            plan.filters.iter().find(|f| &text[f.value_span.range()] == surface).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(price.comparison, QueryComparisonOp::Lt, "{text}");
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &price.payload else { panic!("{text}") };
        assert_eq!(*amount_f64, value, "{text}");
        assert!(
            plain.filters.iter().any(|f| f.surface == surface && f.kind == FilterKind::Money(raw.clone())),
            "{text}"
        );
    }
}

#[test]
fn regional_letters_do_not_turn_following_counts_into_cents_or_thousands() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (price, iso, amount, count) in [
        ("$A40k", "AUD", 40000.0, "2"),
        ("$A40M", "AUD", 40000000.0, "2"),
        ("$A40bn", "AUD", 40000000000.0, "2"),
        ("$A４０k", "AUD", 40000.0, "２"),
        ("$A40", "AUD", 40.0, "two"),
        ("minus CDN$40", "CAD", -40.0, "twenty-five"),
        ("$A40", "AUD", 40.0, "2"),
        ("$A40", "AUD", 40.0, "50"),
        ("$US40", "USD", 40.0, "2"),
        ("$US100", "USD", 100.0, "200"),
        ("$US１００", "USD", 100.0, "２００"),
        ("US$40", "USD", 40.0, "2"),
        ("A$40", "AUD", 40.0, "2"),
        ("CDN$40", "CAD", 40.0, "2"),
    ] {
        let text = format!("tickets {price} {count}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 1, "{text}");
        assert_eq!(plain.filters.len(), 1, "{text}");
        let f = &plan.filters[0];
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
        assert_eq!(&text[f.value_span.range()], price, "{text}");
        assert_eq!((raw.currency.as_str(), *amount_f64), (iso, amount), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
        assert_eq!(plain.filters[0].surface, price);
        assert_eq!(plan.free_text, format!("tickets {}", count.replace('-', " ")), "{text}");
        assert_eq!(plain.free_text, plan.free_text);
    }
}

#[test]
fn malformed_prices_do_not_leave_unsigned_or_partial_filters() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    let mut bad = vec![];
    for price in [
        "$A1,234,56",
        "$A1.2.3",
        "minus $A1.2.3",
        "minus CDN$1,234,56",
        "$A1 200．55",
        "$A1\u{2009}23",
        "$A1\u{2009}2345",
        "$US1,23",
        "$A5,50",
        "minus $A1\u{2009}200'34",
        "minus CDN$1\u{2009}200'34",
        "minus $A1\u{2009}200\u{66c}300",
        "minus $A1\u{a0}200’300",
        "minus $A1\u{202f}200\u{66c}300",
        "minus $A١\u{2009}٢٠٠\u{66c}٣٠٠",
        "minus $A１\u{2009}２００，３００",
        "minus $A1\u{2009}200'300",
        "minus $A1 200'34",
        "minus $A1\u{2009}200 ０００",
        "minus CDN$1\u{2009}200 ０００",
        "minus $US1\u{a0}200 ０００",
        "minus $A1\u{202f}200 ０００",
        "minus $A1\u{2009}200 000.５５",
        "minus $A1\u{2009}200 000．５５",
        "minus $A1e+２",
        "minus $A1e-２",
        "minus $A1\u{2009}200e+２",
        "minus $A1 200e２",
        "minus $A1 200e+２",
        "minus $A1 200E-２",
        "minus $A1 200.50e２",
        "minus $A1 200．５５",
        "minus CDN$1 200．５５",
        "minus $US1 200 000．５５",
        "minus $A40.00 and 5０ cents",
        "minus $A40.0 and 5０ cents",
        "minus $A40.00 5０ cents",
        "minus CDN$40.00 and 5０ cents",
        "minus $US40.00 and 5０ cents",
        "minus $A４０.００ and 5０ cents",
        "minus $A40 and 5.０ cents",
        "minus $A40 5.０ cents",
        "minus CDN$40 and 5.０ cents",
        "minus $US40 and 5,０0 cents",
        "minus $A４０ and 5.０ cents",
    ] {
        let text = format!("jobs under {price}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let one = plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Money { .. }));
        let two = plain.filters.iter().any(|f| matches!(f.kind, FilterKind::Money(_)));
        if one || two {
            bad.push((price, one, two));
        }
    }
    assert!(bad.is_empty(), "unexpected money (price, one-pass, profile): {bad:?}");
}

#[test]
fn negated_zero_never_makes_a_following_count_positive_cents() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (price, iso, count) in [
        ("minus $A0", "AUD", "2"),
        ("minus $US0", "USD", "50"),
        ("minus $A0.00", "AUD", "2"),
        ("negative $MX0.0", "MXN", "2"),
        ("minus $A０", "AUD", "５０"),
    ] {
        let text = format!("jobs under {price} {count}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 1, "{text}");
        assert_eq!(plain.filters.len(), 1, "{text}");
        let f = &plan.filters[0];
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
        assert_eq!((raw.currency.as_str(), *amount_f64), (iso, 0.0), "{text}");
        assert_eq!(&text[f.value_span.range()], price, "{text}");
        assert_eq!(f.comparison, QueryComparisonOp::Lt);
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
        assert_eq!(plain.filters[0].surface, price);
        assert_eq!(plan.free_text, format!("jobs {count}"), "{text}");
        assert_eq!(plain.free_text, plan.free_text);
    }
}

#[test]
fn a_separate_cent_price_does_not_turn_an_intervening_count_into_cents() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (price, iso, value, count) in [
        ("$A1", "AUD", 1.0, "23"),
        ("minus $A1", "AUD", -1.0, "23"),
        ("$A１", "AUD", 1.0, "２３"),
        ("-$A0", "AUD", 0.0, "2"),
        ("−$A0", "AUD", 0.0, "2"),
        ("-$A０", "AUD", 0.0, "５０"),
        ("-$US0", "USD", 0.0, "50"),
        ("-$A0.00", "AUD", 0.0, "2"),
        ("CDN$ 1", "CAD", 1.0, "23"),
        ("A$ 1", "AUD", 1.0, "23"),
        ("US$ 1", "USD", 1.0, "23"),
    ] {
        for neighbors in [false, true] {
            let core = format!("jobs under {price} {count} and 50 cents");
            let text = if neighbors { format!("$US10 and {core} and CAD 20") } else { core };
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let mut expected = vec![(price, iso, value), ("50 cents", "USD", 0.5)];
            if neighbors {
                expected.insert(0, ("$US10", "USD", 10.0));
                expected.push(("CAD 20", "CAD", 20.0));
            }
            assert_eq!(plan.filters.len(), expected.len(), "{text}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), expected.len(), "{text}");
            for ((f, other), (surface, iso, amount)) in plan.filters.iter().zip(&plain.filters).zip(expected) {
                let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
                assert_eq!((raw.currency.as_str(), *amount_f64), (iso, amount), "{text}");
                assert_eq!(&text[f.value_span.range()], surface, "{text}");
                assert_eq!(other.kind, FilterKind::Money(raw.clone()));
                assert_eq!(other.surface, surface);
            }
            assert_eq!(plan.free_text, format!("jobs {count}"), "{text}");
            assert_eq!(plain.free_text, plan.free_text);
        }
    }
}
