//! A model number and a price can look like one space-grouped amount.
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

#[test]
fn no_hard_limit_for_two_ambiguous_numbers_after_an_unknown_product() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for product in [
        "laptop 1 200$",
        "hotels 1 200€",
        "airpods 4 129$",
        "switch 2 449€",
        "ipad 10 349$",
        "macbook air 13 999$",
        "galaxy s 24 899€",
        "office 365 100$",
        "fiat 500 800€",
        "nintendo switch 2 449€",
        "ryzen 7 300$",
        "surface pro 11 999$",
        "kindle 12 109€",
        "boeing 747 400$",
        "golf 8 500€",
    ] {
        for tail in ["", " at 3pm"] {
            let text = format!("{product}{tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let n = usize::from(!tail.is_empty());
            assert_eq!(plan.filters.len(), n, "{text}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), n, "{text}");
            let search = product.trim_end_matches(['$', '€']);
            assert_eq!(plan.free_text, search, "{text}");
            assert_eq!(plain.free_text, search, "{text}");
            if n > 0 {
                assert_eq!(plan.filters[0].surface, "3pm");
                assert_eq!(plain.filters[0].surface, "3pm");
            }
        }
    }
}

#[test]
fn explicit_prices_survive_the_product_ambiguity_check() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (input, span, code, value, unit, search) in [
        ("apartment 1 200€/month", "1 200€/month", "EUR", 1200.0, Some("mo"), "apartment"),
        ("apartment 1 200€ per month", "1 200€ per month", "EUR", 1200.0, Some("mo"), "apartment"),
        ("rental 1 200$ per day", "1 200$ per day", "USD", 1200.0, Some("d"), "rental"),
        ("rental 1 200$/day", "1 200$/day", "USD", 1200.0, Some("d"), "rental"),
        ("hotels 1 200$ per month", "1 200$ per month", "USD", 1200.0, Some("mo"), "hotels"),
        ("laptop 1 200$ and 50 cents", "1 200$ and 50 cents", "USD", 1200.5, None, "laptop"),
        ("laptop 1 200$ and fifty cents", "1 200$ and fifty cents", "USD", 1200.5, None, "laptop"),
        ("iphone 15 999$/month", "999$/month", "USD", 999.0, Some("mo"), "iphone 15"),
        ("iphone 15 999$ and 50 cents", "999$ and 50 cents", "USD", 999.5, None, "iphone 15"),
        ("ten per cent off 1 200€", "1 200€", "EUR", 1200.0, None, ""),
        ("10 percent off 1 200$", "1 200$", "USD", 1200.0, None, ""),
        ("ten percent off 1 200€", "1 200€", "EUR", 1200.0, None, ""),
        ("planner under $18 365 daily entries", "$18", "USD", 18.0, None, "planner 365 entries"),
        ("calendar below €18 365 daily", "€18", "EUR", 18.0, None, "calendar 365"),
        ("diary under $18 366 daily", "$18", "USD", 18.0, None, "diary 366"),
        ("planner USD 18 365 daily", "USD 18", "USD", 18.0, None, "planner 365"),
        ("planner EUR 18 365 daily", "EUR 18", "EUR", 18.0, None, "planner 365"),
        ("planner A$18 365 daily", "A$18", "AUD", 18.0, None, "planner 365"),
        ("planner US$18 365 daily", "US$18", "USD", 18.0, None, "planner 365"),
        ("office 365 100$ and $15 100 users", "$15", "USD", 15.0, None, "office 365 100 100 users"),
        ("office 365 100$ and $15 365 days", "$15", "USD", 15.0, None, "office 365 100"),
        ("airpods 4 129$ and $20 100 in stock", "$20", "USD", 20.0, None, "airpods 4 129 100 stock"),
        ("10% off 1 200$", "1 200$", "USD", 1200.0, None, ""),
        ("10% off 1 200€", "1 200€", "EUR", 1200.0, None, ""),
        ("laptop 2024 299$", "299$", "USD", 299.0, None, "laptop"),
        ("hotel 2026 300€", "300€", "EUR", 300.0, None, "hotel"),
        ("laptop 12345 299$", "299$", "USD", 299.0, None, "laptop 12345"),
        ("office 365 100$ and $15 tax", "$15", "USD", 15.0, None, "office 365 100 tax"),
        ("office 365 100$ $15 tax", "$15", "USD", 15.0, None, "office 365 100 tax"),
        ("airpods 4 129$ and €20 shipping", "€20", "EUR", 20.0, None, "airpods 4 129 shipping"),
        ("switch 2 449€ and $20 delivery", "$20", "USD", 20.0, None, "switch 2 449 delivery"),
        ("under $12 365 daily", "$12 365", "USD", 12365.0, None, ""),
        ("budget $12 366 daily", "$12 366", "USD", 12366.0, None, "budget"),
        ("planner $18 365 daily", "$18", "USD", 18.0, None, "planner 365"),
        ("usb cable under $10 100 in stock", "$10", "USD", 10.0, None, "usb cable 100 stock"),
    ] {
        for tail in ["", " at 3pm"] {
            let text = format!("{input}{tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let mut amounts = plan.filters.iter().filter_map(|f| match &f.payload {
                StructuredFilterPayload::Money { raw, amount_f64, .. } => {
                    Some((&text[f.value_span.range()], raw, *amount_f64))
                }
                _ => None,
            });
            let (surface, raw, amount) = amounts.next().unwrap_or_else(|| panic!("{text}"));
            assert!(amounts.next().is_none(), "{text}");
            assert_eq!((surface, raw.currency.as_str(), amount, raw.per_unit()), (span, code, value, unit), "{text}");
            let mut prices = plain.filters.iter().filter(|f| matches!(f.kind, FilterKind::Money(_)));
            let price = prices.next().unwrap_or_else(|| panic!("{text}"));
            assert!(prices.next().is_none(), "{text}");
            assert_eq!(price.kind, FilterKind::Money(raw.clone()), "{text}");
            assert_eq!(price.surface, span, "{text}");
            assert_eq!(plan.free_text, search, "{text}");
            assert_eq!(plain.free_text, search, "{text}");
            for token in ["10%", "ten per cent", "10 percent", "ten percent", "2024", "2026", "3pm"] {
                if text.contains(token) && !text.contains("daily") {
                    assert!(plan.filters.iter().any(|f| f.surface == token), "{text}");
                    assert!(plain.filters.iter().any(|f| f.surface == token), "{text}");
                }
            }
        }
    }
}

#[test]
fn paired_prices_use_the_parsed_value_of_the_second_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for sep in [",", " ", "\u{a0}", "\u{202f}", "\u{2009}", ""] {
        for second in [format!("€3{sep}400"), format!("3{sep}400€")] {
            for tail in ["", " at 3pm"] {
                let text = format!("hotels 1 200€ and {second}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.free_text, "hotels", "{text}");
                assert_eq!(plain.free_text, "hotels", "{text}");
                for (i, (span, value)) in [("1 200€", 1200.0), (second.as_str(), 3400.0)].into_iter().enumerate() {
                    let f = &plan.filters[i];
                    let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
                    assert_eq!(
                        (&text[f.value_span.range()], raw.currency.as_str(), *amount_f64),
                        (span, "EUR", value),
                        "{text}"
                    );
                    assert_eq!(plain.filters[i].surface, span, "{text}");
                    assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()), "{text}");
                }
            }
        }
    }
}

#[test]
fn a_grouped_count_cannot_supply_cents_to_the_preceding_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (text, spans, search) in [
        ("laptop 1 200$ 3 400 USDx", &[][..], "laptop 1 200 3 400 USDx"),
        ("office 365 100$ 1 200 widgets", &[], "office 365 100 1 200 widgets"),
        ("laptop 1 200$ 3 400 kg", &["3 400 kg"], "laptop 1 200"),
        ("laptop under 1 200 $ 3 400 kg", &["1 200 $", "3 400 kg"], "laptop"),
        ("laptop 1 200 $ 3 400 kg", &["3 400 kg"], "laptop 1 200"),
        ("laptop under 1 200$ 3 400 kg", &["1 200$", "3 400 kg"], "laptop"),
        ("laptop under 1 200$ 3400 kg", &["1 200$", "3400 kg"], "laptop"),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.free_text, search, "{text}");
        assert_eq!(plain.free_text, search, "{text}");
        assert_eq!(plan.filters.iter().map(|f| &text[f.value_span.range()]).collect::<Vec<_>>(), spans, "{text}");
        assert_eq!(plain.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>(), spans, "{text}");
    }
}
