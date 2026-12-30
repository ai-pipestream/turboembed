//! A model number and a price can look like one space-grouped amount.
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

#[test]
fn no_hard_limit_for_two_ambiguous_numbers_after_an_unknown_product() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for product in [
        "laptop 1 200$",
        "earbuds 1 200€",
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
        ("planner for $18 365 daily entries", "$18", "USD", 18.0, None, "planner 365 entries"),
        ("planner for USD 18 365 daily", "USD 18", "USD", 18.0, None, "planner 365"),
        ("planner for under $18 365 daily", "$18", "USD", 18.0, None, "planner 365"),
        ("planner with $18 365 daily", "$18", "USD", 18.0, None, "planner 365"),
        ("planner $18 365 daily payments", "$18 365", "USD", 18365.0, None, "planner payments"),
        ("airpods 4 129$ and 1 000$ insurance", "1 000$", "USD", 1000.0, None, "airpods 4 129 insurance"),
        ("switch 2 449€, 1 200€ bundle", "1 200€", "EUR", 1200.0, None, "switch 2 449 bundle"),
        ("€12 500 in stock market", "€12 500", "EUR", 12500.0, None, "stock market"),
        ("€12 500 in inventory valuations", "€12 500", "EUR", 12500.0, None, "inventory valuations"),
        ("wine comes in cases of 12 300$ bottles", "300$", "USD", 300.0, None, "wine comes cases 12 bottles"),
        ("in cases of 1 200$ discount", "1 200$", "USD", 1200.0, None, "cases discount"),
        ("compensation in cases of 1 200$ fees", "1 200$", "USD", 1200.0, None, "compensation cases fees"),
        ("compensation in cases of 1 200$ tax", "1 200$", "USD", 1200.0, None, "compensation cases tax"),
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
fn a_hotel_quote_keeps_both_prices_across_grouping_styles() {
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

#[test]
fn signs_after_dates_clocks_and_models_can_open_grouped_rates() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for owner in ["12/25$", "12/25/2026$", "2024-10-12$", "3:15$", "2024 $", "2024 USD", "iphone 15$"] {
        for tail in ["per day", "at 3pm"] {
            let text = format!("{owner} 3 400 {tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let free = match owner {
                "2024 $" | "2024 USD" => "2024",
                "iphone 15$" => "iphone 15",
                _ => "",
            };
            assert_eq!(plan.free_text, free, "{text}");
            assert_eq!(plain.free_text, free, "{text}");
            let i = usize::from(free.is_empty());
            let n = 1 + i + usize::from(tail == "at 3pm");
            assert_eq!(plan.filters.len(), n, "{text}");
            assert_eq!(plain.filters.len(), n, "{text}");
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[i].payload else {
                panic!("{text}")
            };
            assert_eq!(
                (raw.currency.as_str(), *amount_f64, raw.per_unit()),
                ("USD", 3400.0, (tail == "per day").then_some("d")),
                "{text}"
            );
            assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()), "{text}");
            for (j, f) in plan.filters.iter().enumerate() {
                assert_eq!(f.surface, plain.filters[j].surface, "{text}");
                if j != i {
                    let expected = if j > i {
                        3600000
                    } else if owner == "3:15$" {
                        60000
                    } else {
                        86400000
                    };
                    let StructuredFilterPayload::Temporal(time) = &f.payload else { panic!("{text}") };
                    assert_eq!(time.duration_ms, Some(expected), "{text}");
                }
            }
        }
    }
}

#[test]
fn spaced_signs_leave_measurements_intact() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for owner in ["laptop 1 200", "laptop 800"] {
        for sign in ["$", "€"] {
            for count in ["3.4 kg", "3400 g", "3,400 g", "3 400 g", "16 GB", "512 GB"] {
                for tail in ["", " at 3pm"] {
                    let text = format!("{owner} {sign} {count}{tail}");
                    let plan = query.analyze(&text).unwrap();
                    let plain = profile.analyze(&text).unwrap();
                    let priced = owner.ends_with("800");
                    let free = if priced { "laptop" } else { owner };
                    assert_eq!(plan.free_text, free, "{text}");
                    assert_eq!(plain.free_text, free, "{text}");
                    let index = usize::from(priced);
                    assert_eq!(plan.filters.len(), index + 1 + usize::from(!tail.is_empty()), "{text}");
                    assert_eq!(plain.filters.len(), plan.filters.len(), "{text}");
                    assert_eq!(plan.filters[index].surface, count, "{text}");
                    assert_eq!(plain.filters[index].surface, count, "{text}");
                    if priced {
                        assert!(
                            matches!(plan.filters[0].payload, StructuredFilterPayload::Money { amount_f64: 800.0, .. }),
                            "{text}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn financial_terms_support_grouped_prices() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    let check = |text: &str, price: &str, value: f64| {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else { panic!("{text}") };
        assert_eq!((&text[plan.filters[0].value_span.range()], *amount_f64), (price, value), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
    };
    for head in ["invoice", "wages", "asking", "bill", "delivery", "shipping", "available", "hotels"] {
        check(&format!("{head} 1 200$"), "1 200$", 1200.0);
    }
    for tail in [
        "obo",
        "flat",
        "delivered",
        "overall",
        "altogether",
        "combined",
        "listed",
        "firm offers",
        "available discounts",
        "firm thanks",
        "refundable automatically renews",
        "cancellable",
    ] {
        check(&format!("under €12 500 {tail}"), "€12 500", 12500.0);
    }
}

#[test]
fn locations_and_descriptions_preserve_inventory_and_planner_counts() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (text, amount, free) in [
        ("usb cable under $10 100 in stock in Boston", 10.0, "usb cable 100 stock"),
        ("usb cable under $10 100 in inventory in Boston", 10.0, "usb cable 100 inventory"),
        ("usb cable under $10 100 in stock near me", 10.0, "usb cable 100 stock near"),
        ("usb cable under $10 100 in stock right now", 10.0, "usb cable 100 stock"),
        ("usb cable under $10 100 in stock free shipping", 10.0, "usb cable 100 stock free shipping"),
        ("planner $18 365 daily journal entries", 18.0, "planner 365 journal entries"),
        ("planner $18 365 daily calendar pages", 18.0, "planner 365 calendar pages"),
        ("planner $18 365 daily dated pages", 18.0, "planner 365 dated pages"),
        ("planner $18 365 daily writing prompts", 18.0, "planner 365 writing prompts"),
        ("planner $18 365 daily cash payments", 18365.0, "planner cash payments"),
        ("usb cable under $10 100 in stock Boston", 10.0, "usb cable 100 stock"),
        ("usb cable under $10 100 in stock fast shipping", 10.0, "usb cable 100 stock fast shipping"),
        ("usb cable under $10 100 in stock pickup today", 10.0, "usb cable 100 stock pickup"),
        ("usb cable under $10 100 in stock same day delivery", 10.0, "usb cable 100 stock day delivery"),
        ("usb cable under $10 100 in stock here", 10.0, "usb cable 100 stock"),
        ("usb cable under $10 100 in stock please", 10.0, "usb cable 100 stock please"),
        ("planner $18 365 daily budget pages", 18.0, "planner 365 budget pages"),
        ("planner $18 365 daily budget journal entries", 18.0, "planner 365 budget journal entries"),
        ("planner $18 365 daily expense tracking pages", 18.0, "planner 365 expense tracking pages"),
        ("planner $18 365 daily credit-card payments", 18365.0, "planner credit card payments"),
        ("planner $18 365 daily bonus payments", 18365.0, "planner bonus payments"),
        ("planner $18 365 daily card payments", 18365.0, "planner card payments"),
        ("planner $18 365 daily loan payments", 18365.0, "planner loan payments"),
        ("planner $18 365 daily business loan payments", 18365.0, "planner business loan payments"),
        ("€12 500 in inventory carrying costs", 12500.0, "inventory carrying costs"),
        ("€12 500 in inventory holding costs", 12500.0, "inventory holding costs"),
        ("€12 500 in inventory write-offs", 12500.0, "inventory write offs"),
        ("€12 500 in stock dividends", 12500.0, "stock dividends"),
        ("€12 500 in stock holdings", 12500.0, "stock holdings"),
        ("€12 500 in stock purchases", 12500.0, "stock purchases"),
        ("€12 500 in stock options", 12500.0, "stock options"),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else { panic!("{text}") };
        assert_eq!(*amount_f64, amount, "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(plan.free_text, free, "{text}");
        assert_eq!(plain.free_text, free, "{text}");
        if text.ends_with("Boston") || text.ends_with("right now") {
            assert_eq!(plan.filters.len(), 2, "{text}");
            assert_eq!(plain.filters.len(), 2, "{text}");
            assert!(text.ends_with(&plan.filters[1].surface), "{text}");
            assert_eq!(
                plain.filters[1].surface,
                if text.ends_with("Boston") { "Boston" } else { "right now" },
                "{text}"
            );
        }
    }
}

#[test]
fn an_adjacent_group_keeps_its_own_currency_or_duration() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for sep in [" ", "\u{a0}", "\u{202f}", "\u{2009}", ",", ""] {
        for mark in ["€", " USD"] {
            for (owner, link) in [("hotels", " "), ("prices", " and "), ("budgets", " or "), ("deposits", " to ")] {
                let second = format!("3{sep}400{mark}");
                let text = format!("{owner} 1 200€{link}{second} at 3pm");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                for (i, span) in ["1 200€", second.as_str(), "3pm"].into_iter().enumerate() {
                    assert_eq!(plan.filters[i].surface, span, "{text}");
                    assert_eq!(plain.filters[i].surface, span, "{text}");
                }
            }
        }
    }
    for (unit, ms) in [("seconds", 1000_i64), ("minutes", 60000), ("hours", 3600000), ("days", 86400000)] {
        for amount in [800, 999, 1000, 1200, 1999, 2000, 2024, 2999, 3000] {
            for tail in ["", " at 3pm"] {
                let text = format!("project {amount} $ 3 400 {unit}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.free_text, "project", "{text}");
                assert_eq!(plain.free_text, "project", "{text}");
                assert_eq!(plan.filters[0].surface, format!("{amount} $"), "{text}");
                assert_eq!(plan.filters[1].surface, format!("3 400 {unit}"), "{text}");
                let StructuredFilterPayload::Temporal(time) = &plan.filters[1].payload else { panic!("{text}") };
                assert_eq!(time.duration_ms, Some(3400 * ms), "{text}");
                assert_eq!(plain.filters[1].surface, plan.filters[1].surface);
                assert_eq!(plain.filters[1].kind, FilterKind::Temporal(time.clone()), "{text}");
            }
        }
    }
    for price in ["1999$", "2000€", "2024$"] {
        let text = format!("laptop {price} 3 400 g");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters[0].surface, price);
        assert_eq!(plain.filters[0].surface, price);
        assert_eq!(plan.filters[1].surface, "3 400 g");
        assert_eq!(plain.filters[1].surface, "3 400 g");
    }
}

#[test]
fn a_price_limit_and_an_ordinal_date_give_the_sign_to_different_numbers() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for lead in ["up to", "priced at", "from"] {
        for amount in [800, 1999] {
            for mark in ["$", " $", " €"] {
                let price = format!("{amount}{mark}");
                let text = format!("laptop {lead} {price} 3 400 g");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else {
                    panic!("{text}")
                };
                assert_eq!(*amount_f64, f64::from(amount), "{text}");
                assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
                assert_eq!(plan.filters[1].surface, "3 400 g", "{text}");
                assert_eq!(plain.filters[1].surface, "3 400 g", "{text}");
            }
        }
    }
    for (day, ordinal) in [("July 1", "st"), ("March 2", "nd"), ("December 23", "rd"), ("July 4", "th")] {
        for price in ["$ 3400", "$ 3,400"] {
            let text = format!("{day}{ordinal}, 2026 {price} hours");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let control = query.analyze(&format!("{day}, 2026 {price} hours")).unwrap();
            assert_eq!(plan.free_text, "hours", "{text}");
            assert_eq!(plain.free_text, "hours", "{text}");
            assert_eq!(plan.filters[0].payload, control.filters[0].payload, "{text}");
            assert_eq!(plan.filters[1].surface, price, "{text}");
            assert_eq!(plain.filters[1].surface, price, "{text}");
        }
    }
}

#[test]
fn store_policies_do_not_turn_the_stock_count_into_part_of_the_price() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for detail in [
        "free returns",
        "free returns today",
        "free returns within 30 days",
        "free delivery and returns",
        "free returns and delivery",
        "no sales tax",
        "no delivery fee",
        "best price",
        "price includes tax",
        "pay cash",
        "cash only",
        "sale ends today",
        "discount available",
        "cash only.",
        "cash only, pickup today",
        "credit cards accepted",
        "store credit accepted",
        "credit card only",
        "credit cards are accepted",
        "reserve now",
        "financing available",
        "financing is available",
        "easy returns",
        "returns accepted",
        "no-interest financing",
        "tax included",
        "shipping fees waived",
        "sales taxes included",
        "delivery charges excluded",
        "cash on delivery",
        "cash or credit",
        "returns welcome",
        "final sale",
        "sales tax applies",
        "delivery charges apply",
        "payment on delivery",
        "financing options available",
        "delivery options available",
        "payment options",
        "shipping costs included",
        "shipping costs are extra",
        "major credit cards accepted",
        "contactless payments accepted",
        "digital payments accepted",
        "all payment methods accepted",
        "Visa credit cards accepted",
        "monthly payments available",
        "interest-free financing available",
        "flexible payment options",
        "state sales tax included",
        "cash at pickup",
        "payment at pickup",
        "shipping fees may apply",
        "prices include tax",
    ] {
        let text = format!("usb cable under $10 100 in stock {detail}");
        let control = format!("usb cable under $10 100 units in stock {detail}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let base = query.analyze(&control).unwrap();
        let other = profile.analyze(&control).unwrap();
        assert_eq!(&text[plan.filters[0].value_span.range()], "$10", "{text}");
        assert_eq!(plain.filters[0].surface, "$10", "{text}");
        assert!(plan.free_text.starts_with("usb cable 100 stock"), "{text}");
        assert_eq!(plan.free_text, base.free_text.replace(" units", ""), "{text}");
        assert_eq!(plain.free_text, other.free_text.replace(" units", ""), "{text}");
        assert_eq!(plan.filters.len(), base.filters.len(), "{text}");
        assert_eq!(plain.filters.len(), other.filters.len(), "{text}");
        for i in 0..plan.filters.len() {
            assert_eq!(plan.filters[i].payload, base.filters[i].payload, "{text}");
            assert_eq!(plain.filters[i].kind, other.filters[i].kind, "{text}");
        }
    }
    for subject in [
        "inventory financing",
        "inventory adjustments",
        "stock returns",
        "inventory management costs",
        "inventory shipping costs",
        "inventory shipping expenses",
        "inventory shipping charges",
        "inventory shipping fees",
        "inventory pickup fees",
        "inventory delivery fees",
        "inventory delivery costs",
        "inventory delivery charges",
        "inventory surplus",
        "inventory liabilities",
        "inventory write-downs",
        "inventory write-offs",
        "inventory write downs",
        "inventory writeoffs",
        "inventory financing costs",
        "stock options available",
        "inventory losses included",
        "stock market losses included",
        "inventory valuation losses included",
        "inventory write-offs included",
        "inventory management costs included",
        "inventory adjustments included",
        "stock grants available",
        "stock index funds available",
        "stock trading fees included",
        "inventory holding costs included",
        "stock market gains available",
        "inventory financing costs included",
        "inventory shipping costs included",
        "stock sales included",
        "inventory financing required",
        "inventory financing charges waived",
        "stock market returns included",
        "inventory credit losses included",
        "stock option payments included",
        "inventory loans",
        "inventory insurance",
    ] {
        for tail in ["", " at 3pm"] {
            let text = format!("€12 500 in {subject}{tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters[0].surface, "€12 500", "{text}");
            assert_eq!(plain.filters[0].surface, "€12 500", "{text}");
            assert_eq!(plan.free_text, subject.replace('-', " "), "{text}");
            assert_eq!(plain.free_text, subject.replace('-', " "), "{text}");
        }
    }
}

#[test]
fn a_price_limit_can_stand_alone_and_a_reporting_verb_is_not_a_product() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for start in ["under", "usb cable under", "usb cable"] {
        for detail in ["financing available", "shipping costs included", "shipping fees included"] {
            let text = format!("{start} $10 100 in stock {detail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(&text[plan.filters[0].value_span.range()], "$10", "{text}");
            assert_eq!(plain.filters[0].surface, "$10", "{text}");
            assert!(plan.free_text.contains("100 stock"), "{text}");
            assert!(plain.free_text.contains("100 stock"), "{text}");
        }
    }
    for lead in ["records show", "report lists", "we paid", "we spent"] {
        for subject in
            ["inventory shipping costs", "inventory financing costs", "inventory delivery fees", "stock sales"]
        {
            let text = format!("{lead} €12 500 in {subject} included at 3pm");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters[0].surface, "€12 500", "{text}");
            assert_eq!(plain.filters[0].surface, "€12 500", "{text}");
            assert_eq!(plan.filters[1].surface, "3pm", "{text}");
            assert_eq!(plain.filters[1].surface, "3pm", "{text}");
            assert!(!plan.free_text.contains("500"), "{text}");
            assert!(!plain.free_text.contains("500"), "{text}");
        }
    }
}
