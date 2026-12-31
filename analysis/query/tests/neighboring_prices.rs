//! A query price must leave a neighboring amount to its own reader.
use turbo_query::{Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

#[test]
fn adding_a_price_preserves_the_standalone_measurement() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    // A shared unit or an unsupported comparison can leave part of the
    // count free. Never use it to multiply the preceding price by 1000.
    for count in [
        "500 1/2 kg",
        "500½ kg",
        "500 ½ kg",
        "500 and a half kg",
        "500 or 600 kg",
        "500+ kg",
        "500-600½ kg",
        "500‰",
        "500 to 600 kg",
    ] {
        for suffix in ["", " at 3pm", " or 1 200 USD"] {
            let rest = format!("{count}{suffix}");
            let text = format!("€40 {rest}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let base = query.analyze(&rest).unwrap();
            let other = profile.analyze(&rest).unwrap();
            assert_eq!(plan.filters[0].surface, "€40", "{text}");
            assert_eq!(plain.filters[0].surface, "€40", "{text}");
            assert_eq!(plan.filters[0].payload, query.analyze("€40").unwrap().filters[0].payload);
            assert_eq!(plain.filters[0].kind, profile.analyze("€40").unwrap().filters[0].kind);
            assert_eq!(plan.free_text, base.free_text, "{text}");
            assert_eq!(plain.free_text, other.free_text, "{text}");
            assert_eq!(
                plan.filters[1..].iter().map(|f| &f.payload).collect::<Vec<_>>(),
                base.filters.iter().map(|f| &f.payload).collect::<Vec<_>>(),
                "{text}"
            );
            assert_eq!(
                plain.filters[1..].iter().map(|f| &f.kind).collect::<Vec<_>>(),
                other.filters.iter().map(|f| &f.kind).collect::<Vec<_>>(),
                "{text}"
            );
        }
    }
}

#[test]
fn a_duration_after_a_detached_sign_leaves_the_price_with_its_subject() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for subject in ["hotels", "rent", "price:"] {
        for duration in ["3 hours", "3 1/2 hours", "500½ hours", "500 kg"] {
            let text = format!("{subject} 20 € {duration}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters.len(), 2, "{text}");
            assert_eq!(plain.filters.len(), 2, "{text}");
            assert_eq!(plan.filters[0].surface, "20 €");
            assert_eq!(plain.filters[0].surface, "20 €");
            assert_eq!(plan.filters[1].payload, query.analyze(duration).unwrap().filters[0].payload, "{text}");
            assert_eq!(plain.filters[1].kind, profile.analyze(duration).unwrap().filters[0].kind, "{text}");
            assert_eq!(plan.free_text, subject.trim_end_matches(':'));
            assert_eq!(plain.free_text, plan.free_text);
        }
    }
}

#[test]
fn each_grouped_price_uses_its_own_currency_sign() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    type Prices<'a> = &'a [(&'a str, &'a str, f64)];
    for (text, prices, free) in [
        ("iphone 15 999$会议", &[("999$", "USD", 999.0)] as Prices<'_>, "iphone 15 会 议"),
        ("$1 200 dollars", &[("$1 200 dollars", "USD", 1200.0)], ""),
        ("€1 200 euros", &[("€1 200 euros", "EUR", 1200.0)], ""),
        ("1 200€ 3 400€", &[("1 200€", "EUR", 1200.0), ("3 400€", "EUR", 3400.0)], ""),
        ("1 200$ 3 400€", &[("1 200$", "USD", 1200.0), ("3 400€", "EUR", 3400.0)], ""),
        ("20€ 40€", &[("20€", "EUR", 20.0), ("40€", "EUR", 40.0)], ""),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), prices.len(), "{text}");
        assert_eq!(plain.filters.len(), prices.len(), "{text}");
        for (i, &(surface, currency, amount)) in prices.iter().enumerate() {
            let f = &plan.filters[i];
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
            assert_eq!(
                (&text[f.value_span.range()], raw.currency.as_str(), *amount_f64),
                (surface, currency, amount),
                "{text}"
            );
            assert_eq!(plain.filters[i].surface, surface);
            assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()));
        }
        assert_eq!(plan.free_text, free);
        assert_eq!(plain.free_text, free);
    }
}

#[test]
fn the_price_and_measurement_each_keep_their_own_numeral() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (price, currency, amount, count) in [
        ("€1 234.50", "EUR", 1234.5, "1/2 kg"),
        ("€1 234,50", "EUR", 1234.5, "½ kg"),
        ("$A1 234.50", "AUD", 1234.5, "1/2 kg"),
        ("€40", "EUR", 40.0, "500.5 kg"),
        ("minus $A11", "AUD", -11.0, "234½ kg"),
        ("minus $A11", "AUD", -11.0, "234 1/16 kg"),
        ("$A11", "AUD", 11.0, "234 kg"),
        ("$US11", "USD", 11.0, "234 kg"),
        ("$１２０", "USD", 120.0, "500 mg"),
        ("$120", "USD", 120.0, "５００ mg"),
        ("$١٢٠", "USD", 120.0, "500 mg"),
        ("$120", "USD", 120.0, "٥٠٠ mg"),
        ("minus $40", "USD", -40.0, "５００ mg"),
        ("US$40", "USD", 40.0, "５００ mg"),
        ("$A１１", "AUD", 11.0, "234 kg"),
        ("$A11", "AUD", 11.0, "２３４ kg"),
    ] {
        for suffix in ["", " at 3pm"] {
            let text = format!("{price} {count}{suffix}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let n = 2 + usize::from(!suffix.is_empty());
            assert_eq!(plan.filters.len(), n, "{text}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), n, "{text}");
            let f = &plan.filters[0];
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
            assert_eq!(
                (&text[f.value_span.range()], raw.currency.as_str(), *amount_f64),
                (price, currency, amount),
                "{text}"
            );
            assert_eq!(plain.filters[0].surface, price);
            assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
            assert_eq!(plan.filters[1].payload, query.analyze(count).unwrap().filters[0].payload, "{text}");
            assert_eq!(plain.filters[1].kind, profile.analyze(count).unwrap().filters[0].kind, "{text}");
            assert!(plan.free_text.is_empty() && plain.free_text.is_empty(), "{text}");
        }
    }
    for text in ["$１２0 500 mg", "$１２０ 500"] {
        assert!(
            !query
                .analyze(text)
                .unwrap()
                .filters
                .iter()
                .any(|f| matches!(f.payload, StructuredFilterPayload::Money { .. }))
        );
        assert!(!profile.analyze(text).unwrap().filters.iter().any(|f| matches!(f.kind, FilterKind::Money(_))));
    }
}

#[test]
fn an_unlisted_product_description_does_not_multiply_a_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (base, price, amount, free) in [
        ("laptop under $900 512 nvme", "$900", 900.0, "laptop 512 nvme"),
        ("lego under $50 500 bricks", "$50", 50.0, "lego 500 bricks"),
        ("keyboard $70 104 keys", "$70", 70.0, "keyboard 104 keys"),
        ("monitor under $300 240 fps", "$300", 300.0, "monitor 240 fps"),
        ("hotel under €90 300 rooms", "€90", 90.0, "hotel 300 rooms"),
        ("headphones under $60 400 reviews", "$60", 60.0, "headphones 400 reviews"),
        ("gift ideas under $25 100 best", "$25", 25.0, "gift ideas 100 best"),
        ("under $5 000 budget", "$5 000", 5000.0, "budget"),
        ("under €12 500 cash", "€12 500", 12500.0, "cash"),
        ("budget 1 234€", "1 234€", 1234.0, "budget"),
        ("ps 5 499€", "499€", 499.0, "ps 5"),
        ("tv 55 499$", "499$", 499.0, "tv 55"),
        ("xbox 360 199$", "199$", 199.0, "xbox 360"),
        ("iphone 15 999$", "999$", 999.0, "iphone 15"),
        ("pack of 12 300$", "300$", 300.0, "pack 12"),
        ("packs of 12 300$", "300$", 300.0, "packs 12"),
        ("set of 12 300$", "300$", 300.0, "set 12"),
        ("group of 6 250€", "250€", 250.0, "group 6"),
        ("table for 6 250€", "250€", 250.0, "table 6"),
        ("lego $50 500 shipping boxes", "$50", 50.0, "lego 500 shipping boxes"),
        ("hotel under €90 300 available rooms", "€90", 90.0, "hotel 300 available rooms"),
        ("flights €80 200 refundable tickets", "€80", 80.0, "flights 200 refundable tickets"),
        ("tickets for 1 200$", "1 200$", 1200.0, "tickets"),
        ("ticket for 2 500$", "2 500$", 2500.0, "ticket"),
        ("room for 1 200€", "1 200€", 1200.0, "room"),
        ("booking for 2 500€", "2 500€", 2500.0, "booking"),
        ("in case of 1 200$ loss", "1 200$", 1200.0, "case loss"),
        ("in cases of 1 200$ loss", "1 200$", 1200.0, "cases loss"),
        ("in cases of 1 200 USD cash loss", "1 200 USD", 1200.0, "cases cash loss"),
        ("in cases of 1 200 USD tax fraud", "1 200 USD", 1200.0, "cases tax fraud"),
        ("in cases of 1 200 USD fee disputes", "1 200 USD", 1200.0, "cases fee disputes"),
        ("in cases of 1 200 USD price increases", "1 200 USD", 1200.0, "cases price increases"),
        ("in cases of 1 200 USD budget overruns", "1 200 USD", 1200.0, "cases budget overruns"),
        ("cases of 12 300$", "300$", 300.0, "cases 12"),
        ("sold in cases of 12 300$", "300$", 300.0, "sold cases 12"),
        ("wine sold in cases of 12 300 USD delivered", "300 USD", 300.0, "wine sold cases 12 delivered"),
        ("soda sold in cases of 24 150 USD", "150 USD", 150.0, "soda sold cases 24"),
        ("hotel under €90 300 available double rooms", "€90", 90.0, "hotel 300 available double rooms"),
        ("hotel under €90 300 available family rooms", "€90", 90.0, "hotel 300 available family rooms"),
        ("hotel under €90 300 available business rooms", "€90", 90.0, "hotel 300 available business rooms"),
        ("hotel under €90 300 available budget rooms", "€90", 90.0, "hotel 300 available budget rooms"),
        ("concert €80 200 refundable concert tickets", "€80", 80.0, "concert 200 refundable concert tickets"),
        ("under €90 300 available GB", "€90", 90.0, "300 available GB"),
        ("sold in cases of 12 300 USD", "300 USD", 300.0, "sold cases 12"),
        ("shipped in cases of 12 300 USD", "300 USD", 300.0, "shipped cases 12"),
        ("packed in cases of 12 300 USD", "300 USD", 300.0, "packed cases 12"),
        ("lego $50 500 shipping box labels", "$50", 50.0, "lego 500 shipping box labels"),
        ("hotel under €90 300 available hotel rooms", "€90", 90.0, "hotel 300 available hotel rooms"),
        ("flights €80 200 refundable airline tickets", "€80", 80.0, "flights 200 refundable airline tickets"),
        ("under $30 100 prepaid SIM cards", "$30", 30.0, "100 prepaid SIM cards"),
        ("under $30 100 prepaid overseas calling cards", "$30", 30.0, "100 prepaid overseas calling cards"),
        ("under $30 100 prepaid worldwide calling cards", "$30", 30.0, "100 prepaid worldwide calling cards"),
        ("flights €80 200 refundable overseas tickets", "€80", 80.0, "flights 200 refundable overseas tickets"),
        ("under $30 100 prepaid US SIM cards", "$30", 30.0, "100 prepaid US SIM cards"),
        ("under $30 100 prepaid UK SIM cards", "$30", 30.0, "100 prepaid UK SIM cards"),
        ("under $30 100 prepaid travel SIM cards", "$30", 30.0, "100 prepaid travel SIM cards"),
        ("hotel €90 300 available rooms", "€90", 90.0, "hotel 300 available rooms"),
        ("flights €80 200 available refundable tickets", "€80", 80.0, "flights 200 available refundable tickets"),
    ] {
        for suffix in ["", " at 3pm", " and €1 234"] {
            let text = format!("{base}{suffix}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let n = 1 + usize::from(!suffix.is_empty());
            assert_eq!(plan.filters.len(), n, "{text}");
            assert_eq!(plain.filters.len(), n, "{text}");
            let f = &plan.filters[0];
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
            assert_eq!((&text[f.value_span.range()], *amount_f64), (price, amount), "{text}");
            assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
            assert_eq!(plan.free_text, free, "{text}");
            assert_eq!(plain.free_text, free, "{text}");
        }
    }
}

#[test]
fn a_grouped_suffix_price_survives_unrelated_clauses() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for owner in ["salary", "fees", "salaries", "refund", "insurance", "tuition"] {
        for (price, currency) in [("1 200$", "USD"), ("1 200€", "EUR"), ("1 200£", "GBP")] {
            for suffix in ["", " at 3pm", " and €1 234"] {
                let text = format!("{owner} {price}{suffix}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                let n = 1 + usize::from(!suffix.is_empty());
                assert_eq!(plan.filters.len(), n, "{text}");
                assert_eq!(plain.filters.len(), n, "{text}");
                assert_eq!(plan.free_text, owner, "{text}");
                assert_eq!(plain.free_text, owner, "{text}");
                let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else {
                    panic!("{text}")
                };
                assert_eq!((raw.currency.as_str(), *amount_f64), (currency, 1200.0), "{text}");
                assert_eq!(&text[plan.filters[0].value_span.range()], price);
                assert_eq!(plain.filters[0].surface, price);
                assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
                if n > 1 {
                    assert_eq!(plan.filters[1].payload, query.analyze(suffix).unwrap().filters[0].payload, "{text}");
                    assert_eq!(plain.filters[1].kind, profile.analyze(suffix).unwrap().filters[0].kind, "{text}");
                }
            }
        }
    }
}

#[test]
fn calendar_and_price_qualifiers_keep_the_complete_group() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let check = |text: &str, amounts: &[f64]| {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let prices = plan
            .filters
            .iter()
            .flat_map(|f| match &f.payload {
                // One range holds both prices of `between $10 and $20`.
                StructuredFilterPayload::Money { amount_f64, upper, .. } => {
                    [Some(*amount_f64), upper.as_ref().map(|u| u.amount_f64)]
                }
                _ => [None, None],
            })
            .flatten()
            .collect::<Vec<_>>();
        let other = plain
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Money(m) => Some(m.decimal_text.parse::<f64>().unwrap()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(prices, amounts, "{text}");
        assert_eq!(other, amounts, "{text}");
    };
    for tail in [
        "on July 4 at 3pm",
        "on 12/25",
        "until Friday",
        "before noon",
        "after noon",
        "since 2020",
        "tax included at 3pm",
        "before tax at 3pm",
        "after tax at 3pm",
        "with tax",
        "without tax",
        "each at 3pm",
        "only at 3pm",
        "inclusive",
    ] {
        check(&format!("under €12 500 {tail}"), &[12500.0]);
        check(&format!("under $12 500.00 {tail}"), &[12500.0]);
        check(&format!("between $10 000 and $12 500 {tail}"), &[10000.0, 12500.0]);
    }
    for head in ["total", "minimum", "maximum", "laptop priced at", "costs", "exactly", "500 kg", "16 GB", "3 hours"] {
        check(&format!("{head} 1 234 € at 3pm"), &[1234.0]);
        check(&format!("{head} 1 234$ at noon"), &[1234.0]);
    }
    for head in ["paid", "rent", "for", "just", "only", "about", "around", "price of the", "售价", "precio", "vor"] {
        check(&format!("{head} 1 200€"), &[1200.0]);
    }
    for head in ["salary", "fee", "deposit", "worth", "value", "I spent"] {
        check(&format!("{head} 1 200$"), &[1200.0]);
    }
    for tail in [
        "apiece",
        "negotiable",
        "upfront",
        "available",
        "shipping included",
        "refundable",
        "guaranteed",
        "prepaid",
        "firm",
        "reduced",
        "dated July 4 at 3pm",
    ] {
        check(&format!("€12 500 {tail}"), &[12500.0]);
        check(&format!("under $12 500.00 {tail}"), &[12500.0]);
    }
    check("laptop 1 200 USD", &[1200.0]);
    check("laptop 1 200.50$", &[1200.5]);
    for link in [" or ", " and ", ", ", " to "] {
        check(&format!("hotels 1 200€{link}3 400€ per night"), &[1200.0, 3400.0]);
    }
    check("€12 500 im Dezember", &[12500.0]);
    check("house 1 200 000$", &[1200000.0]);
    check("house 1 200 000 USD", &[1200000.0]);
    check("1 200 EUR 3 400 EUR", &[1200.0, 3400.0]);
    check("1 200 USD 3 400 USD", &[1200.0, 3400.0]);
    check("hotels 1 200€ 3 400€ per night", &[1200.0, 3400.0]);
}

#[test]
fn consecutive_prices_keep_their_own_signs_codes_and_groups() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (head, first, code, amount) in [
        ("hotels 1 200€", "1 200€", "EUR", 1200.0),
        ("hotels 1 200 EUR", "1 200 EUR", "EUR", 1200.0),
        ("hotels 1 200 USD", "1 200 USD", "USD", 1200.0),
        ("table for 6 250€", "250€", "EUR", 250.0),
        ("xbox 360 199$", "199$", "USD", 199.0),
    ] {
        for (second, currency, value) in [
            ("3 400€", "EUR", 3400.0),
            ("3400€", "EUR", 3400.0),
            ("€3 400", "EUR", 3400.0),
            ("3 400 EUR", "EUR", 3400.0),
            ("3 400 USD", "USD", 3400.0),
            ("3400 USD", "USD", 3400.0),
            ("USD 3 400", "USD", 3400.0),
            ("$A3 400", "AUD", 3400.0),
            ("3 400 000 USD", "USD", 3400000.0),
            ("3 400$", "USD", 3400.0),
        ] {
            for tail in ["", " at 3pm", " per night"] {
                let text = format!("{head} {second}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                for (i, expected) in [(first, code, amount), (second, currency, value)].into_iter().enumerate() {
                    let f = &plan.filters[i];
                    let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else { panic!("{text}") };
                    assert_eq!((&text[f.value_span.range()], raw.currency.as_str(), *amount_f64), expected, "{text}");
                    assert_eq!(plain.filters[i].surface, expected.0, "{text}");
                    assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()), "{text}");
                }
            }
        }
    }
}

#[test]
fn another_paragraph_cannot_supply_a_price_or_its_sign() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for gap in ["\n\n", "\r\n\r\n", "\u{2029}", "\n\nor ", " or\n\n", " or \n\n"] {
        for second in ["€3 400", "3 400€", "EUR 3 400", "3 400 EUR"] {
            let text = format!("laptop 1 200${gap}{second}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters.len(), 1, "{text:?}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), 1, "{text:?}");
            assert_eq!(plan.filters[0].surface, second, "{text:?}");
            assert_eq!(plain.filters[0].surface, second, "{text:?}");
            assert_eq!(plan.filters[0].payload, query.analyze(second).unwrap().filters[0].payload);
            assert_eq!(plain.filters[0].kind, profile.analyze(second).unwrap().filters[0].kind);
            assert_eq!(plan.free_text, "laptop 1 200");
            assert_eq!(plain.free_text, "laptop 1 200");

            let text = format!("iphone 15 999${gap}{second}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters.len(), 2, "{text:?}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), 2, "{text:?}");
            for (i, price) in ["999$", second].into_iter().enumerate() {
                assert_eq!(plan.filters[i].surface, price, "{text:?}");
                assert_eq!(plain.filters[i].surface, price, "{text:?}");
                let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[i].payload else {
                    panic!("{text:?}")
                };
                let expected = if i == 0 { ("USD", 999.0) } else { ("EUR", 3400.0) };
                assert_eq!((raw.currency.as_str(), *amount_f64), expected, "{text:?}");
                assert_eq!(plain.filters[i].kind, FilterKind::Money(raw.clone()), "{text:?}");
            }
            assert_eq!(plan.free_text, "iphone 15");
            assert_eq!(plain.free_text, "iphone 15");
        }
    }
    for gap in [" ", "\n", "\t", "\u{a0}", "\u{202f}", " or "] {
        let text = format!("hotels 1 200${gap}3 400€");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text:?}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 2, "{text:?}");
        for (i, price) in ["1 200$", "3 400€"].into_iter().enumerate() {
            assert_eq!(plan.filters[i].surface, price, "{text:?}");
            assert_eq!(plain.filters[i].surface, price, "{text:?}");
        }
    }
}

#[test]
fn singular_and_plural_containers_leave_the_count_in_text() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for item in [
        "pack", "packs", "set", "sets", "group", "groups", "box", "boxes", "case", "cases", "bundle", "bundles", "lot",
        "lots", "batch", "batches",
    ] {
        for price in ["300$", "300 USD"] {
            for tail in ["", " at 3pm", " and €1 234"] {
                let text = format!("{item} of 12 {price}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.filters[0].surface, price, "{text}");
                assert_eq!(plain.filters[0].surface, price, "{text}");
                assert_eq!(plan.free_text, format!("{item} 12"));
                assert_eq!(plain.free_text, plan.free_text);
            }
        }
    }
}

#[test]
fn a_count_phrase_cannot_start_in_the_previous_paragraph() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (owner, link, amount, separate) in [
        ("table", "For", "1 200€", "200€"),
        ("room", "for", "1 200€", "1 200€"),
        ("booking", "for", "1 200€", "1 200€"),
        ("table", "for", "6 250€", "250€"),
        ("boxes", "of", "12 300 USD", "300 USD"),
        ("batches", "of", "12 300 USD", "300 USD"),
    ] {
        for gap in ["\n\n", "\r\n\r\n", "\n \n", "\u{2029}"] {
            let reference = format!("{amount} at 3pm");
            let base = query.analyze(&reference).unwrap();
            let other = profile.analyze(&reference).unwrap();
            for text in [format!("{owner}{gap}{link} {reference}"), format!("{owner} {link}{gap}{reference}")] {
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.free_text, owner, "{text:?}");
                assert_eq!(plain.free_text, owner, "{text:?}");
                assert_eq!(plan.filters.len(), 2, "{text:?}");
                assert_eq!(plain.filters.len(), 2, "{text:?}");
                for (i, surface) in [amount, "3pm"].into_iter().enumerate() {
                    assert_eq!(plan.filters[i].surface, surface, "{text:?}");
                    assert_eq!(plain.filters[i].surface, surface, "{text:?}");
                    assert_eq!(plan.filters[i].payload, base.filters[i].payload, "{text:?}");
                    assert_eq!(plain.filters[i].kind, other.filters[i].kind, "{text:?}");
                }
            }
        }
        for gap in [" ", "\n", "\r\n", "\t", "\u{a0}"] {
            let text = format!("{owner}{gap}{link} {amount} at 3pm");
            assert_eq!(query.analyze(&text).unwrap().filters[0].surface, separate, "{text:?}");
            assert_eq!(profile.analyze(&text).unwrap().filters[0].surface, separate, "{text:?}");
        }
    }
}

#[test]
fn a_shipping_condition_does_not_take_digits_from_the_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for terms in [
        "shipping included",
        "shipping not included",
        "delivery not included",
        "shipping worldwide",
        "shipping overseas",
        "shipping extra",
        "delivery extra",
        "available immediately",
        "shipping charges",
    ] {
        for price in ["$12 500", "$12 500.00"] {
            for tail in ["", " at 3pm", " and €1 234"] {
                let text = format!("under {price} {terms}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                let n = 1 + usize::from(!tail.is_empty());
                assert_eq!(plan.filters.len(), n, "{text}");
                assert_eq!(plain.filters.len(), n, "{text}");
                assert_eq!(plan.free_text, terms, "{text}");
                assert_eq!(plain.free_text, terms, "{text}");
                let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else {
                    panic!("{text}")
                };
                assert_eq!(
                    (&text[plan.filters[0].value_span.range()], raw.currency.as_str(), *amount_f64),
                    (price, "USD", 12500.0),
                    "{text}"
                );
                assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
                if n > 1 {
                    assert_eq!(plan.filters[1].payload, query.analyze(tail).unwrap().filters[0].payload, "{text}");
                    assert_eq!(plain.filters[1].kind, profile.analyze(tail).unwrap().filters[0].kind, "{text}");
                }
            }
        }
    }
}

#[test]
fn a_delivery_clause_or_loss_description_does_not_supply_a_count() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (words, free) in [
        ("shipping via UPS", "shipping via UPS"),
        ("delivery across state lines", "delivery across state lines"),
        ("available while supplies last", "available supplies last"),
        ("shipping extra outside city limits", "shipping extra outside city limits"),
        ("shipping available worldwide except islands", "shipping available worldwide except islands"),
        ("delivery usually takes two days", "delivery usually takes"),
        ("shipping typically takes 2 weeks", "shipping typically takes"),
        ("delivery takes 3 days", "delivery takes"),
        ("shipping extras included", "shipping extras included"),
        ("shipping surcharges included", "shipping surcharges included"),
    ] {
        for tail in ["", " at 3pm", " and €1 234"] {
            let text = format!("under $12 500 {words}{tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let reference = format!("under $12500 {words}{tail}");
            let base = query.analyze(&reference).unwrap();
            let other = profile.analyze(&reference).unwrap();
            assert_eq!(plan.free_text, free, "{text}");
            assert_eq!(plain.free_text, free, "{text}");
            assert_eq!(&text[plan.filters[0].value_span.range()], "$12 500", "{text}");
            assert_eq!(plan.filters.len(), base.filters.len(), "{text}");
            assert_eq!(plain.filters.len(), other.filters.len(), "{text}");
            for i in 0..base.filters.len() {
                assert_eq!(plan.filters[i].payload, base.filters[i].payload, "{text}");
                assert_eq!(plain.filters[i].kind, other.filters[i].kind, "{text}");
            }
        }
    }
}
