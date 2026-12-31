//! A grouped price and the duration or date next to it keep their own spans.
use turbo_query::{Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

#[test]
fn prices_before_a_slash_pair_keep_every_group_and_their_sign() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (text, price, code, value, time, free) in [
        ("under €1 200 3/4 at 3pm", "€1 200", "EUR", 1200.0, "3/4 at 3pm", ""),
        ("minus £1 200 1/2", "minus £1 200", "GBP", -1200.0, "", "1 2"),
        ("minus €12 500 12/25", "minus €12 500", "EUR", -12500.0, "12/25", ""),
        ("₹1 200 5/6 at 3pm", "₹1 200", "INR", 1200.0, "5/6 at 3pm", ""),
        ("¥1 200 3/4 at 3pm", "¥1 200", "JPY", 1200.0, "3/4 at 3pm", ""),
        ("€ 1 200 3/4 at 3pm", "€ 1 200", "EUR", 1200.0, "3/4 at 3pm", ""),
        ("$1 200 12/25", "$1 200", "USD", 1200.0, "12/25", ""),
        ("$1 200 3 1/2 hours", "$1 200", "USD", 1200.0, "3 1/2 hours", ""),
        ("$1 200 3/4 per hour", "$1 200 3/4 per hour", "USD", 1200.75, "", ""),
        ("€1 200 3/4 per hour", "€1 200 3/4 per hour", "EUR", 1200.75, "", ""),
        ("-1 234$ 12/25", "-1 234$", "USD", -1234.0, "12/25", ""),
        ("1 234$ 1/16", "1 234$", "USD", 1234.0, "1/16", ""),
        ("1 234£ 12/25 at 3pm", "1 234£", "GBP", 1234.0, "12/25 at 3pm", ""),
        ("-1 234.50$ 3 1/2 hours", "-1 234.50$", "USD", -1234.5, "3 1/2 hours", ""),
        ("$A1 234 3 1/2 hours", "$A1 234", "AUD", 1234.0, "3 1/2 hours", ""),
        ("1 234 € 3 1/2 hours", "1 234 €", "EUR", 1234.0, "3 1/2 hours", ""),
        ("1 234 $ 3 1/2 hours", "1 234 $", "USD", 1234.0, "3 1/2 hours", ""),
        ("20$ 3 1/2 hours会议", "20$", "USD", 20.0, "3 1/2 hours", "会 议"),
        ("1 234 € 1/2 hour ago", "1 234 €", "EUR", 1234.0, "1/2 hour ago", ""),
        ("1 234 € 3/4 hours ago", "1 234 €", "EUR", 1234.0, "3/4 hours ago", ""),
        ("under 20.50 € 12/25", "20.50 €", "EUR", 20.5, "12/25", ""),
        ("under 20,50 € 12/25", "20,50 €", "EUR", 20.5, "12/25", ""),
        ("under 1,200 € 12/25", "1,200 €", "EUR", 1200.0, "12/25", ""),
        ("under 20.50 € 1/2 kg", "20.50 €", "EUR", 20.5, "1/2 kg", ""),
        ("under -20 € 12/25 at 3pm", "-20 €", "EUR", -20.0, "12/25 at 3pm", ""),
        ("−20 € 12/25", "−20 €", "EUR", -20.0, "12/25", ""),
        ("under 20 € 12/25", "20 €", "EUR", 20.0, "12/25", ""),
        ("under 20 € 12/25/2026", "20 €", "EUR", 20.0, "12/25/2026", ""),
        ("under 20 € 1/2 hour ago", "20 €", "EUR", 20.0, "1/2 hour ago", ""),
        ("under 20 € 1/2 kg", "20 €", "EUR", 20.0, "1/2 kg", ""),
        ("under EUR 12 500 3/4 at 3pm", "EUR 12 500", "EUR", 12500.0, "3/4 at 3pm", ""),
        ("under EUR 12 500 1/2 hours", "EUR 12 500", "EUR", 12500.0, "1/2 hours", ""),
        ("under EUR 20 1/2 hours", "EUR 20", "EUR", 20.0, "1/2 hours", ""),
        ("under EUR 12 500 1/2 per hour", "EUR 12 500 1/2 per hour", "EUR", 12500.5, "", ""),
        ("under 20 € 12/25 at 3pm", "20 €", "EUR", 20.0, "12/25 at 3pm", ""),
        ("under 20 EUR 12/25 at 3pm", "20 EUR", "EUR", 20.0, "12/25 at 3pm", ""),
        ("under 20 € 12/25/2026 at 3pm", "20 €", "EUR", 20.0, "12/25/2026 at 3pm", ""),
        ("20 € 3/4 at 3pm", "20 €", "EUR", 20.0, "3/4 at 3pm", ""),
        ("1 234 € 12/25", "1 234 €", "EUR", 1234.0, "12/25", ""),
        ("1 234 € 10:30", "1 234 €", "EUR", 1234.0, "10:30", ""),
        ("1 234 € 3 1/2 kg", "1 234 €", "EUR", 1234.0, "3 1/2 kg", ""),
        ("€ 500½ per hour", "€ 500½ per hour", "EUR", 500.5, "", ""),
        ("20 € 500½ hours", "20 €", "EUR", 20.0, "500½ hours", ""),
        ("20 € 500 ½ hours", "20 €", "EUR", 20.0, "500 ½ hours", ""),
        ("20 € 500¼ hours ago", "20 €", "EUR", 20.0, "500¼ hours ago", ""),
        ("20 € 500 ¾ hours", "20 €", "EUR", 20.0, "500 ¾ hours", ""),
        ("20 € 500 and a half hours", "20 €", "EUR", 20.0, "500 and a half hours", ""),
        ("20 € 500 and a quarter hours", "20 €", "EUR", 20.0, "500 and a quarter hours", ""),
        ("20 € 500 1/2 hours", "20 €", "EUR", 20.0, "500 1/2 hours", ""),
        ("20 € 3 hours", "20 €", "EUR", 20.0, "3 hours", ""),
        ("20 € 3 1/2 hours", "20 €", "EUR", 20.0, "3 1/2 hours", ""),
        ("1,234 € 3 hours", "1,234 €", "EUR", 1234.0, "3 hours", ""),
        ("20 € 3 1/2 kg", "20 €", "EUR", 20.0, "3 1/2 kg", ""),
        ("1 234 € 3 hours", "1 234 €", "EUR", 1234.0, "3 hours", ""),
        ("1 234 USD 3 1/2 hours", "1 234 USD", "USD", 1234.0, "3 1/2 hours", ""),
        ("-1 234$ 3 1/2 hours", "-1 234$", "USD", -1234.0, "3 1/2 hours", ""),
        ("20 000€ 3 1/2 hours", "20 000€", "EUR", 20000.0, "3 1/2 hours", ""),
        ("1 234£ 3 1/2 hours", "1 234£", "GBP", 1234.0, "3 1/2 hours", ""),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let n = 1 + usize::from(!time.is_empty());
        assert_eq!(plan.filters.len(), n, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), n, "{text}");
        let price_filter = &plan.filters[0];
        if text.starts_with("under ") {
            assert_eq!(price_filter.comparison, turbo_query::QueryComparisonOp::Lt);
        }
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &price_filter.payload else { panic!("{text}") };
        assert_eq!(
            (&text[price_filter.value_span.range()], raw.currency.as_str(), *amount_f64),
            (price, code, value),
            "{text}"
        );
        assert_eq!(raw.per_unit(), price.ends_with("per hour").then_some("h"), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(plain.filters[0].surface, price, "{text}");
        assert_eq!(plan.free_text, free, "{text}");
        assert_eq!(plain.free_text, free, "{text}");
        if !time.is_empty() {
            assert_eq!(plan.filters[1].surface, time, "{text}");
            assert_eq!(plain.filters[1].surface, time, "{text}");
            assert_eq!(plan.filters[1].payload, query.analyze(time).unwrap().filters[0].payload, "{text}");
            assert_eq!(plain.filters[1].kind, profile.analyze(time).unwrap().filters[0].kind, "{text}");
        }
    }
}

#[test]
fn a_duration_can_end_where_unspaced_text_starts() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (text, time) in [
        ("hotel 3 nights东京", "3 nights"),
        ("3 nights东京 under $200", "3 nights"),
        ("2 hours会议", "2 hours"),
        ("30 minutes後", "30 minutes"),
        ("10 minutesごと", "10 minutes"),
        ("a week的假期", "a week"),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let duration = plan.filters.iter().find(|f| f.surface == time).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(&text[duration.value_span.range()], time, "{text}");
        assert_eq!(duration.payload, query.analyze(time).unwrap().filters[0].payload, "{text}");
        let other = plain.filters.iter().find(|f| f.surface == time).unwrap_or_else(|| panic!("{text}"));
        assert_eq!(other.kind, profile.analyze(time).unwrap().filters[0].kind, "{text}");
    }
    for text in ["2 hours_1", "2 hours1", "2 hoursX", "2 hours\u{301}"] {
        assert!(query.analyze(text).unwrap().filters.is_empty(), "{text}");
        assert!(profile.analyze(text).unwrap().filters.is_empty(), "{text}");
    }
}

#[test]
fn a_measure_or_percentage_cannot_supply_a_price_group() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (text, price, value) in [
        ("$40 100% off", "$40", 40.0),
        ("€40 500 kg", "€40", 40.0),
        ("−$40 500 mg", "−$40", -40.0),
        ("-$40 500 mg", "-$40", -40.0),
        ("−$40 500", "−$40 500", -40500.0),
        ("−$40 500 3/4 at 3pm", "−$40 500", -40500.0),
        ("−$40 500 3/4 per hour", "−$40 500 3/4 per hour", -40500.75),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let amount = &plan.filters[0];
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &amount.payload else { panic!("{text}") };
        assert_eq!((&text[amount.value_span.range()], *amount_f64), (price, value), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(plain.filters[0].surface, price, "{text}");
    }
}

#[test]
fn reading_another_filter_does_not_change_a_price_group() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (text, price, value) in [
        ("€40 500.50 kg and £1 234", "€40", 40.0),
        ("$40 100.0% off and €1 234", "$40", 40.0),
        ("16gb $40 100,0% off", "$40", 40.0),
        ("16gb $40 100% off", "$40", 40.0),
        ("16gb €40 500 kg", "€40", 40.0),
        ("$40 100% off and €1 234", "$40", 40.0),
        ("€40 500 kg and £1 234", "€40", 40.0),
        ("$40 100% off, was 1 200 USD", "$40", 40.0),
        ("€40 500 kg or 1 200 USD", "€40", 40.0),
        ("minus $40 100% off", "minus $40", -40.0),
        ("$40 100% off at 3pm", "$40", 40.0),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        let (f, raw, amount) = plan
            .filters
            .iter()
            .find_map(|f| match &f.payload {
                StructuredFilterPayload::Money { raw, amount_f64, .. } => Some((f, raw, *amount_f64)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{text}"));
        assert_eq!((&text[f.value_span.range()], amount), (price, value), "{text}");
        let other = plain.filters.iter().find(|f| matches!(f.kind, FilterKind::Money(_))).unwrap();
        assert_eq!(other.kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(other.surface, price, "{text}");
        if let Some((last, expected)) = [("€1 234", 1234.0), ("£1 234", 1234.0), ("1 200 USD", 1200.0)]
            .into_iter()
            .find(|(end, _)| text.ends_with(end))
        {
            let second = plan.filters.last().unwrap();
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &second.payload else { panic!("{text}") };
            assert_eq!((&text[second.value_span.range()], *amount_f64), (last, expected), "{text}");
            let second = plain.filters.last().unwrap();
            assert_eq!(second.surface, last, "{text}");
            assert_eq!(second.kind, FilterKind::Money(raw.clone()), "{text}");
        }
    }
}

#[test]
fn a_month_and_year_do_not_take_the_next_currency_sign() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for text in ["July 2026 $ 3 1/2 hours", "July 2026 $3 1/2 hours"] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), 3, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 3, "{text}");
        assert_eq!(plan.filters[0].surface, "July 2026");
        assert_eq!(plain.filters[0].surface, "July 2026");
        assert_eq!(plan.filters[1].payload, query.analyze("$3").unwrap().filters[0].payload);
        assert_eq!(plain.filters[1].kind, profile.analyze("$3").unwrap().filters[0].kind);
        assert_eq!(plan.filters[2].payload, query.analyze("1/2 hours").unwrap().filters[0].payload);
        assert_eq!(plain.filters[2].kind, profile.analyze("1/2 hours").unwrap().filters[0].kind);
        assert!(plan.free_text.is_empty() && plain.free_text.is_empty());
    }
}

#[test]
fn a_date_or_clock_before_a_price_keeps_its_last_number() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for when in ["July 5", "July 5, 2026", "4 July 2026", "in 2026", "from 2025 to 2026", "on 12/25"] {
        for suffix in ["", " at 3pm", " and 16gb", " and €1 234"] {
            let text = format!("{when} $ 3/4{suffix}");
            let base = format!("{when} $ 0.75{suffix}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let control = query.analyze(&base).unwrap();
            let other = profile.analyze(&base).unwrap();
            assert_eq!(
                plan.filters.iter().map(|f| &f.payload).collect::<Vec<_>>(),
                control.filters.iter().map(|f| &f.payload).collect::<Vec<_>>(),
                "{text}"
            );
            assert_eq!(
                plain.filters.iter().map(|f| &f.kind).collect::<Vec<_>>(),
                other.filters.iter().map(|f| &f.kind).collect::<Vec<_>>(),
                "{text}"
            );
        }
    }
    for (when, price) in [
        ("July 4, 2026", "3 1/2 hours"),
        ("5 July 2026", "3 1/2 hours"),
        ("July 5", "3"),
        ("July 5", "1/2 per hour"),
        ("at 3", "1/2 per hour"),
        ("in 2026", "1/2 per hour"),
        ("on 12/25", "1/2 per hour"),
        ("07/05/2026", "1/2 per hour"),
        ("gate 4", "1/2 per hour"),
        ("from 2025 to 2026", "1/2 per hour"),
        ("December 25", "3"),
        ("Jan 1", "3"),
        ("today at 3", "3"),
        ("Jul. 2026", "3"),
        ("in 2026", "3"),
        ("in 2026", "3 1/2 hours"),
        ("December 25", "3 1/2 kg"),
    ] {
        let text = format!("{when} $ {price}");
        let control = format!("{when} ${price}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let alone = query.analyze(&control).unwrap();
        let other = profile.analyze(&control).unwrap();
        assert_eq!(plan.free_text, alone.free_text, "{text}");
        assert_eq!(plain.free_text, other.free_text, "{text}");
        assert_eq!(
            plan.filters.iter().map(|f| &f.payload).collect::<Vec<_>>(),
            alone.filters.iter().map(|f| &f.payload).collect::<Vec<_>>(),
            "{text}"
        );
        assert_eq!(
            plain.filters.iter().map(|f| &f.kind).collect::<Vec<_>>(),
            other.filters.iter().map(|f| &f.kind).collect::<Vec<_>>(),
            "{text}"
        );
    }
}

#[test]
fn a_model_number_or_product_count_is_not_a_price_group() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (text, amounts) in [
        ("laptop under $900 512 ssd", &[900.0][..]),
        ("usb cable under $10 100 in stock", &[10.0]),
        ("part 500 under $20 100 in stock", &[20.0]),
        ("usb cable under $10 100 in inventory at 3pm", &[10.0]),
        ("planner $18 365 daily", &[18.0]),
        ("planner $18 366 daily at 3pm", &[18.0]),
        ("under $12 500 daily", &[12500.0]),
        ("under $12 500 in cash", &[12500.0]),
        ("under $12 500.00 in stock", &[12500.0]),
        ("under $12 500 in\n\nstock", &[12500.0]),
        ("$40 100 off", &[40.0]),
        ("lego $50 500 to 600 pieces", &[50.0]),
        ("€40 500-600 kg or 1 200 USD", &[40.0, 1200.0]),
        ("€40 500 kg会议", &[40.0]),
        ("between 10 EUR and 20 € 12/25 at 3pm", &[10.0, 20.0]),
        ("from 10 EUR to 20 € 12/25 at 3pm", &[10.0, 20.0]),
        ("between €10 and 20 € 12/25 at 3pm", &[10.0, 20.0]),
        ("between EUR 10 and 20 € 12/25 at 3pm", &[10.0, 20.0]),
        ("lego under $50 500 pieces", &[50.0]),
        ("vitamins $15 100 count", &[15.0]),
        ("sheets under $40 400 thread count", &[40.0]),
        ("tickets $45 200 level seats", &[45.0]),
        ("under £30 100 pack", &[30.0]),
        ("iphone 15 999$", &[999.0]),
        ("iphone 15 999 $", &[999.0]),
        ("Model 3 500$", &[500.0]),
        ("windows 11 120$", &[120.0]),
        ("top 10 500$", &[500.0]),
        ("size 10 120£", &[120.0]),
        ("model 3 500$ deposit", &[500.0]),
        ("gate 4 250€ fee", &[250.0]),
        ("lego $50 500 pieces and €1 234", &[50.0, 1234.0]),
        ("under ¥12 500 and 50 cents", &[12500.0, 0.5]),
        ("under €12 500 in cash at 3pm", &[12500.0]),
        ("under £12 500 and up at 3pm", &[12500.0]),
        ("under ¥12 500 of 50 cents", &[12500.0, 0.5]),
        ("between $10 000 and $12 500", &[10000.0, 12500.0]),
        ("under €12 500 including tax at 3pm", &[12500.0]),
        ("under €12 500 excluding tax at 3pm", &[12500.0]),
        ("under €12 500 plus tax at 3pm", &[12500.0]),
        ("under €12 500 cash at 3pm", &[12500.0]),
        ("under €12 500 total at 3pm", &[12500.0]),
        ("under €12 500 December 25 at 3pm", &[12500.0]),
        ("under €12 500 tomorrow at 3pm", &[12500.0]),
        ("under $12 500.00 July 4 at 3pm", &[12500.0]),
        ("between $10 000 and $12 500 today", &[10000.0, 12500.0]),
        ("between 10 € and 20 € 12/25 at 3pm", &[10.0, 20.0]),
        ("price 1 234 €", &[1234.0]),
        ("price 1 234 EUR at 3pm", &[1234.0]),
        ("pay 1 234 EUR at 3pm", &[1234.0]),
        ("under EUR 12 500 including tax at 3pm", &[12500.0]),
        ("gate 4 250 EUR fee and EUR 1 234", &[250.0, 1234.0]),
        ("pay 1 234 € at 3pm", &[1234.0]),
        ("price 1 234€ at 3pm", &[1234.0]),
        ("budget 1 234€ at 3pm", &[1234.0]),
        ("priced 1 234€ at 3pm", &[1234.0]),
        ("cost 1 234€ at 3pm", &[1234.0]),
        ("gate 4 250 EUR fee and €1 234", &[250.0, 1234.0]),
        ("model 3 500 USD deposit and €1 234", &[500.0, 1234.0]),
        ("16gb $40 100％ off", &[40.0]),
        ("under €12 500 new at 3pm", &[12500.0]),
        ("under €12 500 us at 3pm", &[12500.0]),
        ("under €12 500 all at 3pm", &[12500.0]),
        ("model 3 500$ deposit and €1 234", &[500.0, 1234.0]),
        ("gate 4 250€ fee and £1 234", &[250.0, 1234.0]),
    ] {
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
        let simple = plain
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Money(m) => Some(m.decimal_text.parse::<f64>().unwrap()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(prices, amounts, "{text}");
        assert_eq!(simple, amounts, "{text}");
    }
}

#[test]
fn ambiguous_currency_words_cannot_open_a_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for text in ["WATCH ALL 3 1/2 HOURS OF FOOTAGE", "TRY 3 1/2 HOURS OF SLEEP"] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), 1, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 1, "{text}");
        assert_eq!(plan.filters[0].payload, query.analyze("3 1/2 hours").unwrap().filters[0].payload);
        assert_eq!(plain.filters[0].kind, profile.analyze("3 1/2 hours").unwrap().filters[0].kind);
    }
}

#[test]
fn a_later_clause_cannot_move_or_change_the_first_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (base, price, amount) in [
        ("iphone 15 999$", "999$", 999.0),
        ("iphone 15 999 $", "999 $", 999.0),
        ("lego $50 500 to 600 pieces", "$50", 50.0),
        ("€40 500 kg会议", "€40", 40.0),
        ("20 € 500 kg会议", "20 €", 20.0),
        ("−$40 100% off", "−$40", -40.0),
        ("under €12 500 including tax", "€12 500", 12500.0),
    ] {
        for suffix in ["", " and £1 234", " at 3pm"] {
            let text = format!("{base}{suffix}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let f = &plan.filters[0];
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &f.payload else {
                panic!("{text}: {:?}", plan.filters)
            };
            assert_eq!((&text[f.value_span.range()], *amount_f64), (price, amount), "{text}");
            assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
            assert_eq!(plain.filters[0].surface, price, "{text}");
            if text.starts_with("iphone") {
                assert_eq!(raw.currency.as_str(), "USD", "{text}");
                assert_eq!(plan.free_text, "iphone 15", "{text}");
                assert_eq!(plain.free_text, "iphone 15", "{text}");
            }
        }
    }
}

#[test]
fn a_model_number_stays_out_of_the_price_with_cents_or_a_rate() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for price in ["999$ per month", "999$/month", "999 $ per month", "999 USD per month", "999$ and 50 cents"] {
        let text = format!("iphone 15 {price}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters[0].payload, query.analyze(price).unwrap().filters[0].payload, "{text}");
        assert_eq!(plain.filters[0].kind, profile.analyze(price).unwrap().filters[0].kind, "{text}");
        assert_eq!(plan.filters[0].surface, price);
        assert_eq!(plain.filters[0].surface, price);
        assert_eq!(plan.free_text, "iphone 15");
        assert_eq!(plain.free_text, "iphone 15");
    }
    for (prefix, price, unit) in [
        ("iphone 15 ", "999 $", "64 GB"),
        ("iphone 15 ", "999 $", "512 GB"),
        ("", "20 €", "10 kg"),
        ("", "20 €", "500 kg"),
    ] {
        let text = format!("{prefix}{price} {unit}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 2, "{text}");
        assert_eq!(plan.filters[0].surface, price);
        assert_eq!(plain.filters[0].surface, price);
        assert_eq!(plan.filters[1].payload, query.analyze(unit).unwrap().filters[0].payload, "{text}");
        assert_eq!(plain.filters[1].kind, profile.analyze(unit).unwrap().filters[0].kind, "{text}");
        assert_eq!(plan.free_text, prefix.trim_end());
        assert_eq!(plain.free_text, prefix.trim_end());
    }
}

#[test]
fn a_fractional_price_can_start_the_query_or_follow_whitespace() {
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for prefix in ["", " ", "July 5, 2026 ", "July 5, 2026\t", "July 5, 2026\u{a0}", "July 5, 2026\u{202f}"] {
        for (price, value) in [("$ 13/16", 0.8125), ("$ 25/32", 0.78125), ("$ 3/4", 0.75)] {
            let text = format!("{prefix}{price}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let n = usize::from(prefix.starts_with("July"));
            assert_eq!(plan.filters.len(), n + 1, "{text:?}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), n + 1, "{text:?}");
            if n == 1 {
                assert_eq!(plan.filters[0].surface, "July 5, 2026");
                assert_eq!(plain.filters[0].surface, "July 5, 2026");
            }
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[n].payload else {
                panic!("{text:?}")
            };
            assert_eq!((raw.currency.as_str(), *amount_f64), ("USD", value), "{text:?}");
            assert_eq!(plain.filters[n].kind, FilterKind::Money(raw.clone()), "{text:?}");
            assert_eq!(plan.filters[n].surface, price);
            assert_eq!(plain.filters[n].surface, price);
            assert!(plan.free_text.is_empty() && plain.free_text.is_empty(), "{text:?}");
        }
    }
}

#[test]
fn a_sign_after_a_spoken_half_can_open_a_second_price() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for second in ["$ 3", "€ 30"] {
        let text = format!("$5 and a half {second}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text}");
        assert_eq!(plain.filters.len(), 2, "{text}");
        for (i, price) in ["$5 and a half", second].into_iter().enumerate() {
            assert_eq!(plan.filters[i].surface, price);
            assert_eq!(plain.filters[i].surface, price);
            assert_eq!(plan.filters[i].payload, query.analyze(price).unwrap().filters[0].payload);
            assert_eq!(plain.filters[i].kind, profile.analyze(price).unwrap().filters[0].kind);
        }
    }
}

#[test]
fn the_terms_after_a_case_price_leave_the_pack_size_in_search_text() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for subject in ["beer available", "wine comes", "soda sold", "wine", ""] {
        for terms in [
            "including tax",
            "including delivery",
            "with free shipping",
            "plus tax",
            "per case",
            "tax included",
            "each",
            "only",
            "excluding VAT",
            "with tax",
            "before tax",
            "after tax",
            "total",
            "on Friday",
            "for delivery",
            "with delivery",
            "delivery included",
            "cash only",
            "business days only",
            "wholesale",
            "in stock",
            "freight extra",
            "shipping not included",
        ] {
            let text = format!("{subject} in cases of 12 300 USD {terms}");
            let control = text.replace("cases", "boxes");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let base = query.analyze(&control).unwrap();
            let other = profile.analyze(&control).unwrap();
            assert_eq!(plan.free_text, base.free_text.replace("boxes", "cases"), "{text}");
            assert_eq!(plain.free_text, other.free_text.replace("boxes", "cases"), "{text}");
            assert!(plan.free_text.split_whitespace().any(|word| word == "12"), "{text}");
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else {
                panic!("{text}")
            };
            assert_eq!(
                (&text[plan.filters[0].value_span.range()], raw.currency.as_str(), *amount_f64),
                ("300 USD", "USD", 300.0),
                "{text}"
            );
            assert_eq!(plain.filters[0].surface, "300 USD", "{text}");
            assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        }
    }
}

#[test]
fn conditions_and_packages_can_have_the_same_lead_in() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for lead in ["coverage available", "relief comes", "compensation", "aid available"] {
        for event in [
            "loss",
            "cash loss",
            "tax fraud",
            "fee disputes",
            "fees charged twice",
            "taxes owed",
            "charges made in error",
            "expenses incurred",
            "monthly rent arrears",
            "business loss",
            "total business loss",
            "tax payment disputes",
        ] {
            for tail in ["", " at 3pm", " and €1 234"] {
                let text = format!("{lead} in cases of 1 200 USD {event}{tail}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                let reference = text.replace("1 200", "1200");
                let base = query.analyze(&reference).unwrap();
                let other = profile.analyze(&reference).unwrap();
                assert_eq!(plan.free_text, base.free_text, "{text}");
                assert_eq!(plain.free_text, other.free_text, "{text}");
                assert_eq!(&text[plan.filters[0].value_span.range()], "1 200 USD", "{text}");
                assert_eq!(plain.filters[0].surface, "1 200 USD", "{text}");
                assert_eq!(plan.filters[0].payload, base.filters[0].payload, "{text}");
                assert_eq!(plain.filters[0].kind, other.filters[0].kind, "{text}");
            }
        }
    }
}
