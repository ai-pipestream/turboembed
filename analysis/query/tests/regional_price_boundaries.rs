//! A regional dollar mark must not change where the amount ends (#5125).
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

#[test]
fn malformed_grouped_prices_never_leave_a_positive_prefix() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for amount in [
        "$A1 200.2.3",
        "$A1 200.50'34",
        "CDN$1 200.50'34",
        "$A1 200.50．34",
        "$A1 200,50'34",
        "$A1 200e2'34",
        "$A1 200e2.34",
        "$A1 200e2e-3",
        "$A1\u{2009}200 000.50'34",
        "$A1\u{2009}200 000.50．34",
        "$A1\u{2009}200 000.50.34",
    ] {
        for (text, expected) in [
            (format!("jobs under minus {amount}"), vec![]),
            (format!("$US10 and minus {amount} and CAD 20"), vec!["$US10", "CAD 20"]),
        ] {
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let prices: Vec<_> = plan
                .filters
                .iter()
                .filter(|f| matches!(f.payload, StructuredFilterPayload::Money { .. }))
                .map(|f| &text[f.value_span.range()])
                .collect();
            let surfaces: Vec<_> = plain
                .filters
                .iter()
                .filter(|f| matches!(f.kind, FilterKind::Money(_)))
                .map(|f| f.surface.as_str())
                .collect();
            assert_eq!(prices, expected, "{text}");
            assert_eq!(surfaces, expected, "{text}");
        }
    }
}

fn check_price(text: &str, surface: &str, amount: f64, free: &str) {
    let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze(text).unwrap();
    let plain = QueryAnalysisProfile::builder().build().unwrap().analyze(text).unwrap();
    let mut prices = plan.filters.iter().filter_map(|f| match &f.payload {
        StructuredFilterPayload::Money { raw, amount_f64, .. } => Some((raw, *amount_f64, &text[f.value_span.range()])),
        _ => None,
    });
    let (raw, got, span) = prices.next().unwrap_or_else(|| panic!("{text}: {:?}", plan.filters));
    assert_eq!((span, got), (surface, amount), "{text}");
    assert!(prices.next().is_none(), "{text}");
    let mut other = plain.filters.iter().filter(|f| matches!(f.kind, FilterKind::Money(_)));
    let price = other.next().unwrap();
    assert_eq!(price.kind, FilterKind::Money(raw.clone()), "{text}");
    assert_eq!(price.surface, surface, "{text}");
    assert!(other.next().is_none(), "{text}");
    assert_eq!(plan.free_text, free, "{text}");
    assert_eq!(plain.free_text, free, "{text}");
}

#[test]
fn a_separate_fraction_does_not_belong_to_a_reversed_regional_price() {
    for (mark, _) in turbo_numeric::money::DOLLAR_PREFIXES {
        let region = std::str::from_utf8(&mark[..mark.len() - 1]).unwrap();
        let price = format!("${region}5");
        check_price(&format!("16gb {price} 1/2"), &price, 5.0, "1 2");
    }
    check_price("$A5 1/2 at 3pm", "$A5", 5.0, "1 2");
    check_price("16gb $US5 3/4", "$US5", 5.0, "3 4");
    check_price("16gb $CA5 1/16", "$CA5", 5.0, "1 16");
}

#[test]
fn and_joins_hundredths_to_a_plain_regional_price() {
    for surface in ["A$1 and 23", "US$1 and 23", "CDN$1 and 23", "$A1 and 23"] {
        check_price(&format!("16gb jobs under {surface}"), surface, 1.23, "jobs");
    }
}

#[test]
fn a_count_after_a_multiplier_is_not_cents() {
    for (price, amount) in [("$A40k", 40000.0), ("A$40k", 40000.0), ("$A40M", 40000000.0), ("$A40bn", 40000000000.0)] {
        check_price(&format!("tickets {price} and 2"), price, amount, "tickets 2");
    }
}

#[test]
fn a_grouped_price_leaves_the_following_date_and_clock_intact() {
    use turbo_query::{Date, DateTime};
    let date = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (price, currency, amount) in [
        ("$11'234", "USD", 11234.0),
        ("$11,234", "USD", 11234.0),
        ("$1’234", "USD", 1234.0),
        ("$１２３４５", "USD", 12345.0),
        ("$A1'234", "AUD", 1234.0),
        ("A$1'234", "AUD", 1234.0),
        ("$A١٬٢٣٤", "AUD", 1234.0),
        ("$A11 234", "AUD", 11234.0),
        ("$A11\u{202f}234", "AUD", 11234.0),
        ("$ 11234", "USD", 11234.0),
        ("minus $1'234", "USD", -1234.0),
    ] {
        for (when, local) in [
            ("3/4 at 3pm", "2027-03-04T15:00:00"),
            ("5/6 at 3pm", "2027-05-06T15:00:00"),
            ("12/25", "2026-12-25T00:00:00"),
        ] {
            let text = format!("{price} {when}");
            // With no grammar cue the numeric cursor keeps a separate
            // count after the price, as it does in "tickets $US100 200".
            let (price, amount, free) =
                if price == "$A11 234" && when == "12/25" { ("$A11", 11.0, "234") } else { (price, amount, "") };

            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            assert_eq!(plan.filters.len(), 2, "{text}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), 2, "{text}");
            assert_eq!(plan.free_text, free, "{text}");
            assert_eq!(plain.free_text, free, "{text}");
            let [money, time] = &plan.filters[..] else { unreachable!() };
            let StructuredFilterPayload::Money { raw, amount_f64, .. } = &money.payload else { panic!("{text}") };
            assert_eq!(
                (&text[money.value_span.range()], raw.currency.as_str(), *amount_f64),
                (price, currency, amount),
                "{text}"
            );
            assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
            assert_eq!(plain.filters[0].surface, price, "{text}");
            let StructuredFilterPayload::Temporal(t) = &time.payload else { panic!("{text}") };
            assert_eq!(t.start_epoch_seconds, Some(DateTime::parse(local).unwrap().local_seconds()), "{text}");
            assert_eq!(time.surface, when, "{text}");
            assert_eq!(plain.filters[1].surface, when, "{text}");
            assert!(
                matches!(&plain.filters[1].kind, FilterKind::Temporal(other) if other.start_epoch_seconds == t.start_epoch_seconds),
                "{text}"
            );
        }
    }
}

#[test]
fn plain_dollars_keep_the_unit_cents_and_sign_next_to_other_text() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (text, price, amount, unit, count) in [
        ("12/25$40 a day", "$40 a day", 40.0, Some("d"), 2),
        ("售价$40 per hour", "$40 per hour", 40.0, Some("h"), 1),
        ("7$40 and 50 cents", "$40 and 50 cents", 40.5, None, 1),
        ("_$40 and a quarter", "$40 and a quarter", 40.25, None, 1),
        ("minus $40 per hour①", "minus $40 per hour", -40.0, Some("h"), 1),
        ("minus $A40 a day²", "minus $A40 a day", -40.0, Some("d"), 1),
        ("minus $40 and 50 cents①", "minus $40 and 50 cents", -40.5, None, 1),
        ("minus $A40 and 50cents①", "minus $A40 and 50cents", -40.5, None, 1),
        ("minus $40²", "minus $40", -40.0, None, 1),
        ("minus $40₂", "minus $40", -40.0, None, 1),
        ("minus $40①", "minus $40", -40.0, None, 1),
        ("minus $40.50½", "minus $40.50", -40.5, None, 1),
        ("minus $40.50⅓", "minus $40.50", -40.5, None, 1),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), count, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), count, "{text}");
        let money = &plan.filters[count - 1];
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &money.payload else { panic!("{text}") };
        assert_eq!((&text[money.value_span.range()], *amount_f64, raw.per_unit()), (price, amount, unit), "{text}");
        assert_eq!(plain.filters[count - 1].surface, price, "{text}");
        assert_eq!(plain.filters[count - 1].kind, FilterKind::Money(raw.clone()), "{text}");
    }
}

#[test]
fn the_grammar_does_not_restart_inside_a_code_or_drop_an_identifier_suffix() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for text in ["É$40 per hour", "E\u{301}$40 per hour", "型号CDN$40 per hour", "minus $40_1", "7$A40"] {
        assert!(
            query
                .analyze(text)
                .unwrap()
                .filters
                .iter()
                .all(|f| !matches!(f.payload, StructuredFilterPayload::Money { .. })),
            "{text}"
        );
        assert!(
            profile.analyze(text).unwrap().filters.iter().all(|f| !matches!(f.kind, FilterKind::Money(_))),
            "{text}"
        );
    }
}

#[test]
fn an_identifier_after_the_price_cannot_flip_its_sign_or_add_a_duration() {
    for (price, amount) in [
        ("minus $40", -40.0),
        ("minus $A40", -40.0),
        ("minus $A1'234", -1234.0),
        ("minus $A1 234", -1234.0),
        ("minus CDN$40 million", -40_000_000.0),
    ] {
        for (tail, free) in
            [(" per hour_1", "per hour_1"), (" a day_1", "day_1"), ("/hour_1", "hour_1"), (" per hourX", "per hourX")]
        {
            check_price(&format!("{price}{tail}"), price, amount, free);
        }
    }
    check_price("minus $A1'234 and fifty cents_1", "minus $A1'234", -1234.0, "fifty cents_1");
    check_price("minus $11’234 and two cents_1", "minus $11’234", -11234.0, "two cents_1");
    check_price("minus $40 and 5.5 cents_1", "minus $40", -40.0, "5.5 cents_1");
    check_price("minus $40 and 50cents_1", "minus $40", -40.0, "50cents_1");
    check_price("minus $A40 50cents_1", "minus $A40", -40.0, "50cents_1");
    check_price("minus $11’234 and 50 cents_1", "minus $11’234", -11234.0, "50 cents_1");
    check_price("minus $１１，２３４ and 50 cents_1", "minus $１１，２３４", -11234.0, "50 cents_1");
    check_price("minus $40 and 50 cents_1", "minus $40", -40.0, "50 cents_1");
    check_price("minus $40 million_1", "minus $40", -40.0, "million_1");
    check_price("minus $40 and a quarter_1", "minus $40", -40.0, "quarter_1");
}

#[test]
fn a_price_keeps_its_sign_and_leaves_the_whole_measurement_or_time() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (price, amount, tail) in [
        ("−$١١٬٢٣٤", -11234.0, "7.4.2026 at 3pm"),
        ("−$١١٬٢٣٤", -11234.0, "7-4-2026 at 3pm"),
        ("−$１１，２３４", -11234.0, "3 and a half hours ago"),
        ("$１１，２３４", 11234.0, "3:15pm"),
        ("$１１，２３４", 11234.0, "3/4/2026 at 3pm"),
        ("$11’234", 11234.0, "3-5pm"),
        ("$11’234", 11234.0, "6–8pm"),
        ("$11’234", 11234.0, "6~8pm"),
        ("$11’234", 11234.0, "3½ kg"),
        ("minus $40", -40.0, "½ centimeter"),
        ("minus $A40", -40.0, "½ kilometer"),
        ("minus $11,234", -11234.0, "½ hour ago"),
        ("minus $A5", -5.0, "½ hour ago"),
        ("$A1'234", 1234.0, "1/2 hour"),
        ("20$", 20.0, "3 1/2 hours ago"),
        ("20€", 20.0, "3 1/2 hours ago"),
        ("20£", 20.0, "3 ½ hours ago"),
        ("20.50$", 20.5, "3 ½ hours ago"),
        ("20,000$", 20000.0, "3 1/2 hours"),
        ("-20$", -20.0, "3 1/2 hours ago"),
        ("２０$", 20.0, "3 1/2 hours ago"),
        ("20$", 20.0, "3 1/2 hours"),
        ("1200$", 1200.0, "3 1/2 hours"),
        ("1250$", 1250.0, "3 1/2 hours ago"),
        ("-1250$", -1250.0, "3 1/2 hours ago"),
        ("0200$", 200.0, "3 1/2 hours ago"),
        ("2026€", 2026.0, "3 1/2 hours ago"),
        ("1200$", 1200.0, "3½ hours ago"),
        ("1200$", 1200.0, "3 hours ago"),
        ("1200$", 1200.0, "3.5 hours ago"),
        ("1200$", 1200.0, "3 and a quarter hours"),
        ("1200$", 1200.0, "3 and a half hours ago"),
        ("20 USD", 20.0, "3 1/2 hours ago"),
        ("$20", 20.0, "3 1/2 hours ago"),
        ("$ 3", 3.0, "1/2 hours ago"),
    ] {
        let text = format!("{price} {tail}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let alone = query.analyze(tail).unwrap();
        assert_eq!(alone.filters.len(), 1, "{tail}");
        assert_eq!(plan.filters.len(), 2, "{text}");
        assert_eq!(plain.filters.len(), 2, "{text}");
        assert_eq!(plan.free_text, "", "{text}");
        assert_eq!(plain.free_text, "", "{text}");
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else { panic!("{text}") };
        assert_eq!((plan.filters[0].surface.as_str(), *amount_f64), (price, amount), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(plain.filters[0].surface, price, "{text}");
        assert_eq!(plan.filters[1].surface, tail, "{text}");
        assert_eq!(plain.filters[1].surface, tail, "{text}");
        assert_eq!(plan.filters[1].payload, alone.filters[0].payload, "{text}");
        assert_eq!(plain.filters[1].kind, profile.analyze(tail).unwrap().filters[0].kind, "{text}");
    }
    // In contrast to a glyph, a slash pair after a whole price is
    // ambiguous. Preserve the sign and leave the entire tail free.
    check_price("minus $A40 1/2 kilometer", "minus $A40", -40.0, "1 2 kilometer");
    check_price("$20 1/16 kg", "$20", 20.0, "1 16 kg");
    // An unrecognized abbreviation must never make the trailing group into 234.5 hours.
    check_price("$A1'234 1/2 hr", "$A1'234", 1234.0, "1 2 hr");
    check_price("$１１，２３４ 3 cents", "$１１，２３４ 3 cents", 11234.03, "");
    check_price("$１１，２３４ 3/4 per hour", "$１１，２３４ 3/4 per hour", 11234.75, "");
}

#[test]
fn sentence_punctuation_preserves_the_cents_and_the_next_clock() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (price, value) in [("15 dollars and 50", 15.5), ("$5 and 25", 5.25), ("$A1 and 23", 1.23)] {
        let text = format!("{price}. 3pm");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let [money, clock] = &plan.filters[..] else { panic!("{text}") };
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &money.payload else { panic!("{text}") };
        assert_eq!((money.surface.as_str(), *amount_f64), (price, value), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(clock.surface, "3pm", "{text}");
        assert_eq!(plain.filters[1].surface, "3pm", "{text}");
    }
    for duration in ["a day", "3 weeks", "2 hours"] {
        let text = format!("{duration}①");
        assert_eq!(
            query.analyze(&text).unwrap().filters[0].payload,
            query.analyze(duration).unwrap().filters[0].payload
        );
        assert_eq!(profile.analyze(&text).unwrap().filters[0].kind, profile.analyze(duration).unwrap().filters[0].kind);
    }
}

#[test]
fn only_a_prefix_price_can_absorb_a_mixed_number() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (pair, free) in [("1/16", "1 16 kg"), ("１/１６", "１ １６ kg"), ("١/٢", "١ ٢ kg"), ("2/３", "2 ３ kg")]
    {
        for price in ["$20", "A$20", "$A20"] {
            let text = format!("{price} {pair} kg");
            check_price(&text, price, 20.0, free);
            assert_eq!(query.analyze(&text).unwrap().filters.len(), 1, "{text}");
            assert_eq!(profile.analyze(&text).unwrap().filters.len(), 1, "{text}");
        }
    }
    for (price, tail) in [
        ("20 USD", "1/2 kg"),
        ("20 EUR", "3/4 cm"),
        ("20 USD", "3½ kg"),
        ("20 USD", "3 1/2 kg"),
        ("20$", "3 1/2 kg"),
        ("20 CAD", "3½ kg"),
        ("20$", "1/2 kg"),
        ("20$", "1/2 g"),
        ("20€", "1/2 kg"),
        ("20$", "1/2 l"),
        ("20$", "1/2 m"),
        ("20$", "１/２ kg"),
        ("20$", "3/4 kg"),
        ("20$", "1/2 km"),
        ("20$", "1/2%"),
    ] {
        let text = format!("{price} {tail}");
        check_price(&text, price, 20.0, "");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text}");
        assert_eq!(plain.filters.len(), 2, "{text}");
        assert_eq!(plan.filters[1].surface, tail, "{text}");
        assert_eq!(plain.filters[1].surface, tail, "{text}");
        assert_eq!(plan.filters[1].payload, query.analyze(tail).unwrap().filters[0].payload, "{text}");
        assert_eq!(plain.filters[1].kind, profile.analyze(tail).unwrap().filters[0].kind, "{text}");
    }
}

#[test]
fn a_range_with_mixed_digits_cannot_supply_cents() {
    check_price("$20 2-３pm", "$20", 20.0, "2 ３pm");
}

#[test]
fn a_percentage_stays_separate_when_the_query_uses_the_grammar() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    let pct = query.analyze("15%").unwrap();
    let plain_pct = profile.analyze("15%").unwrap();
    for price in ["20$", "$20", "20 USD"] {
        let text = format!("16gb {price} 15% off");
        check_price(&text, price, 20.0, "");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(plan.filters.len(), 3, "{text}");
        assert_eq!(plain.filters.len(), 3, "{text}");
        assert_eq!(plan.filters[2].surface, "15%", "{text}");
        assert_eq!(plain.filters[2].surface, "15%", "{text}");
        assert_eq!(plan.filters[2].payload, pct.filters[0].payload, "{text}");
        assert_eq!(plain.filters[2].kind, plain_pct.filters[0].kind, "{text}");
    }
}

#[test]
fn a_spaced_price_before_a_clock_can_still_leave_a_date() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for (text, tail, free) in [("9$ 40 3/4 at 3pm", "3/4 at 3pm", "9"), ("9$ 40 1/2 at 3pm", "3pm", "9 1 2")] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.free_text, free, "{text}");
        assert_eq!(plain.free_text, free, "{text}");
        assert_eq!(plan.filters[0].surface, "$ 40", "{text}");
        assert_eq!(plain.filters[0].surface, "$ 40", "{text}");
        assert_eq!(plan.filters[1].surface, tail, "{text}");
        assert_eq!(plain.filters[1].surface, tail, "{text}");
        assert_eq!(plan.filters[1].payload, query.analyze(tail).unwrap().filters[0].payload, "{text}");
        assert_eq!(plain.filters[1].kind, profile.analyze(tail).unwrap().filters[0].kind, "{text}");
    }
}

#[test]
fn a_spaced_group_before_a_price_sign_leaves_the_mixed_duration_intact() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    let tail = "3 1/2 hours";
    for (head, amount) in [("1 234$", 1234.0), ("20 000$", 20000.0)] {
        let text = format!("{head} {tail}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        check_price(&text, head, amount, "");
        let time = plan.filters.last().unwrap();
        let simple = plain.filters.last().unwrap();
        assert_eq!(time.surface, tail, "{text}");
        assert_eq!(simple.surface, tail, "{text}");
        assert_eq!(time.payload, query.analyze(tail).unwrap().filters[0].payload, "{text}");
        assert_eq!(simple.kind, profile.analyze(tail).unwrap().filters[0].kind, "{text}");
    }
}

#[test]
fn a_separate_time_after_a_suffix_does_not_turn_its_price_into_a_year() {
    let date = turbo_query::Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("en").with_reference_date(date).build().unwrap();
    for tail in
        ["1/2 hour ago", "3/4 hours ago", "3 1/2 hours会议", "2 hours会议", "12/25", "1/16", "3/4 at 3pm", "10:30"]
    {
        let text = format!("1200$ {tail}");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        let control = query.analyze(tail).unwrap();
        let other = profile.analyze(tail).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text}: {:?}", plan.filters);
        assert_eq!(plain.filters.len(), 2, "{text}");
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &plan.filters[0].payload else { panic!("{text}") };
        assert_eq!((&text[plan.filters[0].value_span.range()], *amount_f64), ("1200$", 1200.0), "{text}");
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()), "{text}");
        assert_eq!(plain.filters[0].surface, "1200$");
        assert_eq!(plan.free_text, control.free_text, "{text}");
        assert_eq!(plain.free_text, other.free_text, "{text}");
        assert_eq!(plan.filters[1].surface, control.filters[0].surface, "{text}");
        assert_eq!(plain.filters[1].surface, other.filters[0].surface, "{text}");
        assert_eq!(plan.filters[1].payload, control.filters[0].payload, "{text}");
        assert_eq!(plain.filters[1].kind, other.filters[0].kind, "{text}");
    }
}
