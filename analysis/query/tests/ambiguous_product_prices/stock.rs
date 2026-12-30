//! Check the boundary between a grouped amount and an inventory count.
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile};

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
        "fees apply",
        "fees included",
        "fees waived",
        "fees extra",
        "charges apply",
        "extra charges apply",
        "shipping insurance included",
        "delivery insurance included",
        "insurance available",
        "credit at pickup",
        "returns permitted",
        "loan available",
        "loan options available",
        "loan payments accepted",
        "cash or check",
        "cash or bank transfer",
        "bank transfer or cash",
        "cash or money order",
        "cash or online payment",
        "cash or wire transfer",
        "credit or debit cards",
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

#[test]
fn a_limit_does_not_by_itself_turn_inventory_financing_into_a_count() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for text in [
        "up to €12 500 in inventory financing available at 3pm",
        "the bank offers up to €12 500 in inventory financing available to retailers at 3pm",
        "we paid under €12 500 in inventory shipping costs included in the total at 3pm",
        "under €12 500 in inventory financing charges waived at 3pm",
        "records show over €12 500 in inventory insurance at 3pm",
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(&text[plan.filters[0].value_span.range()], "€12 500", "{text}");
        assert_eq!(plain.filters[0].surface, "€12 500", "{text}");
        assert_eq!(plan.filters[1].surface, "3pm", "{text}");
        assert_eq!(plain.filters[1].surface, "3pm", "{text}");
        assert!(!plan.free_text.contains("500"), "{text}");
        assert!(!plain.free_text.contains("500"), "{text}");
    }
    for item in ["usb cable", "laptops", "office chair"] {
        let text = format!("{item} under $10 100 in inventory financing available");
        let plan = query.analyze(&text).unwrap();
        let plain = profile.analyze(&text).unwrap();
        assert_eq!(&text[plan.filters[0].value_span.range()], "$10", "{text}");
        assert_eq!(plain.filters[0].surface, "$10", "{text}");
        assert!(plan.free_text.contains("100 inventory"), "{text}");
        assert!(plain.free_text.contains("100 inventory"), "{text}");
    }
}

#[test]
fn store_terms_can_share_a_predicate_in_either_order() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (a, b, verb) in [
        ("taxes", "fees", "included"),
        ("all taxes", "delivery charges", "included"),
        ("credit cards", "cash", "accepted"),
        ("credit cards", "checks", "accepted"),
        ("cash", "bank transfer", "accepted"),
        ("cash", "cheque", "accepted"),
        ("cash", "money orders", "accepted"),
        ("cash", "PayPal", "accepted"),
        ("debit cards", "credit cards", "accepted"),
        ("shipping", "insurance", "included"),
        ("returns", "refunds", "permitted"),
    ] {
        for (first, second) in [(a, b), (b, a)] {
            for join in ["and", "or"] {
                for start in ["under $10 100 in stock", "usb cable under $10 100 in inventory"] {
                    let text = format!("{start} {first} {join} {second} {verb}");
                    let plan = query.analyze(&text).unwrap();
                    let plain = profile.analyze(&text).unwrap();
                    assert_eq!(&text[plan.filters[0].value_span.range()], "$10", "{text}");
                    assert_eq!(plain.filters[0].surface, "$10", "{text}");
                    assert!(plan.free_text.contains("100"), "{text}");
                    assert!(plain.free_text.contains("100"), "{text}");
                }
            }
        }
    }
    for text in ["€12 500 in inventory loans and grants available", "€12 500 in stock taxes and dividends included"]
    {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters[0].surface, "€12 500", "{text}");
        assert_eq!(plain.filters[0].surface, "€12 500", "{text}");
    }
}

#[test]
fn a_bank_or_accounting_phrase_keeps_the_amount_in_either_order() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for (a, b, verb) in [
        ("loans", "credit", "available"),
        ("financing", "credit", "available"),
        ("loans", "cash", "available"),
        ("shipping fees", "taxes", "included"),
        ("financing fees", "taxes", "included"),
        ("costs", "taxes", "included"),
    ] {
        for (first, second) in [(a, b), (b, a)] {
            for join in ["and", "or"] {
                for lead in ["", "the bank offers up to ", "records show "] {
                    let text = format!("{lead}€12 500 in inventory {first} {join} {second} {verb} at 3pm");
                    let plan = query.analyze(&text).unwrap();
                    let plain = profile.analyze(&text).unwrap();
                    assert_eq!(&text[plan.filters[0].value_span.range()], "€12 500", "{text}");
                    assert_eq!(plain.filters[0].surface, "€12 500", "{text}");
                    assert_eq!(plan.filters[1].surface, "3pm", "{text}");
                    assert_eq!(plain.filters[1].surface, "3pm", "{text}");
                    assert!(!plan.free_text.contains("500"), "{text}");
                    assert!(!plain.free_text.contains("500"), "{text}");
                }
            }
        }
    }
}
