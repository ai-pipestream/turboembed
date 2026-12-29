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
