//! Dollar amounts with a written currency in both query APIs (#5125).
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn written_dollars_are_one_price_filter() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (surface, iso, value) in [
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
        "part _CDN$40 per hour",
        "part _AU$40 per hour",
        "part $A40_1",
        "part $US40_1",
        "part CDN$40_1 per hour",
        "part $A4４ per hour",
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
