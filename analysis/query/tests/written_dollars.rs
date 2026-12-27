//! Dollar amounts with a written currency in both query APIs (#5125).
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn written_dollars_are_one_price_filter() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (surface, iso, value) in [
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
    for text in ["part XCDN$40", "part 7$A40", "part $A", "part CDN$"] {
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
