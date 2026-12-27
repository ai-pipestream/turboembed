//! Names in an author credit stay searchable, even when the gazetteer
//! has a town of the same name (#5124).
use turbo_query::{FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn author_price_and_place_have_separate_spans() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (text, free, paris) in [
        ("books by Alice under 20 dollars", "books Alice", false),
        ("books by Mary Ann under 20 dollars in Paris", "books Mary Ann", true),
        ("books by Alice Walker under 20 dollars", "books Alice Walker", false),
        ("books by Paris Press under 20 dollars", "books Paris Press", false),
        ("books by Alice and Mary Ann under 20 dollars in Paris", "books Alice Mary Ann", true),
        ("books published by University of London under 20 dollars", "books published University London", false),
        ("books by Jane A Austin under 20 dollars", "books Jane Austin", false),
        ("books by Jane Austin under 20 dollars", "books Jane Austin", false),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.free_text, free, "{text}");
        assert_eq!(plain.free_text, free, "{text}");
        assert_eq!(plan.filters.len(), 1 + usize::from(paris));
        assert_eq!(plan.filters.len(), plain.filters.len());
        let price = &plan.filters[0];
        assert_eq!(&text[price.span.range()], "under 20 dollars");
        assert_eq!(&text[price.value_span.range()], "20 dollars");
        assert_eq!(price.comparison, QueryComparisonOp::Lt);
        let StructuredFilterPayload::Money { raw, amount_f64, .. } = &price.payload else { panic!("{text}") };
        assert_eq!((*amount_f64, raw.currency.as_str()), (20.0, "USD"));
        assert_eq!(plain.filters[0].kind, FilterKind::Money(raw.clone()));
        for (wide, narrow) in plan.filters.iter().zip(&plain.filters) {
            assert_eq!(wide.value_span, narrow.span);
            assert_eq!(wide.evidence, narrow.evidence);
            assert_eq!(&text[narrow.span.range()], narrow.surface);
        }
        if paris {
            let place = &plan.filters[1];
            assert_eq!(&text[place.span.range()], "in Paris");
            assert_eq!(&text[place.value_span.range()], "Paris");
            assert_eq!(place.evidence.layer_id, "turbo:locations");
            assert!(matches!(place.payload, StructuredFilterPayload::Place { .. }));
        }
    }
}

#[test]
fn location_searches_keep_their_filters() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for (text, city, country) in [
        ("books in Alice, Texas", "Alice", "US"),
        ("books in Mary, Turkmenistan", "Mary", "TM"),
        ("hotels by Paris", "Paris", "FR"),
        ("books by Alice in London", "London", "GB"),
        ("books by Alice Within London", "London", "GB"),
        ("books by Alice WITHIN Paris", "Paris", "FR"),
        ("books by Alice near Berlin", "Berlin", "DE"),
        ("books by Alice about Paris", "Paris", "FR"),
        ("books by Alice, London", "London", "GB"),
        ("books by Alice from New York", "New York", "US"),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), 1, "{text}");
        assert_eq!(plain.filters.len(), 1, "{text}");
        let place = &plan.filters[0];
        let StructuredFilterPayload::Place { raw, .. } = &place.payload else { panic!("{text}") };
        assert_eq!(raw.country_code.as_ref().unwrap().as_str(), country);
        assert_eq!(&text[place.value_span.range()], city);
        assert_eq!(plain.filters[0].surface, city);
        assert_eq!(plain.filters[0].kind, FilterKind::Place(raw.clone()));
    }
}
