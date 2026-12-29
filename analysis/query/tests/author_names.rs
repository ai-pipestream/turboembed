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
        ("books by State University of New York under 20 dollars", "books State University New York", false),
        ("books by Mary Ann and New York Press under 20 dollars", "books Mary Ann New York Press", false),
        ("books by Alice Walker and Los Angeles Times under 20 dollars", "books Alice Walker Los Angeles Times", false),
        ("books by Jane A. Austin under 20 dollars", "books Jane Austin", false),
        ("books by D. H. Lawrence under 20 dollars", "books D H Lawrence", false),
        ("books by D.H. Lawrence under 20 dollars", "books D.H Lawrence", false),
        ("books by J.R.R. Austin under 20 dollars", "books J.R.R Austin", false),
        ("books by Alice & Mary Ann under 20 dollars in Paris", "books Alice Mary Ann", true),
        ("books by Alice or Mary Ann under 20 dollars in Paris", "books Alice Mary Ann", true),
        ("books published by the University of London under 20 dollars", "books published University London", false),
        ("articles published by The New York Times under 20 dollars", "articles published New York Times", false),
        ("books by J. London under 20 dollars", "books J London", false),
        ("books by A Austin under 20 dollars", "books Austin", false),
        ("books by A J Austin under 20 dollars", "books J Austin", false),
        ("books by Alice and A Austin under 20 dollars", "books Alice Austin", false),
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
        ("books by Alice. London", "London", "GB"),
        ("BOOKS BY ALICE ON PARIS", "PARIS", "FR"),
        ("Books by Alice For London", "London", "GB"),
        ("Books by Alice Inside London", "London", "GB"),
        ("books by Alice Throughout London", "London", "GB"),
        ("BOOKS BY ALICE TOWARDS PARIS", "PARIS", "FR"),
        ("books by Alice Opposite London", "London", "GB"),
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

#[test]
fn time_and_range_words_end_a_credit() {
    use turbo_analysis_layers::Date;
    let day = Date::new(2026, 7, 14).unwrap();
    let query = OnePassQueryAnalyzer::builder().with_reference_date(day).build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_reference_date(day).build().unwrap();
    for (text, city) in [
        ("books by Friday London", "London"),
        ("books by Alice Friday Paris", "Paris"),
        ("papers by Monday Paris", "Paris"),
        ("articles by July Paris", "Paris"),
        ("books by Christmas London", "London"),
        ("BOOKS BY ALICE TODAY LONDON", "LONDON"),
        ("BOOKS BY ALICE BETWEEN LONDON AND PARIS", "PARIS"),
    ] {
        let plan = query.analyze(text).unwrap();
        let plain = profile.analyze(text).unwrap();
        assert_eq!(plan.filters.len(), 2, "{text}");
        assert_eq!(plain.filters.len(), 2, "{text}");
        assert_eq!(&text[plan.filters[1].value_span.range()], city);
        assert_eq!(plain.filters[1].surface, city);
        assert!(matches!(plan.filters[1].payload, StructuredFilterPayload::Place { .. }));
        assert!(matches!(plain.filters[1].kind, FilterKind::Place(_)));
        if text.contains("BETWEEN") {
            assert_eq!(plain.filters[0].surface, "LONDON");
        } else {
            assert!(matches!(plan.filters[0].payload, StructuredFilterPayload::Temporal { .. }));
        }
    }
}

#[test]
fn articles_follow_each_credit_join() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for join in ["and", "or", "&"] {
        for (second, terms) in
            [("The New York Times", "New York Times"), ("the University of London", "University London")]
        {
            for (first, first_terms) in [("Alice", "Alice"), ("The Guardian", "Guardian")] {
                let text = format!("articles published by {first} {join} {second} under 20 dollars");
                let expected = format!("articles published {first_terms} {terms}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.free_text, expected, "{text}");
                assert_eq!(plain.free_text, expected, "{text}");
                assert_eq!(plan.filters.len(), 1, "{text}");
                assert_eq!(plain.filters.len(), 1, "{text}");
                assert_eq!(plain.filters[0].surface, "20 dollars");
                assert_eq!(plan.filters[0].comparison, QueryComparisonOp::Lt);
            }
        }
    }
}

#[test]
fn spatial_prepositions_end_a_credit_in_any_case() {
    let query = OnePassQueryAnalyzer::builder().build().unwrap();
    let profile = QueryAnalysisProfile::builder().build().unwrap();
    for cue in [
        "nearby",
        "round",
        "onto",
        "upon",
        "without",
        "surrounding",
        "aboard",
        "amid",
        "amidst",
        "amongst",
        "astride",
        "atop",
    ] {
        let mut chars = cue.chars();
        let cap = format!("{}{}", chars.next().unwrap().to_uppercase(), chars.as_str());
        let up = cue.to_uppercase();
        for word in [cue, cap.as_str(), up.as_str()] {
            for city in ["London", "Paris"] {
                let text = format!("books by Alice {word} {city}");
                let plan = query.analyze(&text).unwrap();
                let plain = profile.analyze(&text).unwrap();
                assert_eq!(plan.filters.len(), 1, "{text}");
                assert_eq!(plain.filters.len(), 1, "{text}");
                let StructuredFilterPayload::Place { raw, .. } = &plan.filters[0].payload else {
                    panic!("{text}: expected place, got {:?}", plan.filters[0])
                };
                assert_eq!(raw.canonical_name.as_str(), city, "{text}");
                assert_eq!(&text[plan.filters[0].value_span.range()], city);
                assert_eq!(plain.filters[0].surface, city);
                assert!(plan.free_text.contains("Alice"), "{text}");
            }
        }
    }
    let text = "books by Alice Nearby New York under 20 dollars";
    let plan = query.analyze(text).unwrap();
    let plain = profile.analyze(text).unwrap();
    assert_eq!(plan.filters.len(), 2, "{text}");
    assert_eq!(plain.filters.len(), 2, "{text}");
    let StructuredFilterPayload::Place { raw, .. } = &plan.filters[0].payload else { panic!("{text}") };
    assert_eq!(raw.canonical_name.as_str(), "New York", "{text}");
    assert_eq!(&text[plan.filters[0].value_span.range()], "New York");
    assert!(plan.free_text.contains("Alice"), "{text}");
}
