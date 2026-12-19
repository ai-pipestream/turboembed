//! Country labels attached to Antarctic stations must not capture city queries.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

#[test]
fn italy_stays_free_text_and_zucchelli_keeps_its_names() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (text, place, free_text) in [
        ("Italy", None, "Italy"),
        ("hotels in Italy", None, "hotels Italy"),
        ("Rome, Italy", Some(("Rome", "IT")), "Italy"),
        ("hotels in Como, Italy", Some(("Como", "IT")), "hotels Italy"),
        ("Zucchelli Station", Some(("Zucchelli Station", "AQ")), ""),
        ("Formerly Terra Nova Bay", Some(("Zucchelli Station", "AQ")), ""),
    ] {
        let plan = analyzer.analyze(text).unwrap();
        let places: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|filter| match &filter.payload {
                StructuredFilterPayload::Place { raw, .. } => {
                    Some((raw.canonical_name.as_str(), raw.country_code.as_ref().unwrap().as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(places, place.as_slice(), "{text}");
        assert_eq!(plan.free_text, free_text, "{text}");
    }
}
