//! A model number and a price can look like one space-grouped amount.
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile};

#[test]
fn no_hard_limit_for_two_ambiguous_numbers_after_an_unknown_product() {
    let query = OnePassQueryAnalyzer::builder().with_default_language("en").build().unwrap();
    let profile = QueryAnalysisProfile::builder().with_default_language("en").build().unwrap();
    for product in [
        "laptop 1 200$",
        "hotels 1 200€",
        "airpods 4 129$",
        "switch 2 449€",
        "ipad 10 349$",
        "macbook air 13 999$",
        "galaxy s 24 899€",
        "office 365 100$",
        "fiat 500 800€",
        "nintendo switch 2 449€",
        "ryzen 7 300$",
        "surface pro 11 999$",
        "kindle 12 109€",
        "boeing 747 400$",
        "golf 8 500€",
    ] {
        for tail in ["", " at 3pm"] {
            let text = format!("{product}{tail}");
            let plan = query.analyze(&text).unwrap();
            let plain = profile.analyze(&text).unwrap();
            let n = usize::from(!tail.is_empty());
            assert_eq!(plan.filters.len(), n, "{text}: {:?}", plan.filters);
            assert_eq!(plain.filters.len(), n, "{text}");
            let search = product.trim_end_matches(['$', '€']);
            assert_eq!(plan.free_text, search, "{text}");
            assert_eq!(plain.free_text, search, "{text}");
            if n > 0 {
                assert_eq!(plan.filters[0].surface, "3pm");
                assert_eq!(plain.filters[0].surface, "3pm");
            }
        }
    }
}
