//! Ordinal-suffixed digit days the grammar accepts anyway (`31th`,
//! `31nd`, `31rd`, Dutch `31ste` and `31e`) refuse the month and year
//! exactly like plain digits, on both public profiles. Valid ordinals
//! (`31st`, `30th`) and quantity neighbours (`31 kg`) are untouched.

use turbo_analysis_layers::Date;
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile};

fn one_pass() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn spanish() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn dutch() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn doc_profile() -> QueryAnalysisProfile {
    QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap())
}

/// The temporal surfaces and the free text, on both profiles.
fn both(query: &str) -> [(Vec<String>, String); 2] {
    let plan = one_pass().analyze(query).unwrap();
    let doc = doc_profile().analyze(query).unwrap();
    [
        (plan.filters.iter().map(|f| f.surface.clone()).collect(), plan.free_text),
        (doc.filters.iter().map(|f| f.surface.clone()).collect(), doc.free_text),
    ]
}

/// Every profile must leave the whole query free: no filter stands.
#[test]
fn wrong_suffix_days_stay_free_text_in_both_profiles() {
    for (analyzer_check, query, free) in [
        (false, "April 31th", "April 31th"),
        (false, "April 31th 2026", "April 31th 2026"),
        (false, "June 31nd", "June 31nd"),
        (false, "September 31rd 2026", "September 31rd 2026"),
        (false, "APRIL 31TH 2026", "APRIL 31TH 2026"),
        (false, "31TH of April 2026", "31TH April 2026"),
        (false, "April 31 st 2026", "April 31 st 2026"),
        (false, "31 st of April 2026", "31 st April 2026"),
        (false, "meetings April 31th 2026 notes", "meetings April 31th 2026 notes"),
        (true, "abril 31th 2026", "abril 31th 2026"),
        (true, "31th de abril de 2026", "31th de abril de 2026"),
    ] {
        for (surfaces, got_free) in both(query) {
            assert!(surfaces.is_empty(), "{query}: {surfaces:?}");
            assert_eq!(got_free, free, "{query}");
        }
        if analyzer_check {
            let plan = spanish().analyze(query).unwrap();
            assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        }
    }
    for query in ["31ste april 2026", "31e april 2026", "april 31ste 2026"] {
        for (surfaces, got_free) in both(query) {
            assert!(surfaces.is_empty(), "{query}: {surfaces:?}");
            assert_eq!(got_free, query, "{query}");
        }
        let plan = dutch().analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}

/// A range with a wrong-suffix endpoint binds only the valid half, in
/// English on both profiles; in Dutch the wrong-suffix twin reads exactly
/// like its plain-digit twin, whatever the range grammar does with it.
#[test]
fn wrong_suffix_endpoints_keep_only_the_valid_half() {
    for (surfaces, got_free) in both("between April 31th and May 2") {
        assert_eq!(surfaces, ["May 2".to_owned()]);
        assert_eq!(got_free, "April 31th");
    }
    let digit_twin = dutch().analyze("tussen 31 april en 2 mei").unwrap();
    let suffix_twin = dutch().analyze("tussen 31ste april en 2 mei").unwrap();
    let digit_surfaces: Vec<_> = digit_twin.filters.iter().map(|f| f.surface.clone()).collect();
    let suffix_surfaces: Vec<_> = suffix_twin.filters.iter().map(|f| f.surface.clone()).collect();
    assert_eq!(suffix_surfaces, digit_surfaces);
    assert!(!suffix_surfaces.iter().any(|s| s.contains("april")), "{suffix_surfaces:?}");
    let digit_doc = doc_profile().analyze("tussen 31 april en 2 mei").unwrap();
    let suffix_doc = doc_profile().analyze("tussen 31ste april en 2 mei").unwrap();
    let digit_surfaces: Vec<_> = digit_doc.filters.iter().map(|f| f.surface.clone()).collect();
    let suffix_surfaces: Vec<_> = suffix_doc.filters.iter().map(|f| f.surface.clone()).collect();
    assert_eq!(suffix_surfaces, digit_surfaces);
    assert!(!suffix_surfaces.iter().any(|s| s.contains("april")), "{suffix_surfaces:?}");
}

/// Valid ordinals and genuine quantity neighbours keep their readings:
/// nothing here is an impossible date, so no filter may be refused.
#[test]
fn valid_ordinals_and_quantity_neighbours_bind_unchanged() {
    for (query, surfaces, free) in [
        ("April 30th 2026", vec!["April 30th 2026"], ""),
        ("May 31st 2026", vec!["May 31st 2026"], ""),
        ("April 31 kg", vec!["April", "31 kg"], ""),
    ] {
        for (got, got_free) in both(query) {
            assert_eq!(got, surfaces, "{query}");
            assert_eq!(got_free, free, "{query}");
        }
    }
    // A valid Dutch named date still binds on the one-pass profile with
    // Dutch as the default language; the document profile leaves Dutch
    // named dates unbound by default, as before this change.
    let plan = dutch().analyze("31 maart 2026").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.clone()).collect();
    assert_eq!(surfaces, ["31 maart 2026"]);
    assert_eq!(plan.free_text, "");
    // The valid `st` control is refused like any impossible named day.
    for (surfaces, got_free) in both("April 31st 2026") {
        assert!(surfaces.is_empty(), "April 31st 2026: {surfaces:?}");
        assert_eq!(got_free, "April 31st 2026");
    }
}
