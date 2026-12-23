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

/// The window shows the grammar the unit after every impossible named
/// day, a suffixed one and February 30 too, not only after a plain 31.
/// A suffixed day is an ordinal and counts no unit, so `April 31st kg`
/// stays free text whole. February 30 before a unit now follows its
/// April 31 twin (issue #4812): the month stays beside the quantity,
/// unlike February 31, where 31 kg is a genuine quantity on its own.
#[test]
fn a_unit_after_any_impossible_day_keeps_its_reading() {
    for (query, surfaces, free) in [
        ("April 31st kg", vec![], "April 31st kg"),
        ("February 30 kg", vec!["February", "30 kg"], ""),
        ("February 31 kg", vec!["February", "31 kg"], ""),
    ] {
        for (got, got_free) in both(query) {
            assert_eq!(got, surfaces, "{query}");
            assert_eq!(got_free, free, "{query}");
        }
    }
}

/// A range that ends on a suffixed impossible day reads like its
/// plain-digit twin on both profiles: only the valid half binds, and
/// the end month never becomes the bound (`from May 5 to June 31st` is
/// not May 5 through June). The ending names the day, so it counts no
/// unit and its bare day is no second date.
#[test]
fn a_suffixed_impossible_range_end_reads_like_its_digit_twin() {
    for (suffixed, digits, free) in [
        ("from May 5 to June 31st", "from May 5 to June 31", "June 31st"),
        ("from May 5th to June 31st", "from May 5th to June 31", "June 31st"),
        ("May 5 to June 31st", "May 5 to June 31", "June 31st"),
        ("between May 5 and June 31st", "between May 5 and June 31", "June 31st"),
        ("May 5 through June 31st", "May 5 through June 31", "June 31st"),
        ("May 5 - June 31st", "May 5 - June 31", "June 31st"),
        ("from April 29 to April 31st", "from April 29 to April 31", "April 31st"),
        ("from May 5 to June 31th", "from May 5 to June 31", "June 31th"),
        ("from May 5 to June 31ND", "from May 5 to June 31", "June 31ND"),
        ("May 5 to Sept. 31st", "May 5 to Sept. 31", "Sept 31st"),
        ("from May 5 2026 to June 31st 2026", "from May 5 2026 to June 31 2026", "June 31st 2026"),
        ("from March to April 31st", "from March to April 31", "April 31st"),
        ("from May 5 to June 31st kg", "from May 5 to June 31", "June 31st kg"),
        ("31st June to 5 July", "31 June to 5 July", "31st June"),
        ("31st of June to 5 July", "31 June to 5 July", "31st June"),
        ("31 of June to 5 July", "31 June to 5 July", "31 June"),
    ] {
        let twin = both(digits);
        for ((surfaces, got_free), (want, _)) in both(suffixed).into_iter().zip(twin) {
            assert_eq!(surfaces, want, "{suffixed}");
            assert_eq!(surfaces.len(), 1, "{suffixed}: {surfaces:?}");
            assert!(!surfaces[0].contains("June") && !surfaces[0].contains("April 31"), "{suffixed}: {surfaces:?}");
            assert_eq!(got_free, free, "{suffixed}");
        }
    }
    // The one-pass profile keeps `from` as a lower bound; the document
    // profile reads the plain day, as both do for the digit twin.
    let [(plan, _), (doc, _)] = both("from May 5 to June 31st");
    assert_eq!((plan, doc), (vec!["from May 5".to_owned()], vec!["May 5".to_owned()]));
    for (surfaces, got_free) in both("the 31st of June to the 5th of July") {
        assert_eq!(surfaces, ["the 5th of July".to_owned()]);
        assert_eq!(got_free, "31st June");
    }
}

/// A suffixed day the month can hold still ends or opens its range, and
/// a suffixed day that starts the next date leaves the month range whole.
#[test]
fn valid_suffixed_range_ends_bind_unchanged() {
    for (query, surfaces) in [
        ("from May 5 to June 30th", vec!["from May 5 to June 30th"]),
        ("from May 5 to July 31st", vec!["from May 5 to July 31st"]),
        ("30th of June to 5 July", vec!["30th of June to 5 July"]),
        ("the 30th of June to the 5th of July", vec!["the 30th of June to the 5th of July"]),
        ("between March and April 31st May 2026", vec!["between March and April", "31st May 2026"]),
        ("between March and April 31 kg", vec!["between March and April", "31 kg"]),
    ] {
        for (got, got_free) in both(query) {
            assert_eq!(got, surfaces, "{query}");
            assert_eq!(got_free, "", "{query}");
        }
    }
}
