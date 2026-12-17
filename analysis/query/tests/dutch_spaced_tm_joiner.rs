//! Spaced Dutch `t/m` (tot en met, "up to and including") between two
//! numbers is the range joiner, not tonnes: `31 t / m 2 juli` reads no
//! quantity `31 t` in any profile. The guard accepts the same spacing
//! the time grammar does around `/`: any whitespace gap with no
//! paragraph break, so a single line break still joins while a blank
//! line does not. A tonne glued to its cubic metres (`2 t / m3`) keeps
//! its reading. Reference: 2026-07-14.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The surface of each quantity filter in `query`.
fn quantities(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Quantity { .. }))
        .map(|f| f.surface.clone())
        .collect()
}

#[test]
fn spaced_tm_between_two_numbers_is_no_tonne() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for query in [
            "31 t/m 2 juli",
            "31 t / m 2 juli",
            "31 t/ m 2 juli",
            "31 t /m 2 juli",
            "5 t / m 10",
            "5 t/ m 10",
            "5 t /m 10",
            "5 t\n/ m 10",
        ] {
            let got = quantities(&analyzer, query);
            if !got.is_empty() {
                failures.push(format!("{lang} {query:?}: got {got:?}; want no quantity"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn glued_or_split_tonne_keeps_its_reading() {
    let mut failures = Vec::new();
    for lang in LANGUAGES {
        let analyzer = analyzer(lang);
        for (query, want) in [
            ("2 t / m3", "2 t"),
            ("2 t/m3", "2 t"),
            ("5 t\n\n/m 10", "5 t"),
            ("5 t /\n\nm 10", "5 t"),
            ("5 t / m\n\n10", "5 t"),
        ] {
            let got = quantities(&analyzer, query);
            if got != [want] {
                failures.push(format!("{lang} {query:?}: got {got:?}; want [{want:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A capital `M` joins too: `1 t / M 3` reads no quantity in `en`
/// and `es`, pinning the upper-case arm of the guard.
#[test]
fn spaced_tm_capital_m_is_no_tonne() {
    let mut failures = Vec::new();
    for lang in ["en", "es"] {
        let got = quantities(&analyzer(lang), "1 t / M 3");
        if !got.is_empty() {
            failures.push(format!("{lang} \"1 t / M 3\": got {got:?}; want no quantity"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Dropping `2020 t` as a spaced `t/m` joiner must not let the raw
/// quantity hide the start year temporal in `en` and `es`.
#[test]
fn spaced_tm_year_pair_keeps_both_years() {
    let mut failures = Vec::new();
    for lang in ["en", "es"] {
        let plan = analyzer(lang).analyze("2020 t / m 2026").unwrap();
        let temporals: Vec<&str> = plan
            .filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| f.surface.as_str())
            .collect();
        let qty_count =
            plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Quantity { .. })).count();
        if temporals != ["2020", "2026"] || qty_count != 0 {
            failures.push(format!(
                "{lang} \"2020 t / m 2026\": temporals {temporals:?}, qty_count {qty_count}; want [\"2020\", \"2026\"] and 0"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
