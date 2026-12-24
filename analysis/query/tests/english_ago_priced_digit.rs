//! A digit a price sign has taken supplies no day for `ago`: `$5 ago`
//! is a price and an English `ago`, never `5 ago` (5 August) or the
//! month of August. In an English profile the bare `ago` then stays
//! free text. A Spanish or Dutch profile reads a bare `ago` as August
//! with or without the price. A digit that is free to be the day, or a
//! year, still holds `ago` in a Spanish date.

use turbo_query::{Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

/// The temporal filters of `query` as (surface, value text), the same
/// from the one-pass analyzer and from the query profile, with the
/// one-pass free text.
fn read(lang: &str, query: &str) -> (Vec<(String, String)>, String) {
    let reference = Date::new(2026, 7, 14).unwrap();
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let values: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|f| {
            assert_eq!(&query[f.span.range()], f.surface, "{lang} {query}");
            let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
            Some((f.surface.clone(), t.value_text.clone()))
        })
        .collect();
    let analysis = profile.analyze(query).unwrap();
    let profile_values: Vec<_> = analysis
        .filters
        .iter()
        .filter_map(|f| {
            let FilterKind::Temporal(t) = &f.kind else { return None };
            Some((f.surface.clone(), t.value_text.clone()))
        })
        .collect();
    assert_eq!(profile_values, values, "profile {lang} {query}");
    (values, plan.free_text)
}

fn pairs(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    rows.iter().map(|(surface, value)| ((*surface).to_owned(), (*value).to_owned())).collect()
}

/// How many money filters the one-pass analyzer reads in `query`.
fn prices(lang: &str, query: &str) -> usize {
    let reference = Date::new(2026, 7, 14).unwrap();
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters.iter().filter(|f| matches!(f.payload, StructuredFilterPayload::Money { .. })).count()
}

const PRICED: &[&str] = &[
    "$5 ago",
    "€5 ago",
    "5€ ago",
    "£5 ago",
    "$5 Ago",
    "€5.50 ago",
    "$1,200 ago",
    "$12 ago",
    "ago $5",
    "ago €5",
    "paid $5 ago",
    "$5 ago refund",
];

#[test]
fn a_priced_digit_makes_no_august_in_english() {
    for query in PRICED {
        let (found, free) = read("en", query);
        assert_eq!(found, [], "{query}");
        assert!(free.to_ascii_lowercase().contains("ago"), "{query}: {free:?}");
        assert_eq!(prices("en", query), 1, "{query}");
    }
}

#[test]
fn spanish_and_dutch_keep_the_bare_month_beside_a_price() {
    for lang in ["es", "nl"] {
        assert_eq!(read(lang, "ago").0, pairs(&[("ago", "XXXX-08")]), "{lang}");
        for query in PRICED {
            let (found, _) = read(lang, query);
            assert_eq!(found.len(), 1, "{lang} {query}: {found:?}");
            assert_eq!(found[0].1, "XXXX-08", "{lang} {query}");
            assert!(found[0].0.eq_ignore_ascii_case("ago"), "{lang} {query}: the price digit is no day");
            assert_eq!(prices(lang, query), 1, "{lang} {query}");
        }
    }
}

#[test]
fn a_free_digit_or_a_year_still_holds_ago() {
    for lang in ["en", "es", "nl"] {
        for (query, surface, value) in [
            ("5 ago", "5 ago", "XXXX-08-05"),
            ("15 ago", "15 ago", "XXXX-08-15"),
            ("ago 15", "ago 15", "XXXX-08-15"),
            ("15 de ago", "15 de ago", "XXXX-08-15"),
            ("ago 2025", "ago 2025", "2025-08"),
            // The price stands apart from the day or the year.
            ("€5 15 ago", "15 ago", "XXXX-08-15"),
            ("15 ago €5", "15 ago", "XXXX-08-15"),
            ("$5 ago 2025", "ago 2025", "2025-08"),
            ("$5 ago 15", "ago 15", "XXXX-08-15"),
        ] {
            assert_eq!(read(lang, query).0, pairs(&[(surface, value)]), "{lang} {query}");
        }
    }
    assert_eq!(prices("en", "€5 15 ago"), 1);
    assert_eq!(prices("en", "$5 ago 2025"), 1);
}

#[test]
fn a_counted_length_before_ago_is_unchanged() {
    for lang in ["en", "es", "nl"] {
        let (found, free) = read(lang, "$5 2 hours ago");
        assert_eq!(found, pairs(&[("2 hours ago", "2026-07-13T22:00:00")]), "{lang}");
        assert_eq!(free, "", "{lang}");
    }
}
