//! A clock beside `ago` supplies no day or year for a Spanish date:
//! `hour ago 3pm` is an English `hour ago` and the clock 15:00, never
//! August. The digits of `3pm`, `3 pm`, `3p.m.`, `3:30` and `15:00` are
//! the clock's own. A plain day or year beside `ago` still holds it
//! (`hour ago 15`, `ago 2025`).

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

#[test]
fn a_clock_after_an_english_unit_and_ago_makes_no_august() {
    for lang in ["en", "es", "nl"] {
        for (query, clock, value) in [
            ("hour ago 3pm", "3pm", "T15"),
            ("hours ago 9am", "9am", "T09"),
            ("hour ago 3PM", "3PM", "T15"),
            ("hour ago 3 pm", "3 pm", "T15"),
            ("hour ago 3p.m.", "3p.m.", "T15"),
            ("hour ago 3:30", "3:30", "T03:30"),
            ("hour ago 15:00", "15:00", "T15:00"),
            ("week ago 10:30", "10:30", "T10:30"),
            ("minutes ago 11pm", "11pm", "T23"),
            ("½ $5 hour ago 3pm", "3pm", "T15"),
        ] {
            let (found, free) = read(lang, query);
            assert_eq!(found, pairs(&[(clock, value)]), "{lang} {query}");
            assert!(free.contains("ago"), "{lang} {query}: {free:?}");
        }
    }
    assert_eq!(prices("en", "½ $5 hour ago 3pm"), 1);
}

#[test]
fn a_counted_length_keeps_its_point_beside_the_clock() {
    for lang in ["en", "es", "nl"] {
        let (found, free) = read(lang, "2 hours ago 3pm");
        assert_eq!(found, pairs(&[("2 hours ago", "2026-07-13T22:00:00"), ("3pm", "T15")]), "{lang}");
        assert_eq!(free, "", "{lang}");
        // No clock: the pinned reading of the English unit alone.
        let (found, free) = read(lang, "½ $5 hour ago");
        assert_eq!((found, free.as_str()), (vec![], "hour ago"), "{lang}");
    }
}

#[test]
fn a_day_or_a_year_beside_ago_keeps_the_spanish_date() {
    for lang in ["en", "es", "nl"] {
        for (query, surface, value) in [
            ("15 ago", "15 ago", "XXXX-08-15"),
            ("ago 2025", "ago 2025", "2025-08"),
            ("hour ago 15", "ago 15", "XXXX-08-15"),
            ("½ $5 hour ago 15", "ago 15", "XXXX-08-15"),
            // The day holds `ago`, and the clock joins the date.
            ("15 de ago 3pm", "15 de ago 3pm", "XXXX-08-15T15"),
            ("ago 15 3pm", "ago 15 3pm", "XXXX-08-15T15"),
        ] {
            assert_eq!(read(lang, query).0, pairs(&[(surface, value)]), "{lang} {query}");
        }
    }
}

#[test]
fn a_bare_ago_beside_a_clock_follows_the_profile() {
    // No English unit: English leaves `ago` as free text, while Spanish
    // and Dutch read the month as they do for `ago` alone.
    for query in ["ago 3pm", "3pm ago", "ago 3:30"] {
        let (found, free) = read("en", query);
        assert_eq!(found.len(), 1, "{query}: {found:?}");
        assert!(found[0].1.starts_with("T"), "{query}: {found:?}");
        assert_eq!(free, "ago", "{query}");
    }
    for lang in ["es", "nl"] {
        for query in ["ago 3pm", "3pm ago"] {
            let (found, _) = read(lang, query);
            assert_eq!(found.len(), 2, "{lang} {query}: {found:?}");
            assert!(found.iter().any(|(surface, value)| surface == "ago" && value == "XXXX-08"), "{lang} {query}");
        }
    }
}
