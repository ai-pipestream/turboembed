//! A unit written with a combining accent keeps its tail the composed
//! spelling keeps: the decomposed `di\u{301}a` of `día` and `an\u{303}o`
//! of `año` read before a punctuated half tail exactly as `día` and
//! `año` do, and a mark the accent fold drops the same way (`da\u{308}g`
//! of `dag`, `wee\u{308}k` of `week`), in both analyzers, so no duration
//! reads alone before `geleden` or `ago` in any spelling.

use turbo_query::{Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile};

fn analyzers(language: &str) -> (QueryAnalysisProfile, OnePassQueryAnalyzer) {
    let date = Date::new(2026, 7, 14).unwrap();
    (
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(date).build().unwrap(),
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(date).build().unwrap(),
    )
}

fn profile_rows(profile: &QueryAnalysisProfile, query: &str) -> (Vec<(String, String)>, String) {
    let analysis = profile.analyze(query).unwrap();
    let rows = analysis
        .filters
        .iter()
        .map(|filter| {
            let kind = match &filter.kind {
                FilterKind::Temporal(_) => "temporal",
                FilterKind::Money(_) => "money",
                FilterKind::Quantity(_) => "quantity",
                FilterKind::Place(_) => "place",
                FilterKind::Glossary(_) => "glossary",
                FilterKind::Entity(_) => "entity",
            };
            (filter.surface.clone(), kind.to_owned())
        })
        .collect();
    (rows, analysis.free_text)
}

fn one_pass_rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<String>, String) {
    let plan = analyzer.analyze(query).unwrap();
    (plan.filters.iter().map(|filter| filter.surface.clone()).collect(), plan.free_text)
}

/// Each query with a punctuated half tail refuses whole, with the whole
/// phrase left as free text, in the profile and the one-pass analyzer
/// alike, and the decomposed spelling of the unit reads exactly as the
/// composed one: the same no filters and the same free text but for the
/// unit's own spelling.
#[test]
fn a_decomposed_unit_before_a_half_tail_reads_like_its_composed_twin() {
    // (language, unit, decomposed unit, query template).
    let rows: &[(&str, &str, &str, &str)] = &[
        ("es", "día", "di\u{301}a", "1 {}, y medio geleden"),
        ("es", "año", "an\u{303}o", "1 {} - en een half geleden"),
        ("es", "día", "di\u{301}a", "1 {}, y media ago"),
        ("nl", "maand", "maand", "1 {}, en een half geleden"),
        ("en", "month", "month", "1 {}, and a half ago"),
        // Marks outside the acute and the tilde fold away like them, so
        // the decomposed spelling refuses whole the same way: the
        // diaeresis U+0308 and the grave U+0300 on a Dutch unit.
        ("nl", "dag", "da\u{308}g", "1 {}, en een half geleden"),
        ("nl", "dag", "d\u{300}ag", "1 {}, en een half geleden"),
        ("nl", "week", "wee\u{308}k", "1 {}, and a half ago"),
    ];
    let mut failures = Vec::new();
    for &(language, unit, decomposed_unit, template) in rows {
        let (profile, one_pass) = analyzers(language);
        let composed = template.replace("{}", unit);
        let decomposed = template.replace("{}", decomposed_unit);
        let (filters, free) = profile_rows(&profile, &composed);
        if !filters.is_empty() {
            failures.push(format!("profile {language} {composed:?}: keeps {filters:?}, free {free:?}"));
        }
        let (one_pass_filters, one_pass_free) = one_pass_rows(&one_pass, &composed);
        if !one_pass_filters.is_empty() {
            failures
                .push(format!("one-pass {language} {composed:?}: keeps {one_pass_filters:?}, free {one_pass_free:?}"));
        }
        // The decomposed spelling refuses whole the same way: no filter
        // in either analyzer, and the free text is the composed one's
        // but for the unit's own spelling.
        let free_decomposed = free.replace(unit, decomposed_unit);
        let (filters, free_got) = profile_rows(&profile, &decomposed);
        if !filters.is_empty() || free_got != free_decomposed {
            failures.push(format!(
                "profile {language} {decomposed:?}:\n   got {filters:?}, free {free_got:?}\n  want no filter, free {free_decomposed:?}"
            ));
        }
        let (filters, free_got) = one_pass_rows(&one_pass, &decomposed);
        if !filters.is_empty() || free_got != free_decomposed {
            failures.push(format!(
                "one-pass {language} {decomposed:?}:\n   got {filters:?}, free {free_got:?}\n  want no filter, free {free_decompressed:?}",
                free_decompressed = free_decomposed
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
