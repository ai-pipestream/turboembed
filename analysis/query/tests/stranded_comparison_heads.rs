//! A comparison head that no filter takes in stays in the plan's free text,
//! even when its words are stopwords of the profile language (`more than`,
//! `más de`, `meer dan`). Without this guard the head vanished from the
//! plan: the filter beside it did not hold it and the stopword step dropped
//! it, so the caller saw a plain value where the user asked for a bound.

use turbo_query::{Date, OnePassQueryAnalyzer, OnePassQueryPlan};

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// The words of `head`, the start of `query`, that the plan lost: each is
/// neither inside a filter nor among the residual terms. A head with no
/// filter after it bounds nothing, so the stopword step may drop it.
fn lost_head_words(plan: &OnePassQueryPlan, head: &str) -> Vec<String> {
    if !plan.filters.iter().any(|f| f.span.end as usize > head.len()) {
        return Vec::new();
    }
    let field = &plan.fields[0];
    field
        .bm25_terms
        .iter()
        .filter(|t| (t.span.end as usize) <= head.len() && t.surface.chars().any(char::is_alphabetic))
        .filter(|t| !plan.filters.iter().any(|f| f.span.overlaps(t.span)))
        .filter(|t| !plan.residual_terms.iter().any(|r| r.span == t.span))
        .map(|t| t.surface.clone())
        .collect()
}

fn overlapping_filters(plan: &OnePassQueryPlan) -> bool {
    plan.filters.windows(2).any(|pair| pair[0].span.overlaps(pair[1].span))
}

/// Each row is a query and the comparison head it starts with.
const HEADED: &[(&str, &str)] = &[
    ("more than 3 days from today", "more than"),
    ("more than today", "more than"),
    ("MORE THAN TODAY", "MORE THAN"),
    ("More Than tomorrow", "More Than"),
    ("more-than today", "more-than"),
    ("more  than today", "more  than"),
    ("more than\n3 days from today", "more than"),
    ("no more than today", "no more than"),
    ("not less than today", "not less than"),
    ("no less than 3 days after christmas", "no less than"),
    ("not over 3 days after christmas", "not over"),
    ("at most 3 days ago", "at most"),
    ("at least 3 days from today", "at least"),
    ("up to 3 days after christmas", "up to"),
    ("over 3 days after christmas", "over"),
    ("under 3 days after christmas", "under"),
    ("below today", "below"),
    ("fewer than 3 days after christmas", "fewer than"),
    ("longer than today", "longer than"),
    ("higher than today", "higher than"),
    ("más de 3 días a partir de hoy", "más de"),
    ("mas de 3 dias a partir de hoy", "mas de"),
    ("más de hoy", "más de"),
    ("MÁS DE HOY", "MÁS DE"),
    ("más  de hoy", "más  de"),
    ("ma\u{301}s de hoy", "ma\u{301}s de"),
    ("mas de hoy", "mas de"),
    ("menos de hoy", "menos de"),
    ("no más de hoy", "no más de"),
    ("no menos de hoy", "no menos de"),
    ("más de navidad", "más de"),
    ("más de 3 días después de navidad", "más de"),
    ("menos de 3 días antes de navidad", "menos de"),
    ("no más de 3 días antes de navidad", "no más de"),
    ("al menos 3 días después de navidad", "al menos"),
    ("por lo menos 3 días después de navidad", "por lo menos"),
    ("como máximo 3 días antes de navidad", "como máximo"),
    ("meer dan vandaag", "meer dan"),
    ("minder dan 3 dagen voor kerstmis", "minder dan"),
    ("niet meer dan 3 dagen na kerstmis", "niet meer dan"),
    ("niet minder dan vandaag", "niet minder dan"),
    ("langer dan vandaag", "langer dan"),
    ("korter dan 3 dagen voor kerstmis", "korter dan"),
    ("menos de 5 kg", "menos de"),
    ("más de 5 dólares", "más de"),
    ("meer dan 5 euro", "meer dan"),
    ("minder dan 5 kg", "minder dan"),
];

#[test]
fn a_comparison_head_no_filter_takes_stays_in_free_text() {
    let mut misses = Vec::new();
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for &(query, head) in HEADED {
            let plan = analyzer.analyze(query).unwrap();
            assert!(!overlapping_filters(&plan), "{lang} {query:?}: {:?}", plan.filters);
            let lost = lost_head_words(&plan, head);
            if !lost.is_empty() {
                misses.push(format!("{lang} {query:?}: lost {lost:?}, free text {:?}", plan.free_text));
            }
        }
    }
    assert!(misses.is_empty(), "{} lost heads:\n{}", misses.len(), misses.join("\n"));
}

#[test]
fn a_stranded_head_keeps_its_own_words_and_marks_them_stopwords() {
    let plan = analyzer("en").analyze("more than today").unwrap();
    assert_eq!(plan.filters.len(), 1);
    assert_eq!(plan.filters[0].surface, "today");
    let words: Vec<(&str, bool)> = plan.residual_terms.iter().map(|t| (t.surface.as_str(), t.is_stopword)).collect();
    assert_eq!(words, [("more", true), ("than", true)]);
    assert_eq!(plan.free_text, "more than");
    let plan = analyzer("es").analyze("más de hoy").unwrap();
    assert_eq!(plan.free_text, "más de");
    let plan = analyzer("nl").analyze("niet meer dan 3 dagen na kerstmis").unwrap();
    assert_eq!(plan.free_text, "niet");
}

#[test]
fn stopwords_away_from_a_bounded_value_are_still_dropped() {
    for (lang, query, free_text) in [
        ("en", "more than words", "words"),
        ("en", "more than words today", "words"),
        ("en", "flights over paris", "flights"),
        ("en", "the report from today", "report"),
        ("es", "más de palabras", "palabras"),
        ("es", "el informe de hoy", "informe"),
        ("nl", "meer dan woorden", "woorden"),
        ("en", "no more than 3 days ago", ""),
        ("en", "more than 3 days from today", ""),
        ("en", "more than $5", ""),
    ] {
        let plan = analyzer(lang).analyze(query).unwrap();
        assert_eq!(plan.free_text, free_text, "{lang} {query:?}: {:?}", plan.filters);
    }
}
