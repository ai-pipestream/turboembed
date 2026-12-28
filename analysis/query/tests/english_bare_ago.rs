//! Regression tests for the bare-English-ago fix: a bare English `ago` must not become an
//! August filter through the Spanish month abbreviation. In a profile whose
//! default language is English, text the script detector tags `und` reads as
//! English-only, so the ambiguous Spanish abbreviation `ago` stays free text
//! unless a duration precedes it. The Spanish reading of `ago`/`agosto` is
//! unchanged when the profile default is Spanish.

use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn en_analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap()
}

fn es_analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 17).unwrap())
        .build()
        .unwrap()
}

fn temporal_surfaces(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
        .map(|f| f.surface.clone())
        .collect()
}

#[test]
fn bare_english_ago_stays_free_text() {
    let en = en_analyzer();
    // No amount precedes `ago`, so the English grammar reads nothing and the
    // Spanish grammar must not claim it as the agosto abbreviation.
    for query in ["ago", "notes ago", "Ago", "emails from ago"] {
        let plan = en.analyze(query).unwrap();
        assert!(
            plan.filters.iter().all(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: unexpected temporal filter in {plan:?}"
        );
    }
}

#[test]
fn within_one_hour_ago_keeps_only_the_english_duration() {
    let en = en_analyzer();
    let plan = en.analyze("within one hour ago").unwrap();
    let temporals: Vec<_> = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), t)),
            _ => None,
        })
        .collect();
    let [(surface, t)] = temporals.as_slice() else { panic!("within one hour ago: {temporals:?}") };
    assert_eq!(*surface, "within one hour");
    assert_eq!(t.kind, TimeKind::DateTimeRange);
    assert_eq!(
        (t.start_epoch_seconds, t.end_epoch_seconds),
        (Some(local("2026-07-17T00:00")), Some(local("2026-07-17T01:00")))
    );
    // The trailing `ago` is not an August month filter.
    assert!(!plan.filters.iter().any(|f| matches!(&f.payload, StructuredFilterPayload::Temporal(t) if t.kind == TimeKind::DateRange && t.value_text == "XXXX-08")));
}

#[test]
fn english_duration_ago_still_resolves() {
    let en = en_analyzer();
    let plan = en.analyze("2 hours ago").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("2 hours ago") };
    assert_eq!(filter.surface, "2 hours ago");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("2 hours ago: {filter:?}") };
    assert_eq!(t.kind, TimeKind::DateTime);
    assert_eq!(
        (t.start_epoch_seconds, t.end_epoch_seconds),
        (Some(local("2026-07-16T22:00")), Some(local("2026-07-16T23:00")))
    );
}

#[test]
fn unambiguous_spanish_months_keep_reading_in_english_default_profile() {
    let en = en_analyzer();
    // `agosto` is not an English word, so it stays a Spanish month filter.
    assert_eq!(temporal_surfaces(&en, "agosto"), ["agosto"]);
    assert_eq!(temporal_surfaces(&en, "meetings lunes"), ["lunes"]);
    assert_eq!(temporal_surfaces(&en, "a las 3h"), ["3h"]);
}

#[test]
fn ago_inside_an_address_opens_no_august_filter() {
    let en = en_analyzer();
    // The document grammar's address skip already silences every token the document
    // lexer reads as an address, so an `ago` in a path or query string
    // stays free text where the Spanish month reading could apply.
    for query in ["notes https://x.example/ago", "https://x.example/ago notes", "see https://x.example/a?b=ago end"] {
        let plan = en.analyze(query).unwrap();
        assert!(
            plan.filters.iter().all(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: unexpected temporal filter in {plan:?}"
        );
    }
}

#[test]
fn spanish_default_profile_keeps_ago_as_august() {
    let es = es_analyzer();
    assert_eq!(temporal_surfaces(&es, "agosto"), ["agosto"]);
    assert_eq!(temporal_surfaces(&es, "ago"), ["ago"]);
    assert_eq!(temporal_surfaces(&es, "notas de ago"), ["ago"]);
    let plan = es.analyze("ago").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("ago: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("ago: {filter:?}") };
    assert_eq!(t.kind, TimeKind::DateRange);
    assert_eq!(t.value_text, "XXXX-08");
}

/// The value text of each temporal filter in `query`.
fn temporal_values(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => Some(t.value_text.clone()),
            _ => None,
        })
        .collect()
}

/// An `ago` held by a number is a Spanish date, not an English cursor: the
/// English default profile keeps its day and month, as for `sep`.
#[test]
fn ago_next_to_a_number_stays_a_spanish_date() {
    let en = en_analyzer();
    for (query, value) in [
        ("15 de ago", "XXXX-08-15"),
        ("15 ago", "XXXX-08-15"),
        ("ago 15", "XXXX-08-15"),
        ("ago 2025", "2025-08"),
        ("ago de 2025", "2025-08"),
        ("ago-2025", "2025-08"),
        ("01-ago-2025", "2025-08-01"),
        ("01-AGO-2025", "2025-08-01"),
    ] {
        assert_eq!(temporal_values(&en, query), [value], "{query}");
    }
    // A duration before `ago` is not a number held by it.
    assert_eq!(temporal_surfaces(&en, "years ago"), Vec::<String>::new());
}

/// The `und` reading changes the annotator's output, so it changes its
/// configuration fingerprint.
#[test]
fn und_as_english_changes_the_config_hash() {
    use turbo_analysis::Annotator;
    use turbo_query::QueryTimeAnnotator;
    let plain = QueryTimeAnnotator::spanish(None).config_hash();
    assert_ne!(plain, QueryTimeAnnotator::spanish(None).with_und_as_english().config_hash());
    assert_eq!(plain, QueryTimeAnnotator::spanish(None).config_hash());
}

/// A neighbouring Spanish trigger opens a window, but the window may not
/// carry a bare English `ago` to the Spanish grammar: `ago` stays free
/// text in every shape, while the neighbour keeps its own filter.
#[test]
fn a_bare_ago_in_a_neighbour_window_stays_free_text() {
    let en = en_analyzer();
    for (query, want) in [
        ("it happened long ago in may", &["in may"][..]),
        ("emails from ago in may", &["in may"][..]),
        ("within one hour ago in may", &["within one hour", "in may"][..]),
        ("may ago", &["may"][..]),
        ("ago lunes", &["lunes"][..]),
        ("hoy ago", &["hoy"][..]),
        ("ago hoy", &["hoy"][..]),
        ("ago enero", &["enero"][..]),
        ("ago mar", &["mar"][..]),
        ("feb ago", &["feb"][..]),
        ("ago. in may", &["in may"][..]),
        ("since ago may", &["may"][..]),
        ("ago, lunes, hoy", &["lunes", "hoy"][..]),
        // The control: `june` opens no Spanish window.
        ("long ago in june", &["in june"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|s| s.to_string()).collect();
        assert_eq!(temporal_surfaces(&en, query), want, "{query}");
    }
}

/// A spelled Spanish number word holds `ago` as a date exactly where a
/// digit does, in an English-default profile.
#[test]
fn a_spelled_number_holds_ago_as_a_spanish_date() {
    let en = en_analyzer();
    for (query, value) in [
        ("cinco ago", "XXXX-08-05"),
        ("quince de ago", "XXXX-08-15"),
        ("ago quince", "XXXX-08-15"),
        ("dos ago", "XXXX-08-02"),
    ] {
        assert_eq!(temporal_values(&en, query), [value], "{query}");
    }
    // The duration and digit controls are unchanged.
    assert_eq!(temporal_surfaces(&en, "years ago"), Vec::<String>::new());
    assert_eq!(temporal_values(&en, "15 de ago"), ["XXXX-08-15"]);
    assert_eq!(temporal_surfaces(&en, "within one hour ago"), ["within one hour"]);
}

#[test]
fn a_priced_fraction_cannot_supply_the_day_of_august() {
    use turbo_query::{FilterKind, QueryAnalysisProfile};

    let reference = Date::new(2026, 7, 14).unwrap();
    for lang in ["en", "es", "nl"] {
        let analyzer =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        let profile =
            QueryAnalysisProfile::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        let august = if lang == "en" { &[][..] } else { &["XXXX-08"][..] };
        for (query, expected) in [
            ("ago", august),
            ("€5 1/2 ago", august),
            ("$5 1/2 Ago", august),
            ("5€ 1/3 ago", august),
            ("€12.5 1/4 ago", august),
            ("15 ago", &["XXXX-08-15"][..]),
            ("ago 15", &["XXXX-08-15"][..]),
            ("€5 1/2 ago 15", &["XXXX-08-15"][..]),
            ("€5 1/2 hour ago", &["2026-07-13T23:30:00"][..]),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let analysis = profile.analyze(query).unwrap();
            let values: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|f| {
                    assert_eq!(&query[f.span.range()], f.surface);
                    let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
                    Some(t.value_text.as_str())
                })
                .collect();
            let profile_values: Vec<_> = analysis
                .filters
                .iter()
                .filter_map(|f| {
                    assert_eq!(&query[f.span.range()], f.surface);
                    let FilterKind::Temporal(t) = &f.kind else { return None };
                    Some(t.value_text.as_str())
                })
                .collect();
            assert_eq!(values, expected, "plan {lang} {query}");
            assert_eq!(profile_values, expected, "profile {lang} {query}");
            if lang == "en" && query == "€5 1/2 ago" {
                assert_eq!(plan.free_text, "1 2 ago");
                assert!(analysis.free_text.ends_with("ago"), "{}", analysis.free_text);
                assert_eq!(plan.filters.len(), 1);
                assert_eq!(analysis.filters.len(), 1);
                assert!(matches!(plan.filters[0].payload, StructuredFilterPayload::Money { amount_f64: 5.0, .. }));
                assert!(matches!(analysis.filters[0].kind, FilterKind::Money(_)));
            }
        }
    }
}

/// After an English duration unit the word is the English `ago` in every
/// profile, even where its amount went to a price: it reads no August in
/// the Spanish or Dutch profile either. A day number or a year beside it
/// still holds the Spanish date, and a bare `ago` in a Spanish profile
/// still reads as August.
#[test]
fn ago_after_an_english_unit_reads_no_august_after_a_price() {
    let reference = Date::new(2026, 7, 14).unwrap();
    for lang in ["es", "nl"] {
        let analyzer =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        for (query, price) in [
            ("½ $5 hour ago", Some("$5")),
            ("½ €5 hour ago", Some("€5")),
            ("½ £5 hour ago", Some("£5")),
            ("$5 hour ago", Some("$5")),
            ("hour ago", None),
            ("hours ago", None),
        ] {
            assert_eq!(temporal_surfaces(&analyzer, query), Vec::<String>::new(), "{lang} {query}");
            let plan = analyzer.analyze(query).unwrap();
            match price {
                Some(price) => {
                    let [filter] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
                    assert_eq!(filter.surface, price, "{lang} {query}");
                    assert!(
                        matches!(filter.payload, StructuredFilterPayload::Money { amount_f64: 5.0, .. }),
                        "{lang} {query}: {filter:?}"
                    );
                    assert_eq!(plan.free_text, "hour ago", "{lang} {query}");
                }
                None => {
                    assert!(plan.filters.is_empty(), "{lang} {query}: {:?}", plan.filters);
                    assert_eq!(plan.free_text, query, "{lang} {query}");
                }
            }
        }
        assert_eq!(temporal_values(&analyzer, "15 ago"), ["XXXX-08-15"], "{lang}");
        assert_eq!(temporal_values(&analyzer, "ago 2025"), ["2025-08"], "{lang}");
    }
    let es = es_analyzer();
    assert_eq!(temporal_surfaces(&es, "ago"), ["ago"]);
    assert_eq!(temporal_surfaces(&es, "notas de ago"), ["ago"]);
}

/// Abbreviated English units (`wk`, `mo`, `yr` and their plurals) hold
/// the English reading of `ago` as the spelled units do, while sentence
/// punctuation between the unit and `ago` breaks that link and the
/// Spanish month reading stands in the es and nl profiles.
#[test]
fn ago_after_an_abbreviated_unit_or_punctuated_unit() {
    let reference = Date::new(2026, 7, 14).unwrap();
    for lang in ["es", "nl"] {
        let analyzer =
            OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap();
        for query in ["½ $5 wk ago", "½ $5 wks ago", "½ $5 mo ago", "½ $5 mos ago", "½ $5 yr ago", "½ $5 yrs ago"]
        {
            assert_eq!(temporal_surfaces(&analyzer, query), Vec::<String>::new(), "{lang} {query}");
        }
        for query in ["½ $5 hour. ago", "½ $5 hour, ago", "½ $5 hour; ago", "½ $5 hour: ago", "½ $5 hour - ago"] {
            assert_eq!(temporal_values(&analyzer, query), ["XXXX-08"], "{lang} {query}");
        }
        assert_eq!(temporal_values(&analyzer, "15 ago"), ["XXXX-08-15"], "{lang}");
        assert_eq!(temporal_values(&analyzer, "ago 2025"), ["2025-08"], "{lang}");
    }
}
