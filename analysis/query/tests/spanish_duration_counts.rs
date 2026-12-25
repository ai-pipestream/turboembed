//! Spelled Spanish durations must reach the time grammar with their
//! comparison or move intact, even past the four-token window (#4309).

use turbo_query::{
    Date, DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn analyzers(language: &str) -> (OnePassQueryAnalyzer, QueryAnalysisProfile) {
    let day = Date::new(2026, 7, 14).unwrap();
    (
        OnePassQueryAnalyzer::builder().with_default_language(language).with_reference_date(day).build().unwrap(),
        QueryAnalysisProfile::builder().with_default_language(language).with_reference_date(day).build().unwrap(),
    )
}

#[test]
fn spelled_counts_match_digit_moves_in_both_query_apis() {
    for language in ["es", "en"] {
        let (analyzer, profile) = analyzers(language);
        for (words, digits, phrase) in [
            ("dos mil", "2000", "más de N horas después de hoy"),
            ("dos mil", "2000", "menos de N horas después de hoy"),
            ("ciento veinte y cinco", "125", "más de N horas después de hoy"),
            ("dos mil", "2000", "hace N horas"),
            ("ciento veinte", "120", "hace N horas"),
            ("treinta y cinco", "35", "hace N minutos"),
            ("doscientas treinta y dos", "232", "no menos de N horas después de hoy"),
            ("dos mil trescientos cuarenta y siete", "2347", "hace N minutos"),
            ("dos mil ciento veintido\u{301}s", "2122", "hace N segundos"),
            ("dos mil y cinco", "2005", "hace N días"),
            ("veinte y cinco mil", "25000", "hace N minutos"),
            ("dos mil", "2000", "N horas"),
            ("dos mil", "2000", "hace N horas y treinta minutos"),
            ("DOS MIL CIENTO VEINTICINCO", "2125", "ma\u{301}s de N horas despue\u{301}s de hoy"),
            // Whole-day units take the counts the clock units do.
            ("dos", "2", "hace N semanas"),
            ("dos mil", "2000", "hace N semanas"),
            ("ciento veinte y cinco", "125", "hace N meses"),
            ("tres", "3", "hace N días hábiles"),
            ("dos mil", "2000", "hace N días hábiles"),
            ("tres mil", "3000", "hace N días laborables"),
            // Singular units and singular counts agree with their digits.
            ("un", "1", "hace N día hábil"),
            ("un", "1", "hace N día laborable"),
            ("una", "1", "hace N semana"),
            ("un", "1", "hace N mes"),
        ] {
            let query = phrase.replace('N', words);
            let twin = phrase.replace('N', digits);
            let plan = analyzer.analyze(&query).unwrap();
            let control = analyzer.analyze(&twin).unwrap();
            let [expected] = control.filters.as_slice() else { panic!("{language} {twin}: {:?}", control.filters) };
            assert_eq!(expected.surface, twin);
            assert!(matches!(expected.payload, StructuredFilterPayload::Temporal(_)), "{twin}");
            let value = twin[expected.value_span.range()].replace(digits, words);
            let [f] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
            assert_eq!(f.surface, query);
            assert_eq!(query[f.span.range()], query, "{language} {query}");
            assert_eq!(query[f.value_span.range()], value, "{language} {query}");
            assert_eq!(f.comparison, expected.comparison, "{language} {query}");
            assert_eq!(f.payload, expected.payload, "{language} {query}");
            assert!(plan.free_text.is_empty() && plan.residual_terms.is_empty(), "{language} {query}");

            let raw = profile.analyze(&query).unwrap();
            let digit_raw = profile.analyze(&twin).unwrap();
            let [raw_expected] = digit_raw.filters.as_slice() else { panic!("{twin}: {:?}", digit_raw.filters) };
            let [f] = raw.filters.as_slice() else { panic!("{language} {query}: {:?}", raw.filters) };
            assert!(matches!(f.kind, FilterKind::Temporal(_)), "{language} {query}");
            assert_eq!(f.kind, raw_expected.kind, "{language} {query}");
            assert_eq!(f.surface, raw_expected.surface.replace(digits, words), "{language} {query}");
            assert_eq!(query[f.span.range()], f.surface, "{language} {query}");
            assert_eq!(raw.free_text, digit_raw.free_text, "{language} {query}");
        }
    }
}

#[test]
fn a_spelled_move_keeps_its_original_source_span_and_strict_bound() {
    let (analyzer, _) = analyzers("es");
    let phrase = "más de dos mil horas después de hoy";
    let query = format!("café {phrase} informes");
    let plan = analyzer.analyze(&query).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(&query[f.span.range()], phrase);
    assert_eq!(f.comparison, QueryComparisonOp::Gt);
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    let midnight = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    assert_eq!(t.start_epoch_seconds, Some(midnight + 2000 * 3600));
    assert!(!t.start_inclusive);
    assert_eq!(t.end_epoch_seconds, None);
    assert_eq!(plan.free_text, "café informes");
}

#[test]
fn counts_do_not_cross_boundaries_or_turn_other_nouns_into_lengths() {
    let (analyzer, profile) = analyzers("es");
    for query in [
        "hace dos mil informes",
        "a las quince horas",
        "hace ciento veinte y cinco archivos",
        "hace dos, mil horas",
        "hace dos\n\nmil horas",
        "hace dos informes mil horas",
    ] {
        assert!(analyzer.analyze(query).unwrap().filters.is_empty(), "{query}");
        assert!(profile.analyze(query).unwrap().filters.is_empty(), "{query}");
    }
    let money = analyzer.analyze("hace dos mil dólares").unwrap();
    assert!(matches!(money.filters.as_slice(), [f] if f.surface == "dos mil dólares"
        && matches!(f.payload, StructuredFilterPayload::Money { .. })));
    let plan = analyzer.analyze("hace dos mil mil horas").unwrap();
    assert!(plan.filters.iter().all(|f| !f.surface.contains("dos")), "{:?}", plan.filters);
    assert!(plan.free_text.contains("dos"));
}

/// Each temporal filter as (surface, comparison, start, end).
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    assert!(plan.free_text.is_empty(), "{query}: free {:?}", plan.free_text);
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

/// A multiword count before a whole-day unit binds its day range and cue
/// into one filter, the way a one-word count and the digits do: the
/// `dos dias` twin is one range, and `mil` must not lose the window.
#[test]
fn a_multiword_count_binds_its_day_range_and_cue_like_digits() {
    let (analyzer, profile) = analyzers("es");
    for (words, digits, phrase) in [
        ("dos", "2", "de hoy a N días a partir de hoy"),
        ("dos mil", "2000", "de hoy a N días a partir de hoy"),
        ("ciento veinte y cinco", "125", "de hoy a N días después de hoy"),
        ("tres", "3", "de hoy a N días hábiles a partir de hoy"),
        ("dos mil", "2000", "de hoy a N días hábiles a partir de hoy"),
        ("tres mil", "3000", "de hoy a N días laborables a partir de hoy"),
        ("doscientas treinta y dos", "232", "de hoy a N semanas a partir de hoy"),
        ("dos mil", "2000", "de hoy a N meses a partir de hoy"),
        ("un", "1", "de hoy a N día hábil a partir de hoy"),
        // Clock units keep their own reading, as the digit twins do.
        ("dos", "2", "de hoy a N horas a partir de hoy"),
        ("dos mil", "2000", "de hoy a N horas a partir de hoy"),
        ("dos mil", "2000", "de hoy a N horas después de hoy"),
    ] {
        let (query, twin) = (phrase.replace('N', words), phrase.replace('N', digits));
        let got = rows(&analyzer, &query);
        let want = rows(&analyzer, &twin)
            .into_iter()
            .map(|(surface, op, start, end)| (surface.replace(digits, words), op, start, end))
            .collect::<Vec<_>>();
        assert_eq!(got, want, "{query}");

        let raw = profile.analyze(&query).unwrap();
        let digit_raw = profile.analyze(&twin).unwrap();
        assert!(raw.free_text.is_empty() && digit_raw.free_text.is_empty(), "{query}");
        let same = raw.filters.len() == digit_raw.filters.len()
            && raw
                .filters
                .iter()
                .zip(&digit_raw.filters)
                .all(|(f, d)| f.kind == d.kind && f.surface == d.surface.replace(digits, words));
        assert!(same, "{query}: {:?} vs {:?}", raw.filters, digit_raw.filters);
    }
}

/// The head before a count runs to three tokens at most (`no menos de`),
/// and the margin is exactly zero: a multiword count must still reach its
/// unit and cue behind the widest head, in both query APIs.
#[test]
fn three_token_heads_hold_a_multiword_count_with_no_margin() {
    for (words, digits, phrase) in [
        ("dos mil", "2000", "no menos de N días a partir de hoy"),
        ("dos mil", "2000", "no más de N días a partir de hoy"),
        ("ciento veinte y cinco", "125", "no menos de N semanas después de hoy"),
        ("dos mil", "2000", "por lo menos N días a partir de hoy"),
        ("dos mil", "2000", "hace N días"),
    ] {
        let (analyzer, profile) = analyzers("es");
        let (query, twin) = (phrase.replace('N', words), phrase.replace('N', digits));
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(f.surface, query);
        let twin_plan = analyzer.analyze(&twin).unwrap();
        assert_eq!(f.comparison, twin_plan.filters[0].comparison);
        let raw_plan = profile.analyze(&query).unwrap();
        let [raw] = raw_plan.filters.as_slice() else { panic!("{query}") };
        assert_eq!(raw.surface, query);
        assert!(matches!(raw.kind, FilterKind::Temporal(_)), "{query}");
    }
}
