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
    let mut misses = Vec::new();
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
            ("DOS MIL CIENTO VEINTICINCO", "2125", "ma\u{301}s de N horas despue\u{301}s de hoy"),
        ] {
            let query = phrase.replace('N', words);
            let twin = phrase.replace('N', digits);
            let plan = analyzer.analyze(&query).unwrap();
            let control = analyzer.analyze(&twin).unwrap();
            let [expected] = control.filters.as_slice() else { panic!("{language} {twin}: {:?}", control.filters) };
            assert_eq!(expected.surface, twin);
            let StructuredFilterPayload::Temporal(t) = &expected.payload else { panic!("{twin}: {expected:?}") };
            let value = twin[expected.value_span.range()].replace(digits, words);
            let raw = profile.analyze(&query).unwrap();
            let digit_raw = profile.analyze(&twin).unwrap();
            let [raw_expected] = digit_raw.filters.as_slice() else { panic!("{twin}: {:?}", digit_raw.filters) };
            if !(matches!(plan.filters.as_slice(), [f] if f.surface == query && query[f.span.range()] == query
                && query[f.value_span.range()] == value && f.comparison == expected.comparison
                && f.payload == StructuredFilterPayload::Temporal(t.clone()))
                && plan.free_text.is_empty()
                && plan.residual_terms.is_empty()
                && matches!(raw.filters.as_slice(), [f] if matches!(f.kind, FilterKind::Temporal(_))
                    && f.kind == raw_expected.kind && f.surface == raw_expected.surface.replace(digits, words)
                    && query[f.span.range()] == f.surface)
                && raw.free_text == digit_raw.free_text)
            {
                misses.push(format!("{language} {query:?}: {:?}, free {:?}", plan.filters, plan.free_text));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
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
    for query in ["hace dos mil informes", "a las quince horas", "hace ciento veinte y cinco archivos"] {
        assert!(analyzer.analyze(query).unwrap().filters.is_empty(), "{query}");
        assert!(profile.analyze(query).unwrap().filters.is_empty(), "{query}");
    }
    for query in
        ["hace dos, mil horas", "hace dos\n\nmil horas", "hace dos informes mil horas", "hace dos mil mil horas"]
    {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.iter().all(|f| !f.surface.contains("dos")), "{query}: {:?}", plan.filters);
        assert!(plan.free_text.contains("dos"), "{query}");
    }
}
