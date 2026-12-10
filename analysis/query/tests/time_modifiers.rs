//! Time phrase cache shortcut (#1051): relational and boundary
//! modifiers around a cached trigger phrase must reach the
//! full time finder, not be stripped for a bare-phrase hit.

use turbo_analysis_layers::Date;
use turbo_query::QueryAnalysisProfile;

fn temporal(q: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let a = profile.analyze(q).unwrap();
    a.temporal_filters().map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds)).collect()
}

#[test]
fn relational_modifiers_survive_the_phrase_cache() {
    let bare = temporal("flights tomorrow");
    let before = temporal("flights before tomorrow");
    assert_eq!(before.len(), 1, "{before:?}");
    assert_eq!(before[0].0, "before tomorrow");
    assert_ne!((before[0].1, before[0].2), (bare[0].1, bare[0].2), "before must change the range");
    assert_eq!(before[0].1, None, "before is open at the start: {before:?}");
    assert_eq!(before[0].2, bare[0].1, "before ends where tomorrow starts");

    let since = temporal("logs since last week");
    assert_eq!(since.len(), 1, "{since:?}");
    assert_eq!(since[0].0, "since last week");
    assert_eq!(since[0].2, None, "since is open at the end: {since:?}");

    let after = temporal("news after yesterday");
    assert_eq!(after.len(), 1, "{after:?}");
    assert_eq!(after[0].0, "after yesterday");
    assert_eq!(after[0].2, None, "after is open at the end: {after:?}");
}

#[test]
fn boundary_modifiers_survive_the_phrase_cache() {
    let bare = temporal("reports next month");
    let early = temporal("reports early next month");
    assert_eq!(early.len(), 1, "{early:?}");
    assert_eq!(early[0].0, "early next month");
    let (bs, be) = (bare[0].1.unwrap(), bare[0].2.unwrap());
    let (es, ee) = (early[0].1.unwrap(), early[0].2.unwrap());
    assert_eq!(es, bs);
    assert!(ee < be, "early narrows the month: {early:?} vs {bare:?}");

    let end = temporal("reports end of this month");
    assert_eq!(end.len(), 1, "{end:?}");
    assert_eq!(end[0].0, "end of this month");
}

#[test]
fn unmodified_phrases_still_hit() {
    for q in ["flights tomorrow", "news yesterday", "reports last week", "trips next month"] {
        let t = temporal(q);
        assert_eq!(t.len(), 1, "{q}: {t:?}");
        assert!(t[0].1.is_some() && t[0].2.is_some(), "{q}: {t:?}");
    }
}

fn spanish(q: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let analyzer = turbo_query::OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(q).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            turbo_query::StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

/// `mañana` alone is tomorrow, but after an article or a demonstrative it
/// is the morning (#3534). The cached `mañana` must not answer for `la
/// mañana`: the grammar reads the article.
#[test]
fn an_article_keeps_spanish_morning_out_of_the_phrase_cache() {
    let tomorrow = spanish("vuelos mañana");
    let all_of_tomorrow = (Some(1_784_073_600), Some(1_784_160_000));
    assert_eq!(tomorrow, vec![("mañana".into(), all_of_tomorrow.0, all_of_tomorrow.1)]);
    assert_eq!(
        spanish("mañana por la mañana"),
        vec![("mañana por la mañana".into(), Some(1_784_102_400), Some(1_784_116_800))]
    );
    // The date-free morning, counted from midnight, as `in the morning`.
    let morning = (Some(8 * 3_600), Some(12 * 3_600));
    for q in ["vuelos por la mañana", "por la mañana", "en la mañana"] {
        let rows = spanish(q);
        assert_eq!(rows.len(), 1, "{q}: {rows:?}");
        assert_eq!((rows[0].1, rows[0].2), morning, "{q}: {rows:?}");
    }
    for q in ["vuelos de una mañana", "la mañana", "de la mañana", "toda la mañana", "cada mañana"] {
        for row in spanish(q) {
            assert_ne!((row.1, row.2), all_of_tomorrow, "{q}: {row:?}");
        }
    }
    // Without an article the cached `mañana` still answers.
    for q in ["vuelos para mañana", "vuelos de mañana"] {
        let rows = spanish(q);
        assert_eq!(rows.len(), 1, "{q}: {rows:?}");
        assert_eq!((rows[0].1, rows[0].2), all_of_tomorrow, "{q}: {rows:?}");
    }
}

#[test]
fn spanish_demonstrative_preserves_morning_context() {
    for query in ["esa mañana", "ESA MAÑANA", "vuelos esa mañana", "esa misma mañana"] {
        let rows = spanish(query);
        assert!(rows.is_empty(), "{query}: {rows:?}");
    }
    // `esta mañana` is a cached phrase of its own: this morning.
    assert_eq!(spanish("esta mañana"), vec![("esta mañana".into(), Some(1_784_016_000), Some(1_784_030_400))]);
}

#[test]
fn spanish_adjectives_preserve_morning_context() {
    for query in ["buena mañana", "misma mañana"] {
        let rows = spanish(query);
        assert!(rows.is_empty(), "{query}: {rows:?}");
    }
    assert_eq!(spanish("mañana"), vec![("mañana".into(), Some(1_784_073_600), Some(1_784_160_000))]);
}

#[test]
fn spanish_medianoche_madrugada_and_ahora_trigger_the_grammar() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let reference = turbo_analysis_layers::DateTime::midnight(ref_date);
    let grammar = turbo_grammar::TimeAnnotator::spanish().with_inclusive_end_day().with_reference(reference);
    let analyzer = turbo_query::OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(ref_date)
        .build()
        .unwrap();

    for query in [
        "medianoche",
        "medianoche del martes",
        "hasta medianoche",
        "la madrugada del martes",
        "madrugada",
        "ahora",
        "ahora mismo",
        "2 horas a partir de ahora",
        "mediodía",
        "vuelos medianoche del martes",
        "reuniones la madrugada del martes",
        "noticias ahora mismo",
        "MEDIANOCHE DEL MARTES",
    ] {
        let found = grammar.find(query, turbo_analysis::ViewId::SOURCE, Some(reference));
        let expected_surfaces: Vec<&str> = found.spans.iter().map(|(_, s)| &query[s.range()]).collect();
        assert!(!expected_surfaces.is_empty(), "grammar should match {query}");
        let plan = analyzer.analyze(query).unwrap();
        let actual_surfaces: Vec<&str> = plan
            .filters
            .iter()
            .filter_map(|f| {
                matches!(&f.payload, turbo_query::StructuredFilterPayload::Temporal(_)).then_some(f.surface.as_str())
            })
            .collect();
        assert_eq!(actual_surfaces, expected_surfaces, "{query}: plan filters = {:?}", plan.filters);
    }

    // Specific bounds checks: medianoche del martes and la madrugada del martes must not expand to whole Tuesday.
    let all_tuesday = (Some(1_783_987_200), Some(1_784_073_600));
    let midnight_tue = spanish("medianoche del martes");
    assert_eq!(midnight_tue.len(), 1, "{midnight_tue:?}");
    assert_ne!((midnight_tue[0].1, midnight_tue[0].2), all_tuesday, "{midnight_tue:?}");
    assert_eq!(midnight_tue[0].1, Some(1_783_987_200), "{midnight_tue:?}");

    let dawn_tue = spanish("la madrugada del martes");
    assert_eq!(dawn_tue.len(), 1, "{dawn_tue:?}");
    assert_eq!(dawn_tue[0].1, Some(1_783_987_200 + 4 * 3_600), "{dawn_tue:?}");
    assert_eq!(dawn_tue[0].2, Some(1_783_987_200 + 8 * 3_600), "{dawn_tue:?}");

    // `hasta medianoche` produces a bound comparison, not a missing filter.
    let until_midnight = analyzer.analyze("hasta medianoche").unwrap();
    assert_eq!(until_midnight.filters.len(), 1, "{:?}", until_midnight.filters);
    assert_eq!(until_midnight.filters[0].comparison, turbo_query::QueryComparisonOp::Lt);
}

#[test]
fn clocked_schedules_keep_each_weekdays_own_time() {
    use turbo_analysis::ViewId;
    use turbo_analysis_layers::{DateTime, TimeKind};
    use turbo_grammar::TimeAnnotator;
    use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};
    let en = TimeAnnotator::english();
    let reference = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(reference).build().unwrap();
    let check = |query: &str, expected: &[(&str, &str)]| {
        let text = format!("📅 révision {query}");
        let times = en.find(&text, ViewId::SOURCE, Some(DateTime::midnight(reference)));
        let mentions: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = times.get(ix);
                assert_eq!((m.kind, m.start, m.end), (TimeKind::Set, None, None), "{text}");
                (&text[span.range()], m.timex)
            })
            .collect();
        assert_eq!(mentions, expected, "{text}");
        let plan = analyzer.analyze(&text).unwrap();
        let filters: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
                assert_eq!(&text[f.span.range()], f.surface);
                assert_eq!((f.comparison, t.kind), (QueryComparisonOp::Eq, TimeKind::Set));
                assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms), (None, None, None));
                (f.surface.as_str(), t.value_text.as_str())
            })
            .collect();
        assert_eq!(filters, expected, "{text}");
    };
    check(
        "weekly on Monday 3pm and Thursday",
        &[("weekly on Monday 3pm", "XXXX-WXX-1T15"), ("Thursday", "XXXX-WXX-4")],
    );
    check(
        "every Monday at 3pm and Friday at noon",
        &[("every Monday at 3pm", "XXXX-WXX-1T15"), ("Friday at noon", "XXXX-WXX-5T12")],
    );
    check(
        "weekly on Tuesday at 5am\u{a0}AND\tThursday morning",
        &[("weekly on Tuesday at 5am", "XXXX-WXX-2T05"), ("Thursday morning", "XXXX-WXX-4TMO")],
    );
    check(
        "every Monday at 3pm and Friday and Saturday at 2pm",
        &[("every Monday at 3pm", "XXXX-WXX-1T15"), ("Friday", "XXXX-WXX-5"), ("Saturday at 2pm", "XXXX-WXX-6T14")],
    );
}

#[test]
fn clocked_schedules_do_not_capture_other_dates() {
    use turbo_analysis_layers::TimeKind;
    use turbo_query::{OnePassQueryAnalyzer, StructuredFilterPayload};
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let date = |text: &str, surface: &str, timex: &str| {
        let plan = analyzer.analyze(text).unwrap();
        let [_, f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
        assert_eq!((&text[f.span.range()], t.kind, t.value_text.as_str()), (surface, TimeKind::Date, timex), "{text}");
        assert!(t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some(), "{text}");
    };
    for start in ["Monday at 3pm", "daily at 3pm", "every day at 3pm"] {
        date(&format!("{start} and Thursday"), "Thursday", "XXXX-WXX-4");
    }
    for join in ["\nand ", " and\r\n", " and\u{2028}", " https://example.org/ and ", " and then ", ", ", " or "] {
        date(&format!("weekly on Monday at 3pm{join}Thursday"), "Thursday", "XXXX-WXX-4");
    }
    for (tail, timex) in
        [("next Thursday", "2026-07-23"), ("Thursday, March 5", "XXXX-03-05"), ("Christmas", "XXXX-12-25")]
    {
        date(&format!("weekly on Monday at 3pm and {tail}"), tail, timex);
    }
}
