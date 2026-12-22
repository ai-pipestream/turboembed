//! A spoken clock after a counted day range owns its comparison (#4219).

use turbo_analysis::Span;
use turbo_analysis_layers::{DateTime, Relation, TimeKind};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload};

fn check_spans<'a>(query: &str, filters: impl Iterator<Item = (Span, &'a str)>, want: &[&str]) {
    let mut end = 0;
    let mut surfaces = Vec::new();
    for (span, surface) in filters {
        assert!(end <= span.start, "overlap at {surface:?} in {query:?}");
        assert_eq!(&query[span.range()], surface, "{query:?}");
        surfaces.push(surface);
        end = span.end;
    }
    assert_eq!(surfaces, want, "{query:?}");
}

#[test]
fn spoken_clock_keeps_its_lower_bound() {
    let date = Date::new(2026, 7, 14).unwrap();
    let profile = QueryAnalysisProfile::with_reference_date(date);
    let analyzers =
        [("es", "café notas"), ("en", "café de notas"), ("nl", "café a notas")].map(|(language, residual)| {
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(language)
                .with_reference_date(date)
                .build()
                .unwrap();
            (analyzer, residual)
        });
    for (duration, cue, clock, seconds) in [
        ("9 días", "después de", "3 en punto", 10_800),
        ("9 dias", "despues de", "3 y media", 12_600),
        ("9 días", "después de", "3\ty cuarto", 11_700),
        ("9 di\u{301}as", "despue\u{301}s de", "tres menos diez", 10_200),
        ("9 días", "después de", "treS en punto", 10_800),
        ("9 días", "después de", "15:30", 55_800),
        ("9 días", "después de", "3 pm", 54_000),
    ] {
        let bound = format!("{cue} {clock}");
        let query = format!("café de hoy a {duration} {bound}; notas");
        let want = ["hoy", duration, &bound];
        for (analyzer, residual) in &analyzers {
            let plan = analyzer.analyze(&query).unwrap();
            check_spans(&query, plan.filters.iter().map(|f| (f.span, f.surface.as_str())), &want);
            assert_eq!(plan.free_text, *residual, "{query}");
            assert_eq!(plan.filters[2].comparison, QueryComparisonOp::Gt, "{query}");
            let StructuredFilterPayload::Temporal(t) = &plan.filters[2].payload else { panic!("{query}") };
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(seconds), None), "{query}");
        }
        let analysis = profile.analyze(&query).unwrap();
        check_spans(&query, analysis.filters.iter().map(|f| (f.span, f.surface.as_str())), &want);
        assert_eq!(analysis.free_text, "café de notas", "{query}");
        let (_, t) = analysis.temporal_filters().nth(2).unwrap();
        assert_eq!(
            (t.kind, t.modifier.relation, t.start_inclusive),
            (TimeKind::TimeRange, Relation::After, false),
            "{query}"
        );
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(seconds), None), "{query}");
    }
}

/// A later clock in the same passage does not turn a calendar anchor into a clock.
#[test]
fn calendar_anchor_before_a_separate_clock_still_moves_the_range() {
    let date = Date::new(2026, 7, 14).unwrap();
    let range = "de hoy a 9 días después del 10 de julio";
    let clock = "después de 3 y media";
    let query = format!("{range}; {clock}");
    let profile = QueryAnalysisProfile::with_reference_date(date).analyze(&query).unwrap();
    let plan = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap().analyze(&query).unwrap();
    check_spans(&query, plan.filters.iter().map(|f| (f.span, f.surface.as_str())), &[range, clock]);
    check_spans(&query, profile.filters.iter().map(|f| (f.span, f.surface.as_str())), &[range, clock]);
    assert!(plan.free_text.is_empty() && profile.free_text.is_empty());
    assert_eq!(
        (plan.filters[0].comparison, plan.filters[1].comparison),
        (QueryComparisonOp::Range, QueryComparisonOp::Gt)
    );
    let mut times = profile.temporal_filters();
    let (_, days) = times.next().unwrap();
    let (_, time) = times.next().unwrap();
    let midnight = |s| DateTime::parse(s).map(|dt| dt.local_seconds());
    assert_eq!(
        (days.start_epoch_seconds, days.end_epoch_seconds),
        (midnight("2026-07-14T00:00"), midnight("2027-07-20T00:00"))
    );
    assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds, time.start_inclusive), (Some(12_600), None, false));
}

#[test]
fn complete_clock_ranges_do_not_compete_with_after() {
    let date = Date::new(2026, 7, 14).unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let days = "de hoy a 9 días después";
    for (clock, start, end) in [("de 3 y media a 5 y media", 12600, 19800), ("de 9 y media a 14", 34200, 50400)] {
        let query = format!("{days} {clock}");
        let plan = analyzer.analyze(&query).unwrap();
        let analysis = profile.analyze(&query).unwrap();
        check_spans(&query, plan.filters.iter().map(|f| (f.span, f.surface.as_str())), &[days, clock]);
        check_spans(&query, analysis.filters.iter().map(|f| (f.span, f.surface.as_str())), &[days, clock]);
        assert!(plan.free_text.is_empty() && analysis.free_text.is_empty());
        for (i, (lo, hi)) in [(1783987200, 1784851200), (start, end)].into_iter().enumerate() {
            assert_eq!(plan.filters[i].comparison, QueryComparisonOp::Range);
            let StructuredFilterPayload::Temporal(t) = &plan.filters[i].payload else { panic!("{query}") };
            let (_, pt) = analysis.temporal_filters().nth(i).unwrap();
            for time in [t, pt] {
                assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (Some(lo), Some(hi)), "{query}");
            }
        }
    }
}

#[test]
fn starting_from_preserves_the_strict_clock_bound() {
    let date = Date::new(2026, 7, 14).unwrap();
    let text = "a partir de hoy hasta 9 días después de 3 en punto";
    let one = OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let other = QueryAnalysisProfile::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let plan = one.analyze(text).unwrap();
    let analysis = other.analyze(text).unwrap();
    let bound = "después de 3 en punto";
    check_spans(
        text,
        plan.filters.iter().map(|f| (f.span, f.surface.as_str())),
        &["a partir de hoy", "hasta 9 días", bound],
    );
    check_spans(
        text,
        analysis.filters.iter().map(|f| (f.span, f.surface.as_str())),
        &["a partir de hoy", "9 días", bound],
    );
    assert_eq!(plan.filters[2].comparison, QueryComparisonOp::Gt);
    let StructuredFilterPayload::Temporal(t) = &plan.filters[2].payload else { panic!("{text}") };
    for time in [t, analysis.temporal_filters().nth(2).unwrap().1] {
        assert!(!time.start_inclusive);
        assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (Some(10800), None));
    }
}
