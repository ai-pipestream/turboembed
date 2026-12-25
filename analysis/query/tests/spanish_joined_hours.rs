use turbo_analysis_layers::TimeKind;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn a_joined_hour_in_clock_position_beats_an_equal_span_duration() {
    let analyzer = analyzer();
    let tuesday = DateTime::parse("2026-07-14T14:00").unwrap().local_seconds();
    for (query, surface, kind, start, free) in [
        ("a las 14h", "14h", TimeKind::Time, 14 * 3600, ""),
        ("a las 00h", "00h", TimeKind::Time, 0, ""),
        ("a la 1h", "1h", TimeKind::Time, 3600, ""),
        ("reunión A LAS\u{a0}23H", "23H", TimeKind::Time, 23 * 3600, "reunión"),
        ("a las 8h de la noche", "8h de la noche", TimeKind::Time, 20 * 3600, ""),
        ("el martes a las 14h", "martes a las 14h", TimeKind::DateTime, tuesday, ""),
        ("a las 14h del martes", "14h del martes", TimeKind::DateTime, tuesday, ""),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.start_epoch_seconds, Some(start), "{query}");
        assert_eq!(t.end_epoch_seconds, Some(start + 3600), "{query}");
        assert_eq!(t.duration_ms, Some(3_600_000), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn event_counts_and_unqualified_hours_remain_durations() {
    let analyzer = analyzer();
    for (query, hours) in [
        ("a las 2h de la cirugía", 2),
        ("a las 6h tras la dosis", 6),
        ("a las 14h diarias", 14),
        ("a las 14h luego de la cirugía", 14),
        ("a las 24h", 24),
        ("14h", 14),
        ("dura 14h", 14),
        ("a las, 14h", 14),
        ("a las\n14h", 14),
        ("a las\u{2028}14h", 14),
        ("a las https://x.example 14h", 14),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(t.kind, TimeKind::Duration, "{query:?}");
        assert_eq!(f.surface, format!("{hours}h"), "{query:?}");
        assert_eq!(t.duration_ms, Some(hours * 3_600_000), "{query:?}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, None), "{query:?}");
    }
}

/// The value of each filter, without its span.
fn values(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(TimeKind, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

#[test]
fn a_joined_clock_reads_as_its_spaced_twin_across_a_line_break() {
    let analyzer = analyzer();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        let joined = format!("a las 14h{gap}del martes");
        let spaced = format!("a las 14 h{gap}del martes");
        assert_eq!(values(&analyzer, &joined), values(&analyzer, &spaced), "{joined:?}");
    }
    // A clock and a date on the next line still make one date and time.
    let may_5 = |h: i64, m: i64| DateTime::parse("2027-05-05T00:00").unwrap().local_seconds() + h * 3600 + m * 60;
    for (query, start, end) in [
        ("a las 14 horas\ndel 5 de mayo", may_5(14, 0), may_5(15, 0)),
        ("a las 23 horas\ndel 5 de mayo", may_5(23, 0), may_5(24, 0)),
        ("a las 9h de\n5 de mayo de 2026", may_5(9, 0) - 365 * 86400, may_5(10, 0) - 365 * 86400),
        ("a las 20 h de la noche de\n05/05/2026", may_5(20, 0) - 365 * 86400, may_5(21, 0) - 365 * 86400),
    ] {
        assert_eq!(values(&analyzer, query), [(TimeKind::DateTime, Some(start), Some(end))], "{query:?}");
    }
    let monday = DateTime::parse("2026-07-20T14:00").unwrap().local_seconds();
    let query = "a las 14 horas\npróximo lunes";
    assert_eq!(values(&analyzer, query), [(TimeKind::DateTime, Some(monday), Some(monday + 3600))], "{query:?}");
}

#[test]
fn a_joined_clock_does_not_take_an_unrelated_phrase_on_another_line() {
    let analyzer = analyzer();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        let query = format!("a las 14h{gap}tras la dosis");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(t.kind, TimeKind::Time, "{query:?}");
    }
    // #4231: the glued clock `14h30` reads as a clock; a minute unit and
    // a word glued to the hour still read as nothing.
    for query in ["a las 2h30m", "a las 14hotel"] {
        assert!(analyzer.analyze(query).unwrap().filters.is_empty(), "{query}");
    }
    let plan = analyzer.analyze("a las 14h30").unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    assert_eq!(f.surface, "14h30");
    assert_eq!(
        (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
        (TimeKind::Time, Some(14 * 3600 + 30 * 60), Some(14 * 3600 + 31 * 60))
    );
}
