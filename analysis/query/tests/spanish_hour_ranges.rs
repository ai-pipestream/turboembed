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
fn each_hour_range_yields_one_half_open_filter() {
    let analyzer = analyzer();
    let tuesday = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    for (phrase, kind, day) in [
        ("de las 9 horas a las 14 horas", TimeKind::TimeRange, 0),
        ("desde las 9 horas hasta las 14 horas", TimeKind::TimeRange, 0),
        ("entre las 9 horas y las 14 horas", TimeKind::TimeRange, 0),
        ("entre las 9 h y las 14 h", TimeKind::TimeRange, 0),
        ("de las 9h a las 14h", TimeKind::TimeRange, 0),
        ("martes de las 9 horas a las 14 horas", TimeKind::DateTimeRange, tuesday),
        ("de las 9 horas a las 14 horas del martes", TimeKind::DateTimeRange, tuesday),
    ] {
        let query = format!("atención {phrase}");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!(&query[f.span.range()], phrase, "{query}");
        assert_eq!(f.surface, phrase, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(
            (t.start_epoch_seconds, t.end_epoch_seconds),
            (Some(day + 9 * 3600), Some(day + 14 * 3600)),
            "{query}"
        );
        assert_eq!(t.duration_ms, Some(18_000_000), "{query}");
        assert!(t.start_inclusive && !t.end_inclusive, "{query}");
        assert_eq!(plan.free_text, "atención", "{query}");
    }
}

#[test]
fn a_change_in_waiting_time_keeps_both_lengths() {
    let analyzer = analyzer();
    for query in ["pasó de las 9 horas a las 14 horas de espera", "pasó de las 9 horas a las 14 horas diarias"] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(plan.filters.len(), 2);
        for (f, hours) in plan.filters.iter().zip([9, 14]) {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
            assert_eq!(f.surface, format!("{hours} horas"));
            assert_eq!((t.kind, t.duration_ms), (TimeKind::Duration, Some(hours * 3_600_000)));
        }
    }
}

#[test]
fn a_range_does_not_bridge_a_line_break_or_a_url() {
    let analyzer = analyzer();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        let text = format!("de las 9 horas{gap}a las 14 horas");
        let plan = analyzer.analyze(&text).unwrap();
        let spans: Vec<_> = plan.filters.iter().map(|f| &text[f.span.range()]).collect();
        assert_eq!(spans, ["9 horas", "14 horas"], "{text:?}");
    }
}

#[test]
fn a_single_hour_bound_keeps_its_clock() {
    let analyzer = analyzer();
    for (query, start, end) in
        [("desde las 9 horas", Some(9 * 3600), None), ("hasta las 14 horas", None, Some(14 * 3600))]
    {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!((t.kind, t.start_epoch_seconds, t.end_epoch_seconds), (TimeKind::TimeRange, start, end), "{query}");
    }
}

#[test]
fn a_bare_end_bound_with_a_unit_keeps_the_range() {
    let analyzer = analyzer();
    for query in ["de 9 a 14 horas", "horario de 9 a 14 horas"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(9 * 3600), Some(14 * 3600)), "{query}");
    }
}

#[test]
fn lone_clock_bounds_with_hour_units_read_as_clocks() {
    let analyzer = analyzer();
    for query in ["vuelos más tarde de las 20 h", "vuelos más tarde de las 20 horas"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Gt, "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::TimeRange, Some(20 * 3600), None),
            "{query}"
        );
    }

    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    for (query, clock_surface) in
        [("llegadas el lunes y las 14 h", "14 h"), ("llegadas el lunes y las 14 horas", "14 horas")]
    {
        let plan = analyzer.analyze(query).unwrap();
        let [day, clock] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(d) = &day.payload else { panic!("{query}: {day:?}") };
        let StructuredFilterPayload::Temporal(c) = &clock.payload else { panic!("{query}: {clock:?}") };
        assert_eq!((d.kind, d.start_epoch_seconds), (TimeKind::Date, Some(monday)), "{query}");
        assert_eq!(clock.surface, clock_surface, "{query}");
        assert_eq!(
            (c.kind, c.start_epoch_seconds, c.end_epoch_seconds),
            (TimeKind::Time, Some(14 * 3600), Some(15 * 3600)),
            "{query}"
        );
    }

    for (query, end) in [("<= las 3 h", 3 * 3600), ("<= las 3 horas", 3 * 3600)] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Lte, "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::TimeRange, None, Some(end)),
            "{query}"
        );
    }
    {
        let plan = analyzer.analyze("> las 14 h").unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Gt);
        assert_eq!((t.kind, t.start_epoch_seconds, t.end_epoch_seconds), (TimeKind::TimeRange, Some(14 * 3600), None));
    }
    for query in ["hasta las 2 h y media", "hasta las 2 horas y media"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Lt, "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::TimeRange, None, Some(2 * 3600 + 30 * 60)),
            "{query}"
        );
    }
}

#[test]
fn hour_unit_durations_stay_durations() {
    let analyzer = analyzer();
    for (query, surface, duration_ms) in [
        ("durante 20 horas", "20 horas", 20 * 3_600_000),
        ("dura 2 h y media", "2 h y media", 9_000_000),
        ("dura 2 horas y media", "2 horas y media", 9_000_000),
        ("durante las 2 h y media", "2 h y media", 9_000_000),
        ("hasta las 2 h y media de espera", "hasta las 2 h y media", 9_000_000),
        ("hasta las 24 h y media", "hasta las 24 h y media", 24 * 3_600_000 + 1_800_000),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(
            (t.kind, t.duration_ms, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::Duration, Some(duration_ms), None, None),
            "{query}"
        );
    }
}
