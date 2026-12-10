use turbo_analysis::OffsetTable;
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
        ("espera de las 2 h y media", "2 h y media", 9_000_000),
        ("tiempo de espera de las 2 horas y media", "2 horas y media", 9_000_000),
        // A spaced `2 h` reads as the joined `2h` already does.
        ("modelo 2 h serie", "2 h", 7_200_000),
        ("modelo 2h serie", "2h", 7_200_000),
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

/// Glued `2h` / `2horas`, a decomposed `media`, and a following date.
/// Hour 24 and a counted tail stay durations. The clock's byte span maps
/// back from UTF-16 and from code points.
#[test]
fn glued_half_past_clocks_and_counted_tails() {
    let analyzer = analyzer();
    let half = 2 * 3600 + 30 * 60;
    for (query, surface, end) in [
        ("hasta las 2h y media", "hasta las 2h y media", half),
        ("hasta las 2horas y media", "hasta las 2horas y media", half),
        ("hasta las 2 h y medi\u{0301}a", "hasta las 2 h y medi\u{0301}a", half),
        ("hasta las 2h y medi\u{0301}a", "hasta las 2h y medi\u{0301}a", half),
        ("hasta las 2 h y media de la tarde", "hasta las 2 h y media de la tarde", 14 * 3600 + 30 * 60),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.comparison, QueryComparisonOp::Lt, "{query}");
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::TimeRange, None, Some(end)),
            "{query}"
        );
    }

    for (query, surface, start) in [
        ("a las 2h y media", "2h y media", half),
        ("a las 2horas y media", "2horas y media", half),
        ("a las 2 h y medi\u{0301}a", "2 h y medi\u{0301}a", half),
        ("a las 14 h", "14 h", 14 * 3600),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!((t.kind, t.start_epoch_seconds), (TimeKind::Time, Some(start)), "{query}");
    }

    let monday = DateTime::parse("2026-07-20T00:00").unwrap().local_seconds();
    for (query, surface, kind) in [
        ("hasta las 2 h y media el lunes", "hasta las 2 h y media el lunes", TimeKind::DateTimeRange),
        ("hasta las 2 h y media del lunes", "hasta las 2 h y media del lunes", TimeKind::DateTimeRange),
        ("hasta las 2h y media del lunes", "hasta las 2h y media del lunes", TimeKind::DateTimeRange),
        ("a las 2 h y media del lunes", "2 h y media del lunes", TimeKind::DateTime),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        let bound = if kind == TimeKind::DateTime { t.start_epoch_seconds } else { t.end_epoch_seconds };
        assert_eq!(bound, Some(monday + half), "{query}");
    }

    for (query, surface, duration_ms) in [
        ("dura 2h y media", "2h y media", 9_000_000),
        ("hasta las 2h y media de viaje", "hasta las 2h y media", 9_000_000),
        ("hasta las 2 h y media de la cirug\u{00ed}a", "hasta las 2 h y media", 9_000_000),
        ("a las 2 h y media de la cirug\u{00ed}a", "2 h y media", 9_000_000),
        ("hasta las 2 h y media diarias", "hasta las 2 h y media", 9_000_000),
        ("a las 2 h diarias", "2 h", 2 * 3_600_000),
        ("a las 2 h de espera", "2 h", 2 * 3_600_000),
        ("y las 24 h", "24 h", 24 * 3_600_000),
        ("a las 24 h y media", "24 h y media", 24 * 3_600_000 + 1_800_000),
        ("hasta las 24 horas y media", "hasta las 24 horas y media", 24 * 3_600_000 + 1_800_000),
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

    for query in
        ["dura 2 h y media el lunes", "durante las 2 h y media el lunes", "hasta las 2 h y media de viaje el lunes"]
    {
        let plan = analyzer.analyze(query).unwrap();
        let [dur, day] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(d) = &dur.payload else { panic!("{query}: {dur:?}") };
        let StructuredFilterPayload::Temporal(date) = &day.payload else { panic!("{query}: {day:?}") };
        assert_eq!((d.kind, d.duration_ms), (TimeKind::Duration, Some(9_000_000)), "{query}");
        assert_eq!((date.kind, date.start_epoch_seconds), (TimeKind::Date, Some(monday)), "{query}");
    }

    let text = "m\u{00e1}s tarde de las 2 h y medi\u{0301}a";
    let plan = analyzer.analyze(text).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let table = OffsetTable::build(text);
    let (start, end) = (f.span.start, f.span.end);
    assert_eq!(&text[f.span.range()], text);
    assert!(text.is_char_boundary(start as usize) && text.is_char_boundary(end as usize));
    let u16s = table.to_utf16(text, start);
    let u16e = table.to_utf16(text, end);
    assert_eq!(table.from_utf16(text, u16s).unwrap(), start);
    assert_eq!(table.from_utf16(text, u16e).unwrap(), end);
    let cps = table.to_code_point(text, start);
    let cpe = table.to_code_point(text, end);
    assert_eq!(table.from_code_point(text, cps).unwrap(), start);
    assert_eq!(table.from_code_point(text, cpe).unwrap(), end);
    assert_ne!(end - start, u16e.0 - u16s.0);
    let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
    assert_eq!(f.comparison, QueryComparisonOp::Gt);
    assert_eq!((t.kind, t.start_epoch_seconds, t.end_epoch_seconds), (TimeKind::TimeRange, Some(half), None));
}

/// One row per branch of the half-past reading that nothing above holds:
/// `desde`, `entre` and `que` as the cue, a joined `9h` opening the
/// window, and a line break before `y media`.
#[test]
fn half_past_cues_joined_ranges_and_line_breaks() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let analyzer = analyzer();
    let (half, nine_thirty, fourteen) = (2 * 3600 + 30 * 60, 9 * 3600 + 30 * 60, 14 * 3600);
    for (query, comparison, start, end) in [
        ("desde las 9 h y media", Gte, Some(nine_thirty), None),
        ("desde las 9 horas y media", Gte, Some(nine_thirty), None),
        ("desde las 9 h y media hasta las 14 h", Range, Some(nine_thirty), Some(fourteen)),
        ("entre las 9 h y media y las 14 h", Range, Some(nine_thirty), Some(fourteen)),
        ("entre las 9 horas y media y las 14 horas", Range, Some(nine_thirty), Some(fourteen)),
        ("de 9h a 14h", Range, Some(9 * 3600), Some(fourteen)),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!((f.surface.as_str(), f.comparison), (query, comparison), "{query}");
        assert_eq!((t.kind, t.start_epoch_seconds, t.end_epoch_seconds), (TimeKind::TimeRange, start, end), "{query}");
    }

    // After `que` the hours are a clock, not a length of two and a half
    // hours. The comparison before `que` is not pinned here.
    for (query, surface) in
        [("m\u{00e1}s tarde que las 2 h y media", "2 h y media"), ("antes que las 2 horas y media", "2 horas y media")]
    {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!((t.kind, t.start_epoch_seconds), (TimeKind::Time, Some(half)), "{query}");
    }

    // A line break ends the clock: `y media` on the next line adds no
    // half hour and the bound stays at two.
    for query in ["hasta las 2h\ny media", "hasta las 2h y\nmedia"] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query:?}: {f:?}") };
        assert_eq!((f.surface.as_str(), f.comparison), ("hasta las 2h", Lt), "{query:?}");
        assert_eq!(
            (t.kind, t.start_epoch_seconds, t.end_epoch_seconds),
            (TimeKind::TimeRange, None, Some(2 * 3600)),
            "{query:?}"
        );
    }
}

/// `media` opens a query window only as the half of an hour unit. After a
/// spelled or bare number it may count something else, so it opens no
/// clock, and a day beside the count stays a whole day.
#[test]
fn a_counted_y_media_opens_no_clock() {
    let analyzer = analyzer();
    for query in [
        "dos y media personas",
        "tres y media kilos",
        "a las dos y media personas",
        "a las 2 y media personas",
        "a las seis y media de una cirug\u{00ed}a",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
    for (query, day) in
        [("hoy a las dos y media personas", "hoy"), ("ma\u{00f1}ana a las tres y media personas", "ma\u{00f1}ana")]
    {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!((f.surface.as_str(), t.kind, t.duration_ms), (day, TimeKind::Date, Some(86_400_000)), "{query}");
    }
    // The unit may be joined to its digits, with any count of digits, and
    // a noun after the joined unit counts hours as it does after a spaced one.
    for (query, surface, duration_ms) in [
        ("hasta las 2horas y media de la cirug\u{00ed}a", "hasta las 2horas y media", 9_000_000),
        ("123h y media", "123h y media", 123 * 3_600_000 + 1_800_000),
        ("a las 123horas y media", "123horas y media", 123 * 3_600_000 + 1_800_000),
        // Every hour abbreviation the Spanish grammar knows keeps its half.
        ("2hr y media", "2hr y media", 9_000_000),
        ("2hrs y media de espera", "2hrs y media", 9_000_000),
        ("2hra y media", "2hra y media", 9_000_000),
        ("2hras y media", "2hras y media", 9_000_000),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(
            (f.surface.as_str(), t.kind, t.duration_ms),
            (surface, TimeKind::Duration, Some(duration_ms)),
            "{query}"
        );
    }
}
