use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn hour_units_belong_to_both_bounds_of_a_clock_range() {
    let annotator = TimeAnnotator::spanish();
    for (phrase, timex) in [
        ("de las 9 horas a las 14 horas", "(T09,T14,PT5H)"),
        ("desde las 9 horas hasta las 14 horas", "(T09,T14,PT5H)"),
        ("entre las 9 horas y las 14 horas", "(T09,T14,PT5H)"),
        ("de las 09 horas a las 11 horas", "(T09,T11,PT2H)"),
        ("de la 1 hora a las 14 horas", "(T01,T14,PT13H)"),
        ("desde las 00 horas hasta las 5 horas", "(T00,T05,PT5H)"),
        ("de las 22 horas a las 2 horas", "(T22,T02,PT4H)"),
        ("entre las 9\u{a0}h y las 14 h", "(T09,T14,PT5H)"),
    ] {
        let text = format!("Atención: {phrase}.");
        let times = annotator.find(&text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(phrase, TimeKind::TimeRange, timex)], "{text}");
    }
}

#[test]
fn a_weekday_dates_the_full_range_in_either_order() {
    let annotator = TimeAnnotator::spanish();
    for text in ["martes de las 9 horas a las 14 horas", "de las 9 horas a las 14 horas del martes"] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(text, TimeKind::DateTimeRange, "(XXXX-WXX-2T09,XXXX-WXX-2T14,PT5H)")], "{text}");
    }
}

#[test]
fn travel_and_waiting_times_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        ("después de las 9 horas de viaje", vec!["9 horas"]),
        ("durante las 9 horas", vec!["9 horas"]),
        ("pasó de las 9 horas a las 14 horas de espera", vec!["9 horas", "14 horas"]),
        ("entre las 9 horas y las 14 horas de espera", vec!["9 horas", "14 horas"]),
        ("desde las 9 horas hasta las 14 horas de espera", vec!["9 horas", "14 horas"]),
        ("de las 9 horas a las 24 horas", vec!["9 horas", "24 horas"]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let spans: Vec<_> = times.spans.iter().map(|(_, s)| &text[s.range()]).collect();
        assert_eq!(spans, expected, "{text}");
        assert!(times.kind.iter().all(|&k| k == TimeKind::Duration), "{text}: {:?}", times.kind);
    }
}

#[test]
fn a_range_needs_both_bounds_on_the_same_line() {
    let annotator = TimeAnnotator::spanish();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        let text = format!("de las 9 horas{gap}a las 14 horas");
        let times = annotator.find(&text, ViewId::SOURCE, None);
        let spans: Vec<_> = times.spans.iter().map(|(_, s)| &text[s.range()]).collect();
        assert_eq!(spans, ["9 horas", "14 horas"], "{text:?}");
    }
}

/// One bound after `desde` or `hasta` keeps its clock, as on its own.
#[test]
fn a_single_hour_bound_keeps_its_clock() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, timex) in
        [("desde las 9 horas", "desde las 9", "T09"), ("hasta las 14 horas", "hasta las 14", "T14")]
    {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, TimeKind::TimeRange, timex)], "{text}");
    }
}

/// Ranges main already reads stay as they are: a bare end bound with a
/// unit, a line break after a start with no unit, an end hour after a
/// morning start, a joined `1h`, and a part of the day after the end.
#[test]
fn ranges_without_an_hour_bound_read_as_before() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, timex) in [
        ("de 9 a 14 h", "de 9 a 14", "(T09,T14,PT5H)"),
        ("entre 9 y 14 horas", "entre 9 y 14", "(T09,T14,PT5H)"),
        ("de 9:00\na 17:00", "de 9:00\na 17:00", "(T09:00,T17:00,PT8H)"),
        ("entre las 9 y\nlas 14", "entre las 9 y\nlas 14", "(T09,T14,PT5H)"),
        ("desde las 9\nhasta las 14", "desde las 9\nhasta las 14", "(T09,T14,PT5H)"),
        ("desde las 9 de la mañana hasta las 2 horas", "desde las 9 de la mañana hasta las 2 horas", "(T09,T14,PT5H)"),
        ("desde las 9:30 hasta las 2 h de la tarde", "desde las 9:30 hasta las 2", "(T09:30,T14,PT4H30M)"),
        ("desde 9h a las 14h de la tarde", "desde 9h a las 14h de la tarde", "(T09,T14,PT5H)"),
        ("de la 1h a 14h", "de la 1h a 14h", "(T13,T14,PT1H)"),
        ("de las 2h a las 17:00", "de las 2h a las 17:00", "(T14,T17:00,PT3H)"),
        ("de 9:00\na las 14 horas", "de 9:00\na las 14 horas", "(T09:00,T14,PT5H)"),
        ("desde 9h\nhasta las 17 horas", "desde 9h\nhasta las 17 horas", "(T09,T17,PT8H)"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, TimeKind::TimeRange, timex)], "{text:?}");
    }
}

/// A lone bound keeps its clock after a count of hours, after a joined
/// start, and across a line break.
#[test]
fn lone_bounds_keep_their_clock() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        (
            "Trabajó 8 horas hasta las 17 horas",
            vec![("8 horas", TimeKind::Duration, "PT8H"), ("hasta las 17", TimeKind::TimeRange, "T17")],
        ),
        (
            "desde las 9h hasta las 2 horas",
            vec![("desde las 9h", TimeKind::TimeRange, "T09"), ("hasta las 2", TimeKind::TimeRange, "T02")],
        ),
        (
            "desde las 9 horas\nhasta las 17:30",
            vec![("desde las 9", TimeKind::TimeRange, "T09"), ("hasta las 17:30", TimeKind::TimeRange, "T17:30")],
        ),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, expected, "{text:?}");
    }
}

/// After another cue a lone bound is a clock too, as it is without its
/// unit; words that count the hours still make a duration. A range of two
/// joined bounds is never a count.
#[test]
fn a_bound_after_another_cue_keeps_its_clock() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        ("antes de las 19 h", vec![("antes de las 19", TimeKind::TimeRange, "T19")]),
        ("a partir de las 9 horas", vec![("a partir de las 9", TimeKind::TimeRange, "T09")]),
        ("no más tarde que las 18 horas", vec![("no más tarde que las 18", TimeKind::TimeRange, "T18")]),
        ("cerca de las 2 horas", vec![("cerca de las 2", TimeKind::Time, "T02")]),
        ("después de las 21 h del lunes", vec![("después de las 21", TimeKind::TimeRange, "T21")]),
        ("antes de las 19 horas de viaje", vec![("19 horas", TimeKind::Duration, "PT19H")]),
        ("de 9h a 14h de verano", vec![("de 9h a 14h", TimeKind::TimeRange, "(T09,T14,PT5H)")]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        // The day or the season after the clock is a mention of its own.
        assert_eq!(rows[..1], expected, "{text:?}");
    }
}

#[test]
fn y_las_and_half_past_hour_units_read_as_clocks() {
    let annotator = TimeAnnotator::spanish();
    for (text, expected) in [
        ("llegadas el lunes y las 14 h", vec![("lunes", TimeKind::Date, ""), ("14 h", TimeKind::Time, "T14")]),
        ("llegadas el lunes y las 14 horas", vec![("lunes", TimeKind::Date, ""), ("14 horas", TimeKind::Time, "T14")]),
        ("hasta las 2 h y media", vec![("hasta las 2 h y media", TimeKind::TimeRange, "T02:30")]),
        ("hasta las 2 horas y media", vec![("hasta las 2 horas y media", TimeKind::TimeRange, "T02:30")]),
        ("a las 2 h y media", vec![("2 h y media", TimeKind::Time, "T02:30")]),
        (
            "hasta las 2 h y media de la tarde",
            vec![("hasta las 2 h y media de la tarde", TimeKind::TimeRange, "T14:30")],
        ),
        ("durante 20 horas", vec![("20 horas", TimeKind::Duration, "PT20H")]),
        ("dura 2 h y media", vec![("2 h y media", TimeKind::Duration, "PT2.5H")]),
        ("durante las 2 h y media", vec![("2 h y media", TimeKind::Duration, "PT2.5H")]),
        ("hasta las 2 h y media de viaje", vec![("2 h y media", TimeKind::Duration, "PT2.5H")]),
        ("hasta las 24 h y media", vec![("24 h y media", TimeKind::Duration, "PT24.5H")]),
        ("<= las 3 h", vec![("<= las 3 h", TimeKind::TimeRange, "T03")]),
        ("> las 14 h", vec![("> las 14 h", TimeKind::TimeRange, "T14")]),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, expected, "{text:?}");
    }
}
