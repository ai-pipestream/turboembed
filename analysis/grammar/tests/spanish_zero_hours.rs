use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn an_elapsed_zero_does_not_leave_a_bare_midnight() {
    let annotator = TimeAnnotator::spanish();
    for unit in ["hora", "horas", "h"] {
        for tail in [
            "de nacer",
            "del alta",
            "tras la dosis",
            "diarias",
            "luego de la cirugía",
            "antes del ingreso",
            "siguientes a la cirugía",
        ] {
            let text = format!("A las 0\u{a0}{unit} {tail}");
            let times = annotator.find(&text, ViewId::SOURCE, None);
            assert!(times.kind.is_empty(), "{text}: {:?}", times.kind);
        }
    }
}

#[test]
fn midnight_still_accepts_an_hour_unit_and_a_date() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    for (text, surface, kind, value) in [
        ("a las 0", "0", TimeKind::Time, "T00"),
        ("a las 0 horas", "0 horas", TimeKind::Time, "T00"),
        ("a las 00 h", "00 h", TimeKind::Time, "T00"),
        ("a las 0 horas de la mañana", "0 horas de la mañana", TimeKind::Time, "T00"),
        ("a las 0 h del martes", "0 h del martes", TimeKind::DateTime, "XXXX-WXX-2T00"),
        ("a las 1 horas de nacer", "1 horas", TimeKind::Duration, "PT1H"),
        ("a las 0 h\ntras la dosis", "0 h", TimeKind::Time, "T00"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(surface, kind, value)], "{text}");
    }
}
