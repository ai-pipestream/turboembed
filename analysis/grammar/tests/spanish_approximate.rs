use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn cerca_joins_a_date_and_clock_on_the_same_line() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    for (phrase, timex) in
        [("lunes cerca de las 3 de la tarde", "XXXX-WXX-1T15"), ("14 de julio cerca de las tres", "XXXX-07-14T03")]
    {
        let text = format!("reunión el {phrase}");
        let times = annotator.find(&text, ViewId::SOURCE, reference);
        let rows: Vec<_> = times
            .spans
            .iter()
            .map(|(i, s)| {
                let t = times.get(i);
                (&text[s.range()], t.kind, t.timex, t.modifier.relation)
            })
            .collect();
        assert_eq!(rows, [(phrase, TimeKind::DateTime, timex, Relation::Approx)]);
    }
}

#[test]
fn an_approximate_clock_cannot_join_a_date_across_lines() {
    let annotator = TimeAnnotator::spanish();
    for text in ["lunes\ncerca de las tres", "lunes alrededor de\nlas 3", "lunes\u{2028}alrededor de las 3"] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
        assert!(!times.kind.contains(&TimeKind::DateTime), "{text:?}");
    }
}

/// The line rule is for the approximate cue: a worded bound still takes
/// the date on the line before it, as on `main`.
#[test]
fn a_worded_bound_still_joins_a_date_across_lines() {
    let annotator = TimeAnnotator::spanish();
    let text = "lunes\nantes de las 3";
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    let rows: Vec<_> = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).modifier.relation)).collect();
    assert_eq!(rows, [(text, Relation::Before)]);
}

/// `alrededor de` between a date and its clock is the same cue as `cerca
/// de`: the reading carries `Approx`, so a query need not search the
/// mention's text for the word.
#[test]
fn alrededor_between_a_date_and_clock_marks_the_reading() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    for (text, timex) in [
        ("mañana alrededor de las 10 de la mañana", "2026-07-15T10"),
        ("el lunes alrededor de las 3 de la tarde", "XXXX-WXX-1T15"),
        ("el 14 de julio alrededor de las 3", "XXXX-07-14T03"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> = times
            .spans
            .iter()
            .map(|(i, _)| {
                let t = times.get(i);
                (t.kind, t.timex, t.modifier.relation)
            })
            .collect();
        assert_eq!(rows, [(TimeKind::DateTime, timex, Relation::Approx)], "{text}");
    }
}
