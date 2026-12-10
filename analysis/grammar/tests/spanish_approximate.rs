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
