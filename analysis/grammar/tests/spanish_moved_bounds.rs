use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation};
use turbo_grammar::TimeAnnotator;

#[test]
fn spanish_heads_bound_the_whole_moved_day() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-14T12:00");
    for (text, relation) in [
        ("más de 3 días después de hoy", Relation::After),
        ("más de 3 días antes de hoy", Relation::Before),
        ("menos de 3 días después de hoy", Relation::None),
        ("no menos de 3 días después de hoy", Relation::Since),
        ("no-menos de tres días después de navidad", Relation::Since),
        ("no menos de 3 horas después de hoy", Relation::Since),
        ("no-menos de 3 horas después de hoy", Relation::Since),
        ("no-menos de 3 días antes de navidad", Relation::Until),
        ("no menos-de 3 días antes de navidad", Relation::Until),
        ("no-menos de 3 horas antes de navidad", Relation::Until),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).modifier.relation)).collect();
        assert_eq!(rows, [(text, relation)]);
    }
}
