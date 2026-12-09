use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn uncounted_spanish_next_business_day_is_a_date() {
    let annotator = TimeAnnotator::spanish();
    for (text, reference, date) in [
        ("el próximo día hábil", "2026-07-17T00:00", "2026-07-20"),
        ("el proximo dia habil", "2026-07-18T00:00", "2026-07-20"),
        ("el siguiente día laborable", "2026-07-19T00:00", "2026-07-20"),
        ("el próximo día laboral", "2026-07-20T00:00", "2026-07-21"),
        ("próximo día hábil", "2026-07-17T00:00", "2026-07-20"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
        let mentions: Vec<_> = times
            .spans
            .iter()
            .map(|(i, span)| {
                let row = times.get(i);
                (&text[span.range()], row.kind, row.grain, row.timex)
            })
            .collect();
        assert_eq!(mentions, [(text, TimeKind::Date, TimeGrain::Day, date)], "{text}");
    }
}
