use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn business_day_shifts_skip_weekends() {
    let annotator = TimeAnnotator::english();
    for (text, reference, expected) in [
        ("2 business days after today", "2026-07-17T00:00", "2026-07-21"),
        ("2 business days before today", "2026-07-20T00:00", "2026-07-16"),
        ("5 business days after today", "2026-07-18T00:00", "2026-07-24"),
        ("5 business days before today", "2026-07-19T00:00", "2026-07-13"),
        ("6 business days after today", "2026-07-17T00:00", "2026-07-27"),
        ("2 days after today", "2026-07-17T00:00", "2026-07-19"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.grain, row.timex)
            })
            .collect();
        assert_eq!(mentions, [(text, TimeKind::Date, TimeGrain::Day, expected)], "{text} at {reference}");
    }
}
