use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn business_day_ranges_require_whole_counts() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-17T00:00");
    for text in ["next 1.5 business days", "past 1.5 business days", "next 1.001 business days"] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let ranges: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, _)| rows.get(i))
            .filter(|row| row.kind == TimeKind::DateRange)
            .map(|row| row.timex)
            .collect();
        assert!(ranges.is_empty(), "{text} produces {ranges:?}");
    }
    for (text, expected) in [
        ("next 2 business days", "(2026-07-20,2026-07-22,P2BD)"),
        ("past 2 business days", "(2026-07-15,2026-07-17,P2BD)"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(mentions, [(text, TimeKind::DateRange, expected)]);
    }
}
