use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn next_and_past_ranges_do_not_mix_business_days_with_clock_units() {
    let annotator = TimeAnnotator::english();
    for (text, reference) in [
        ("next 2 business days and 1 hour", "2026-07-17T00:00"),
        ("past 2 business days and 1 hour", "2026-07-20T12:00"),
        ("past 1 business day and 30 minutes", "2026-07-20T12:00"),
        ("next 1 business day and 30 seconds", "2026-07-17T00:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
        let ranges: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, _)| rows.get(i))
            .filter(|row| matches!(row.kind, TimeKind::DateRange | TimeKind::DateTimeRange))
            .map(|row| row.timex)
            .collect();
        assert!(ranges.is_empty(), "{text} produces {ranges:?}");
    }
}

#[test]
fn business_day_and_calendar_clock_ranges_keep_their_endpoints() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-17T00:00");
    for (text, kind, timex) in [
        ("next 2 business days", TimeKind::DateRange, "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 days and 1 hour", TimeKind::DateTimeRange, "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(mentions, [(text, kind, timex)]);
    }
}
