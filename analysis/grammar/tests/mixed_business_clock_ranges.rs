use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn relative_ranges_do_not_mix_business_days_with_clock_units() {
    let annotator = TimeAnnotator::english();
    for (text, reference) in [
        ("next 2 business days and 1 hour", "2026-07-17T00:00"),
        ("past 2 business days and 1 hour", "2026-07-20T12:00"),
        ("past 1 business day and 30 minutes", "2026-07-20T12:00"),
        ("next 1 business day and 30 seconds", "2026-07-17T00:00"),
        ("within the next 2 business days and 1 hour", "2026-07-17T00:00"),
        ("within 2 business days and 1 hour", "2026-07-17T00:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
        let mentions: Vec<_> = rows.spans.iter().map(|(i, _)| rows.get(i).timex).collect();
        assert!(mentions.is_empty(), "{text} produces {mentions:?}");
    }
}

#[test]
fn business_day_and_calendar_clock_ranges_keep_their_endpoints() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-17T00:00");
    for (text, kind, timex) in [
        ("next 2 business days", TimeKind::DateRange, "(2026-07-20,2026-07-22,P2BD)"),
        ("next 2 days and 1 hour", TimeKind::DateTimeRange, "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)"),
        ("within the next 2 business days", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (
            "within the next 2 days and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(mentions, [(text, kind, timex)]);
    }
}

#[test]
fn within_rejects_clock_first_working_day_conjunctions() {
    let reference = DateTime::parse("2026-07-17T00:00");
    for (annotator, text) in [
        (TimeAnnotator::english(), "within one hour and two business days"),
        (TimeAnnotator::english(), "within the next 30 minutes and 2 weekdays"),
        (TimeAnnotator::dutch(), "binnen een uur en twee werkdagen"),
        (TimeAnnotator::dutch(), "binnen de komende 1 uur en 2 weekdagen"),
        (TimeAnnotator::spanish(), "dentro de una hora y un hábil"),
        (TimeAnnotator::spanish(), "dentro de próximo 1 hora y 1 hábil"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> = rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).timex)).collect();
        assert!(mentions.is_empty(), "{text}: {mentions:?}");
    }
}
