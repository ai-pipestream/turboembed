use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

#[test]
fn relative_ranges_do_not_mix_business_days_with_clock_units() {
    let english = TimeAnnotator::english();
    let dutch = TimeAnnotator::dutch();
    let spanish = TimeAnnotator::spanish();
    for (annotator, text, reference) in [
        (&english, "next 2 business days and 1 hour", Some("2026-07-17T00:00")),
        (&english, "past 2 business days and 1 hour", Some("2026-07-20T12:00")),
        (&english, "past 1 business day and 30 minutes", Some("2026-07-20T12:00")),
        (&english, "next 1 business day and 30 seconds", Some("2026-07-17T00:00")),
        (&english, "within the next 2 business days and 1 hour", Some("2026-07-17T00:00")),
        (&english, "within 2 business days and 1 hour", Some("2026-07-17T00:00")),
        (&english, "within 2 business days and 1 hour", None),
        (&english, "within 1 business day and 30 minutes", Some("2026-07-17T00:00")),
        (&english, "within 1 business day and 30 seconds", Some("2026-07-17T00:00")),
        (&english, "within 2 working days and 1 hour", Some("2026-07-17T00:00")),
        (&english, "within the next business day and 1 hour", Some("2026-07-17T00:00")),
        (&english, "within the next working day and 30 minutes", Some("2026-07-17T00:00")),
        (&english, "within the next weekday and 1 hour", Some("2026-07-17T00:00")),
        (&english, "within 2 weekdays and 1 hour", Some("2026-07-17T00:00")),
        (&english, "Reply within 2 business days and 1 hour please.", Some("2026-07-17T00:00")),
        (&dutch, "binnen 2 werkdagen en 1 uur", Some("2026-07-17T00:00")),
        (&dutch, "binnen 2 werkdagen en 1 uur", None),
        (&dutch, "binnen de komende 2 werkdagen en 1 uur", Some("2026-07-17T00:00")),
        (&dutch, "binnen 1 werkdag en 30 minuten", Some("2026-07-17T00:00")),
        (&dutch, "binnen 1 werkdag en 30 seconden", Some("2026-07-17T00:00")),
        (&dutch, "binnen 2 weekdagen en 1 uur", Some("2026-07-17T00:00")),
        (&dutch, "binnen de komende 2 weekdagen en 1 uur", Some("2026-07-17T00:00")),
        (&dutch, "komende 2 werkdagen en 1 uur", Some("2026-07-17T00:00")),
        (&dutch, "afgelopen 2 werkdagen en 1 uur", Some("2026-07-20T12:00")),
        (&dutch, "2 werkdagen en 1 uur in de toekomst", Some("2026-07-17T00:00")),
        (&spanish, "dentro de 1 habil y 1 hora", Some("2026-07-17T00:00")),
        (&spanish, "dentro de 1 hábil y 1 hora", Some("2026-07-17T00:00")),
        (&spanish, "dentro de 1 hábil y 1 hora", None),
        (&spanish, "dentro de 1 habil y 30 minutos", Some("2026-07-17T00:00")),
        (&spanish, "dentro de 1 habil y 30 segundos", Some("2026-07-17T00:00")),
        (&spanish, "dentro de proximo 1 habil y 1 hora", Some("2026-07-17T00:00")),
        (&spanish, "dentro de próximo 1 hábil y 1 hora", Some("2026-07-17T00:00")),
        (&spanish, "proximo 1 habil y 1 hora", Some("2026-07-17T00:00")),
        (&spanish, "pasado 1 habil y 1 hora", Some("2026-07-20T12:00")),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference.and_then(DateTime::parse));
        let mentions: Vec<_> = rows.spans.iter().map(|(i, _)| rows.get(i).timex).collect();
        assert!(mentions.is_empty(), "{text} produces {mentions:?}");
    }
}

#[test]
fn business_day_and_calendar_clock_ranges_keep_their_endpoints() {
    let english = TimeAnnotator::english();
    let dutch = TimeAnnotator::dutch();
    let spanish = TimeAnnotator::spanish();
    let reference = DateTime::parse("2026-07-17T00:00");
    for (annotator, text, kind, timex) in [
        (&english, "next 2 business days", TimeKind::DateRange, "(2026-07-20,2026-07-22,P2BD)"),
        (
            &english,
            "next 2 days and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
        (&english, "within 2 business days", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (&english, "within 2 working days", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (
            &english,
            "within 2 days and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
        (&english, "within the next 2 business days", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (
            &english,
            "within the next 2 days and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
        (
            &english,
            "within the next day and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-18T01:00:00,P1DT1H)",
        ),
        (&dutch, "binnen 2 werkdagen", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (&dutch, "binnen de komende 2 werkdagen", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2BD)"),
        (&dutch, "binnen 2 weekdagen", TimeKind::DateRange, "(2026-07-17,2026-07-21,P2WD)"),
        (
            &dutch,
            "binnen 2 dagen en 1 uur",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
        (
            &dutch,
            "binnen de komende 2 dagen en 1 uur",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
        (&spanish, "dentro de 1 habil", TimeKind::DateRange, "(2026-07-17,2026-07-18,P1BD)"),
        (&spanish, "dentro de 1 hábil", TimeKind::DateRange, "(2026-07-17,2026-07-18,P1BD)"),
        (
            &spanish,
            "dentro de 2 días y 1 hora",
            TimeKind::DateTimeRange,
            "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)",
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(mentions, [(text, kind, timex)], "{text}");
    }
}

#[test]
fn paragraph_break_separates_business_day_range_from_following_duration() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-17T00:00");
    for text in [
        "next 2 business days\r\n\r\n1 hour",
        "next 2 business days\n\n1 hour",
        "next 2 business days\n  \n1 hour",
        "next 2 business days\u{2029}1 hour",
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(
            mentions,
            [
                ("next 2 business days", TimeKind::DateRange, "(2026-07-20,2026-07-22,P2BD)"),
                ("1 hour", TimeKind::Duration, "PT1H"),
            ],
            "{text:?}"
        );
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
        (TimeAnnotator::spanish(), "dentro de una hora y un día hábil"),
        (TimeAnnotator::spanish(), "dentro de una hora y 1 hábil"),
        (TimeAnnotator::spanish(), "dentro de 30 minutos y 2 días laborables"),
        (TimeAnnotator::spanish(), "dentro de próximo 1 hora y 1 hábil"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> = rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).timex)).collect();
        assert!(mentions.is_empty(), "{text}: {mentions:?}");
    }
}
