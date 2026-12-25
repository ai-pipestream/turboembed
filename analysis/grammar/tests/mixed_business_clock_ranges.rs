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
        (TimeAnnotator::spanish(), "dentro de una hora y 1 hábil"),
        (TimeAnnotator::spanish(), "dentro de una hora y un día hábil"),
        (TimeAnnotator::spanish(), "dentro de una hora y 2 días hábiles"),
        (TimeAnnotator::spanish(), "dentro de una hora y 2 días laborables"),
        (TimeAnnotator::spanish(), "dentro de una hora y 1 día laboral"),
        (TimeAnnotator::spanish(), "dentro de 1 hora y 2 dias habiles"),
        (TimeAnnotator::spanish(), "dentro de 30 minutos y 2 días laborables"),
        (TimeAnnotator::spanish(), "dentro de próximo 1 hora y 1 hábil"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mentions: Vec<_> = rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).timex)).collect();
        assert!(mentions.is_empty(), "{text}: {mentions:?}");
    }
}

fn timed(annotator: &TimeAnnotator, text: &str) -> Vec<(String, TimeKind, String)> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-17T00:00"));
    rows.spans
        .iter()
        .map(|(i, span)| (text[span.range()].to_string(), rows.get(i).kind, rows.get(i).timex.to_string()))
        .collect()
}

const HOUR: &str = "(2026-07-17T00:00:00,2026-07-17T01:00:00,PT1H)";
const DAYS_HOUR: &str = "(2026-07-17T00:00:00,2026-07-19T01:00:00,P2DT1H)";

#[test]
fn clock_first_edges_keep_valid_mentions_and_exact_spans() {
    let english = TimeAnnotator::english();
    let dutch = TimeAnnotator::dutch();
    let spanish = TimeAnnotator::spanish();
    let hour = (String::from("within one hour"), TimeKind::DateTimeRange, HOUR.to_string());
    let days = (String::from("two days"), TimeKind::Duration, "P2D".to_string());
    let weeks = (String::from("two weeks"), TimeKind::Duration, "P2W".to_string());
    let business = (String::from("two business days"), TimeKind::Duration, "P2BD".to_string());

    assert_eq!(timed(&english, "within one hour"), std::slice::from_ref(&hour));
    assert_eq!(
        timed(&english, "within 1 hour and 2 days"),
        [
            ("within 1 hour".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("2 days".into(), TimeKind::Duration, "P2D".into()),
        ]
    );
    assert_eq!(timed(&english, "within one hour and two days"), [hour.clone(), days]);
    assert_eq!(timed(&english, "within one hour and two weeks"), [hour.clone(), weeks]);
    assert_eq!(
        timed(&english, "within 2 days and 1 hour"),
        [("within 2 days and 1 hour".into(), TimeKind::DateTimeRange, DAYS_HOUR.into(),)]
    );
    assert_eq!(
        timed(&english, "within 2 days, 1 hour"),
        [("within 2 days, 1 hour".into(), TimeKind::DateTimeRange, DAYS_HOUR.into(),)]
    );
    assert_eq!(timed(&english, "within one hour or two business days"), [hour.clone(), business]);
    assert_eq!(
        timed(&english, "within one hour, two days"),
        [hour.clone(), ("two days".into(), TimeKind::Duration, "P2D".into()),]
    );
    assert_eq!(
        timed(&english, "within the next hour and 2 days"),
        [("within the next hour and 2 days".into(), TimeKind::DateTimeRange, DAYS_HOUR.into(),)]
    );
    assert_eq!(
        timed(&english, "within the next hour, 2 days"),
        [("within the next hour, 2 days".into(), TimeKind::DateTimeRange, DAYS_HOUR.into(),)]
    );

    for text in [
        "within one hour, two business days",
        "within 1 hour, and 2 business days",
        "within one hour and two working days",
        "within an hour and two weekdays",
        "within 30 minutes and 2 business days",
        "within 1 hour and 30 minutes and 2 business days",
        "within 1 hour and 30 minutes and 2 seconds and 2 business days",
        "within the next hour and two business days",
        "within the next hour, 2 business days",
        "within the next 1 hour and 2 working days",
        "within 1h and 2 business days",
        "Reply within one hour and two business days please.",
    ] {
        assert_eq!(timed(&english, text), [], "{text}");
    }

    let split = "within one hour\n\nand two business days";
    assert_eq!(
        timed(&english, split),
        [
            ("within one hour".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("two business days".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
    assert_eq!(
        timed(&english, "within one hour and two business days. Call Friday."),
        [("Friday".into(), TimeKind::Date, "XXXX-WXX-5".into(),)]
    );
    assert_eq!(
        timed(&english, "Friday within one hour and two business days"),
        [("Friday".into(), TimeKind::Date, "XXXX-WXX-5".into(),)]
    );
    assert_eq!(
        timed(&english, "within 2 days and 1 hour. Within one hour and two business days stays out."),
        [("within 2 days and 1 hour".into(), TimeKind::DateTimeRange, DAYS_HOUR.into())]
    );

    assert_eq!(timed(&dutch, "binnen een uur"), [("binnen een uur".into(), TimeKind::DateTimeRange, HOUR.into(),)]);
    assert_eq!(
        timed(&dutch, "binnen een uur of twee werkdagen"),
        [
            ("binnen een uur".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("twee werkdagen".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
    assert_eq!(
        timed(&dutch, "binnen een uur en twee dagen"),
        [
            ("binnen een uur".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("twee dagen".into(), TimeKind::Duration, "P2D".into()),
        ]
    );
    assert_eq!(
        timed(&dutch, "binnen een uur en twee weken"),
        [
            ("binnen een uur".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("twee weken".into(), TimeKind::Duration, "P2W".into()),
        ]
    );
    for text in [
        "binnen 1 uur en 2 werkdagen",
        "binnen een uur en een werkdag",
        "binnen 30 minuten en 2 weekdagen",
        "binnen een uur, twee werkdagen",
        "binnen de komende 1 uur, 2 werkdagen",
    ] {
        assert_eq!(timed(&dutch, text), [], "{text}");
    }
    assert_eq!(
        timed(&dutch, "binnen een uur\n\nen twee werkdagen"),
        [
            ("binnen een uur".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("twee werkdagen".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
    assert_eq!(
        timed(&dutch, "binnen een uur en twee werkdagen. vrijdag."),
        [("vrijdag".into(), TimeKind::Date, "XXXX-WXX-5".into(),)]
    );

    assert_eq!(
        timed(&spanish, "dentro de una hora"),
        [("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into(),)]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora y un hábil"),
        [("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into(),)]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora y un hábil carpintero"),
        [("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into(),)]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora o 2 días hábiles"),
        [
            ("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("2 días hábiles".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora y dos días"),
        [
            ("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("dos días".into(), TimeKind::Duration, "P2D".into()),
        ]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora y dos semanas"),
        [
            ("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("dos semanas".into(), TimeKind::Duration, "P2W".into()),
        ]
    );
    for text in [
        "dentro de una hora, 2 días hábiles",
        "dentro de una hora, y 1 día laborable",
        "dentro de próximo 1 hora y 1 día hábil",
        "dentro de una hora y 2 dias laborales",
        "dentro de una hora y 1 ha\u{0301}bil",
        "dentro de una hora y 2 días ha\u{0301}biles",
        "dentro de una hora y 1 día laborable",
    ] {
        assert_eq!(timed(&spanish, text), [], "{text}");
    }
    assert_eq!(
        timed(&spanish, "dentro de una hora\n\ny 2 días hábiles"),
        [
            ("dentro de una hora".into(), TimeKind::DateTimeRange, HOUR.into()),
            ("2 días hábiles".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
    assert_eq!(
        timed(&spanish, "dentro de una hora y 2 días hábiles. viernes."),
        [("viernes".into(), TimeKind::Date, "XXXX-WXX-5".into(),)]
    );
}

#[test]
fn undated_clock_for_ranges_decline_working_days() {
    let english = TimeAnnotator::english();
    let friday = DateTime::parse("2026-07-17T00:00");
    for reference in [friday, None] {
        for text in [
            "from 9am for 2 business days and 1 hour",
            "from 9am for 2 business days",
            "from 9am for 2 working days and 1 hour",
            "from 9am for 2 working days",
            "from 9am for 2 weekdays and 1 hour",
            "from 9am for 2 weekdays",
            "for 2 business days from 9am",
            "for 2 business days and 1 hour from 9am",
            "from 9am for 1 business day and 30 minutes",
            "from 9am for 1 business day and 30 seconds",
            "from 9 for 2 business days and 1 hour",
            "from 9 for 2 business days",
            "2 business days starting 9am",
            "2 business days and 1 hour starting 9am",
            "2 business days and 1 hour beginning 9am",
            "from 9am for 1 hour and 2 business days",
            "from 9am for 1 hour and 2 working days",
            "from 9am for 1 hour and 2 weekdays",
            "from 9am for 1 hour, 2 business days",
            "from 9am for 1 hour and 30 minutes and 2 working days",
            "for 1 hour and 2 business days from 9am",
            "1 hour and 2 business days starting 9am",
            "1 hour and 2 business days beginning 9am",
        ] {
            let rows = english.find(text, ViewId::SOURCE, reference);
            let mentions: Vec<_> = rows.spans.iter().map(|(i, _)| rows.get(i).timex).collect();
            assert!(mentions.is_empty(), "{text} @ {reference:?} produces {mentions:?}");
        }
    }

    assert_eq!(
        timed(&english, "from 9am for 2 business days and 1 hour. Call Friday."),
        [("Friday".into(), TimeKind::Date, "XXXX-WXX-5".into())]
    );

    for (text, kind, timex, start, end) in [
        ("from 9am for 2 hours", TimeKind::TimeRange, "(T09,T11:00:00,PT2H)", Some(32_400), Some(39_600)),
        ("for 2 hours from 9am", TimeKind::TimeRange, "(T09,T11:00:00,PT2H)", Some(32_400), Some(39_600)),
        (
            "2026-07-17 from 9am for 2 business days",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T09:00:00,P2BD)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T09:00").map(DateTime::local_seconds),
        ),
        (
            "2026-07-17 from 9am for 2 business days and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T10:00:00,P2BDT1H)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:00").map(DateTime::local_seconds),
        ),
        (
            "2026-07-17 from 9am for 1 hour and 2 business days",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T10:00:00,P2BDT1H)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:00").map(DateTime::local_seconds),
        ),
        (
            "2026-07-17 from 9am for 1 hour and 2 business days and 30 minutes",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T10:30:00,P2BDT1H30M)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:30").map(DateTime::local_seconds),
        ),
        (
            "for 1 hour and 2 working days from 2026-07-17 at 9am",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T10:00:00,P2BDT1H)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:00").map(DateTime::local_seconds),
        ),
        (
            "2026-07-17 from 9am for 2 weekdays and 1 hour",
            TimeKind::DateTimeRange,
            "(2026-07-17T09:00:00,2026-07-21T10:00:00,P2WDT1H)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:00").map(DateTime::local_seconds),
        ),
        (
            "Friday from 9am for 2 business days and 1 hour",
            TimeKind::DateTimeRange,
            "(XXXX-WXX-5T09:00:00,XXXX-WXX-2T10:00:00,P2BDT1H)",
            DateTime::parse("2026-07-17T09:00").map(DateTime::local_seconds),
            DateTime::parse("2026-07-21T10:00").map(DateTime::local_seconds),
        ),
    ] {
        let rows = english.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.timex, row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, kind, timex, start, end)], "{text}");
    }

    for text in ["2026-07-17 from 9am for 1.5 business days", "2026-07-17 from 9am for 1 hour and 1.5 weekdays"] {
        assert!(english.find(text, ViewId::SOURCE, friday).spans.is_empty(), "{text}");
    }
}

#[test]
fn clock_for_ranges_keep_mixed_durations_in_any_order() {
    let english = TimeAnnotator::english();
    let start = "2026-07-17T09:00:00";
    let reference = DateTime::parse(start);
    for (parts, end, duration) in [
        (&["1 hour", "2 business days"][..], "2026-07-21T10:00:00", "P2BDT1H"),
        (&["2 business days", "1 hour"][..], "2026-07-21T10:00:00", "P2BDT1H"),
        (&["1 hour", "1 week", "2 business days"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
        (&["1 hour", "2 business days", "1 week"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
        (&["1 week", "1 hour", "2 business days"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
        (&["1 week", "2 business days", "1 hour"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
        (&["2 business days", "1 hour", "1 week"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
        (&["2 business days", "1 week", "1 hour"][..], "2026-07-28T10:00:00", "P1W2BDT1H"),
    ] {
        for separator in [" and ", " ", ", ", ", and "] {
            let text = format!("from 9am for {}", parts.join(separator));
            for anchor in [None, reference] {
                assert!(english.find(&text, ViewId::SOURCE, anchor).spans.is_empty(), "{text} @ {anchor:?}");
            }

            let text = format!("2026-07-17 {text}");
            let timex = format!("({start},{end},{duration})");
            let rows = english.find(&text, ViewId::SOURCE, None);
            let mentions: Vec<_> = rows
                .spans
                .iter()
                .map(|(i, span)| {
                    let row = rows.get(i);
                    (&text[span.range()], row.kind, row.timex, row.start, row.end)
                })
                .collect();
            assert_eq!(
                mentions,
                [(
                    text.as_str(),
                    TimeKind::DateTimeRange,
                    timex.as_str(),
                    reference.map(DateTime::local_seconds),
                    DateTime::parse(end).map(DateTime::local_seconds),
                )],
                "{text}"
            );
        }
    }
}

#[test]
fn clock_for_ranges_keep_separate_durations() {
    let english = TimeAnnotator::english();
    for (text, remainder, timex) in [
        ("from 9am for 1 hour or 2 business days", "2 business days", "P2BD"),
        ("from 9am for 1 hour\n\nand 2 business days", "2 business days", "P2BD"),
        ("from 9am for 1 hour. 2 business days", "2 business days", "P2BD"),
        ("from 9am for 1 hour and 1 week", "1 week", "P1W"),
    ] {
        assert_eq!(
            timed(&english, text),
            [
                ("from 9am for 1 hour".into(), TimeKind::TimeRange, "(T09,T10:00:00,PT1H)".into()),
                (remainder.into(), TimeKind::Duration, timex.into()),
            ],
            "{text}"
        );
    }
    assert_eq!(
        timed(&english, "1 hour and 2 business days"),
        [
            ("1 hour".into(), TimeKind::Duration, "PT1H".into()),
            ("2 business days".into(), TimeKind::Duration, "P2BD".into()),
        ]
    );
}

/// A declined clock-first conjunction takes its tail with it (#3795):
/// `from now` and a further `and <length>` are no reading of their own.
/// A paragraph break still parts the tail from it.
#[test]
fn a_declined_clock_first_conjunction_takes_its_tail() {
    let english = TimeAnnotator::english();
    let dutch = TimeAnnotator::dutch();
    let spanish = TimeAnnotator::spanish();
    for (annotator, text) in [
        (&english, "within one hour and two business days from now"),
        (&english, "within one hour and two business days, from now"),
        (&english, "within one hour and two business days from tomorrow"),
        (&english, "within one hour and two business days and 5 minutes"),
        (&english, "within one hour and two business days and 5 minutes and 3 seconds"),
        (&english, "within the next 30 minutes and 2 weekdays from now"),
        (&dutch, "binnen een uur en twee werkdagen vanaf nu"),
        (&dutch, "binnen een uur en twee werkdagen en 5 minuten"),
        (&spanish, "dentro de una hora y 2 días hábiles desde ahora"),
        (&spanish, "dentro de una hora y 2 días hábiles a partir de ahora"),
        (&spanish, "dentro de una hora y 2 días hábiles y 5 minutos"),
    ] {
        assert_eq!(timed(annotator, text), [], "{text}");
    }
    assert_eq!(
        timed(&english, "within one hour and two business days\n\nfrom now"),
        [("now".into(), TimeKind::DateTime, "PRESENT_REF".into())]
    );
    // The days-first order still moves from now by the whole length.
    assert_eq!(
        timed(&english, "within two business days and one hour from now"),
        [("two business days and one hour from now".into(), TimeKind::DateTime, "2026-07-21T01:00:00".into())]
    );
}
