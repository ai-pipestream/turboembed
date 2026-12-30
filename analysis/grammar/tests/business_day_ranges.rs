use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, Relation, TimeGrain, TimeKind};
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

#[test]
fn next_and_following_business_day_match_one_business_day_after_today() {
    let annotator = TimeAnnotator::english();
    let phrases = [
        "next business day",
        "the next business day",
        "following business day",
        "the following business day",
        "next working day",
        "the next working day",
        "following working day",
        "the following working day",
    ];
    for (reference_text, expected_timex) in [
        // Friday, Saturday, and Sunday all advance to Monday.
        ("2026-07-17T00:00", "2026-07-20"),
        ("2026-07-18T00:00", "2026-07-20"),
        ("2026-07-19T00:00", "2026-07-20"),
        // Tuesday advances to Wednesday.
        ("2026-07-14T00:00", "2026-07-15"),
    ] {
        let reference = DateTime::parse(reference_text);
        let baseline_rows = annotator.find("1 business day after today", ViewId::SOURCE, reference);
        assert_eq!(baseline_rows.spans.len(), 1);
        let baseline = baseline_rows.get(baseline_rows.spans.iter().next().unwrap().0);
        assert_eq!(baseline.kind, TimeKind::Date);
        assert_eq!(baseline.grain, TimeGrain::Day);
        assert_eq!(baseline.timex, expected_timex);

        for text in phrases {
            let rows = annotator.find(text, ViewId::SOURCE, reference);
            let mentions: Vec<_> = rows
                .spans
                .iter()
                .map(|(i, span)| {
                    let row = rows.get(i);
                    (&text[span.range()], row.kind, row.grain, row.timex, row.start, row.end)
                })
                .collect();
            assert_eq!(
                mentions,
                [(text, baseline.kind, baseline.grain, baseline.timex, baseline.start, baseline.end)],
                "{text} at {reference_text}",
            );
        }
    }
}

#[test]
fn next_business_day_rejects_plurals_and_composes_with_bounds() {
    let annotator = TimeAnnotator::english();
    let friday = DateTime::parse("2026-07-17T00:00");

    for text in [
        "next business days",
        "the next business days",
        "next working days",
        "the following working days",
        "this business day",
        "coming business day",
        "upcoming working day",
        "last business day",
        "previous business day",
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows.spans.iter().map(|(i, _)| rows.get(i).timex).collect();
        assert!(mentions.is_empty(), "{text} produces {mentions:?}");
    }

    // `night` is a part of day on its own, never a business day.
    for text in ["next business night", "the next working night"] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> =
            rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
        assert_eq!(mentions, [("night", TimeKind::TimeRange, "TNI")], "{text}");
    }

    for text in ["by the next business day", "before the following working day"] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.modifier.relation, row.timex)
            })
            .collect();
        assert_eq!(mentions, [(text, TimeKind::DateRange, Relation::Before, "2026-07-20")]);
    }

    let sentence = "If submitted Friday, the next business day is Monday";
    let rows = annotator.find(sentence, ViewId::SOURCE, friday);
    let mentions: Vec<_> =
        rows.spans.iter().map(|(i, span)| (&sentence[span.range()], rows.get(i).kind, rows.get(i).timex)).collect();
    assert_eq!(
        mentions,
        [
            ("Friday", TimeKind::Date, "XXXX-WXX-5"),
            ("the next business day", TimeKind::Date, "2026-07-20"),
            ("Monday", TimeKind::Date, "XXXX-WXX-1"),
        ],
    );
}

#[test]
fn next_business_day_composes_with_clock_and_morning() {
    let annotator = TimeAnnotator::english();
    let friday = DateTime::parse("2026-07-17T09:00");
    let seconds = |text| DateTime::parse(text).map(DateTime::local_seconds);
    for (text, kind, timex, start, end) in [
        ("next business day at 3pm", TimeKind::DateTime, "2026-07-20T15", "2026-07-20T15:00", None),
        (
            "next business day morning",
            TimeKind::DateTimeRange,
            "2026-07-20TMO",
            "2026-07-20T08:00",
            Some("2026-07-20T12:00"),
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.timex, row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, kind, timex, seconds(start), end.and_then(seconds))], "{text}");
    }
}

#[test]
fn next_business_day_range_ends_on_a_weekday_of_its_week() {
    let annotator = TimeAnnotator::english();
    let friday = DateTime::parse("2026-07-17T09:00");
    let seconds = |text| DateTime::parse(text).map(DateTime::local_seconds);
    for (text, timex, end) in [
        ("from next business day until Friday", "(2026-07-20,2026-07-24,P4D)", "2026-07-24T00:00"),
        ("between next business day and Friday", "(2026-07-20,2026-07-24,P4D)", "2026-07-24T00:00"),
        ("from the next business day until Thursday", "(2026-07-20,2026-07-23,P3D)", "2026-07-23T00:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, friday);
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.timex, row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, TimeKind::DateRange, timex, seconds("2026-07-20T00:00"), seconds(end))], "{text}");
    }
}

#[test]
fn bare_weekday_ends_resolve_from_the_next_business_day() {
    let annotator = TimeAnnotator::english();
    let seconds = |text: &str| DateTime::parse(text).map(DateTime::local_seconds);
    for (reference, phrase, start, end, days) in [
        ("2026-07-17T09:00", "from next business day until Friday", "2026-07-20", "2026-07-24", 4),
        ("2026-07-18T09:00", "from the following working day to Friday", "2026-07-20", "2026-07-24", 4),
        ("2026-07-19T09:00", "from next working day until Sunday", "2026-07-20", "2026-07-26", 6),
        ("2026-07-14T09:00", "from next business day until Friday", "2026-07-15", "2026-07-17", 2),
        ("2026-07-14T09:00", "from next business day until Monday", "2026-07-15", "2026-07-20", 5),
        ("2027-12-31T19:00", "from next business day until Friday", "2028-01-03", "2028-01-07", 4),
        ("2026-07-14T09:00", "from next business day until next Friday", "2026-07-15", "2026-07-24", 9),
    ] {
        let text = format!("réunion 📅 {phrase}.");
        let rows = annotator.find(&text, ViewId::SOURCE, DateTime::parse(reference));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap_or_else(|| panic!("{reference} {phrase}"));
        assert!(spans.next().is_none(), "{text}");
        let row = rows.get(i);
        assert_eq!((&text[span.range()], row.kind, row.grain), (phrase, TimeKind::DateRange, TimeGrain::Day));
        assert_eq!(row.timex, format!("({start},{end},P{days}D)"), "{reference} {phrase}");
        assert_eq!(row.start, seconds(&format!("{start}T00:00")));
        assert_eq!(row.end, seconds(&format!("{end}T00:00")));
    }
}

#[test]
fn a_decimal_count_is_not_the_calendar_start_of_a_business_day_move() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T00:00");
    let seconds = |s| DateTime::parse(s).map(DateTime::local_seconds);
    for (phrase, surface, timex, start, end) in [
        ("1.2 to 3 business days from today", "3 business days from today", "2026-07-17", "2026-07-17T00:00", None),
        ("1.5 to 3 business days from today", "3 business days from today", "2026-07-17", "2026-07-17T00:00", None),
        ("1.5 to 3 working days from today", "3 working days from today", "2026-07-17", "2026-07-17T00:00", None),
        (
            "1.5 to three working days from today",
            "three working days from today",
            "2026-07-17",
            "2026-07-17T00:00",
            None,
        ),
        (
            "1 to 3 working days from today",
            "1 to 3 working days from today",
            "(2026-07-15,2026-07-17,P2D)",
            "2026-07-15T00:00",
            Some("2026-07-17T00:00"),
        ),
        ("1.5 to 3.7", "1.5 to 3.7", "(XXXX-01-05,XXXX-03-07,P61D)", "2026-01-05T00:00", Some("2026-03-07T00:00")),
        (
            "1.5 to twenty three business days from today",
            "twenty three business days from today",
            "2026-08-14",
            "2026-08-14T00:00",
            None,
        ),
        ("on 1.5 to 3 business\n\ndays", "1.5", "XXXX-01-05", "2027-01-05T00:00", None),
        ("on 1.5 to 3 business https://example.com/ days", "1.5", "XXXX-01-05", "2027-01-05T00:00", None),
        ("on 1.5 to 3 business meetings", "1.5", "XXXX-01-05", "2027-01-05T00:00", None),
        ("on 1.5\n\nbusiness days are different", "1.5", "XXXX-01-05", "2027-01-05T00:00", None),
    ] {
        let found = annotator.find(phrase, ViewId::SOURCE, reference);
        let actual: Vec<_> = found
            .spans
            .iter()
            .map(|(i, s)| {
                let r = found.get(i);
                (&phrase[s.range()], r.timex, r.start, r.end)
            })
            .collect();
        assert_eq!(actual, [(surface, timex, seconds(start), end.and_then(seconds))], "{phrase}");
    }
}

#[test]
fn a_zero_or_hyphenated_upper_count_does_not_turn_the_fraction_into_a_date() {
    let annotator = TimeAnnotator::english();
    for (tail, expected) in [
        ("3 business days ago", "2026-07-09"),
        ("0 days from today", "2026-07-14"),
        ("0 days ago", "2026-07-14"),
        ("0 business days from today", "2026-07-14"),
        ("zero working days from today", "2026-07-14"),
        ("3-business days from today", "2026-07-17"),
    ] {
        let text = format!("1.5 to {tail}");
        let rows = annotator.find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!((&text[span.range()], rows.get(i).timex), (tail, expected), "{text}");
        assert_eq!(rows.get(i).start, DateTime::parse(&format!("{expected}T00:00")).map(DateTime::local_seconds));
        assert_eq!(rows.get(i).end, None);
        assert!(spans.next().is_none(), "{text}");
    }
}

#[test]
fn a_conjunction_after_a_date_can_introduce_an_independent_duration() {
    let annotator = TimeAnnotator::english();
    for amount in ["a few days", "several days", "two business days", "twenty three days", "a couple of days"] {
        let text = format!("The outage started on 5.12 and {amount} later it was fixed.");
        let rows = annotator.find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let (i, span) = rows.spans.iter().next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!((&text[span.range()], rows.get(i).timex), ("5.12", "XXXX-05-12"), "{text}");
    }
}

#[test]
fn a_following_duration_cannot_erase_a_date_or_the_end_of_a_range() {
    let annotator = TimeAnnotator::english();
    let seconds = |s| DateTime::parse(s).map(DateTime::local_seconds);
    let may = seconds("2027-05-12T00:00");
    for (text, date, start, end) in [
        ("Errors started after 5.12 - several days of logs are missing.", "after 5.12", may, None),
        ("before 5.12 - a few days of downtime", "before 5.12", None, may),
        ("Submit by 5.25 - three business days before the deadline.", "by 5.25", None, seconds("2027-05-25T00:00")),
        ("by 5.25 - ten business days before the deadline", "by 5.25", None, seconds("2027-05-25T00:00")),
        (
            "Down since 5.25 until two business days ago.",
            "5.25 until two business days ago",
            seconds("2026-05-25T00:00"),
            seconds("2026-07-10T00:00"),
        ),
        (
            "Down since 5.5 until a few days ago.",
            "5.5 until a few days ago",
            seconds("2026-05-05T00:00"),
            seconds("2026-07-11T00:00"),
        ),
        (
            "since 5.5 until ten business days ago",
            "5.5 until ten business days ago",
            seconds("2026-05-05T00:00"),
            seconds("2026-06-30T00:00"),
        ),
        ("by 5.12 - ten business days of logs", "by 5.12", None, may),
        ("Submit by 5.12 - three business days before the deadline.", "by 5.12", None, may),
        (
            "Down since 5.12 until two business days ago.",
            "5.12 until two business days ago",
            seconds("2026-05-12T00:00"),
            seconds("2026-07-10T00:00"),
        ),
        ("until 5.12 – several days of downtime", "until 5.12", None, may),
        (
            "Submit before 2.15 - three business days before the deadline.",
            "before 2.15",
            None,
            seconds("2027-02-15T00:00"),
        ),
        (
            "Submit no later than 2.15 - three business days before the deadline.",
            "no later than 2.15",
            None,
            seconds("2027-02-15T00:00"),
        ),
        ("after 5.12 - ten business days of logs", "after 5.12", may, None),
        (
            "The outage started on 2.5 - a few days later it was fixed.",
            "2.5 - a few days later",
            seconds("2026-02-05T00:00"),
            seconds("2026-07-17T00:00"),
        ),
        (
            "Submit before 2.15 - three business days are needed for review.",
            "before 2.15",
            None,
            seconds("2027-02-15T00:00"),
        ),
        ("no later than 2.15 - three business days required", "no later than 2.15", None, seconds("2027-02-15T00:00")),
        ("after 2.15 - ten business days without power", "after 2.15", seconds("2027-02-15T00:00"), None),
        (
            "Submit before 2.5 - three business days are needed for review.",
            "before 2.5",
            None,
            seconds("2027-02-05T00:00"),
        ),
        ("Submit by 5.25 - ten business days are needed for review.", "by 5.25", None, seconds("2027-05-25T00:00")),
        ("Submit by 2.5 - three business days are needed for review.", "by 2.5", None, seconds("2027-02-05T00:00")),
        ("Errors after 5.25 - ten business days without power.", "after 5.25", seconds("2027-05-25T00:00"), None),
        ("Closed until 5.25 - ten business days.", "until 5.25", None, seconds("2027-05-25T00:00")),
        (
            "Applications open starting 2.5 until three business days before the deadline.",
            "starting 2.5",
            seconds("2027-02-05T00:00"),
            None,
        ),
        ("Closed on 5.25 until ten business days after the audit.", "5.25", seconds("2027-05-25T00:00"), None),
        ("since 5.12 and several days of logs", "since 5.12", may, None),
        ("before 5.12 and a few days later", "before 5.12", None, may),
        ("after 5.12 and two business days later", "after 5.12", may, None),
        ("since 5.12 - 7 business days of logs", "since 5.12", may, None),
        ("since 5.12 - two business days of downtime", "since 5.12", may, None),
        ("on 5.12 - several days of downtime", "5.12", may, None),
        ("on 5.12 – a few days of downtime", "5.12", may, None),
        ("on 5.12 - two business days of downtime", "5.12", may, None),
        (
            "from 5.1 to 5.3 and a few days later",
            "from 5.1 to 5.3",
            seconds("2026-05-01T00:00"),
            seconds("2026-05-03T00:00"),
        ),
        ("1.5 to 3.7 and a few days later", "1.5 to 3.7", seconds("2026-01-05T00:00"), seconds("2026-03-07T00:00")),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let (i, span) = rows.spans.iter().next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!((&text[span.range()], rows.get(i).start, rows.get(i).end), (date, start, end), "{text}");
    }
}

#[test]
fn a_spaced_dash_before_a_moved_point_still_connects_counts() {
    for (head, tail) in [
        ("1.5", "3 business days from today"),
        ("1.5", "3 days later"),
        ("1.5", "several days ago"),
        ("on 1.5", "3 business days from today"),
        ("on 1.5", "3 days later"),
    ] {
        let text = format!("{head} - {tail}");
        let rows = TimeAnnotator::english().find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (_, span) = spans.next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!(&text[span.range()], tail);
        assert!(spans.next().is_none());
    }
}

#[test]
fn a_spaced_dash_can_separate_a_duration_from_a_complete_date_range() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T00:00");
    for tail in
        ["weekdays only", "two business days of downtime", "a few days later it was fixed", "two business days later"]
    {
        let text = format!("from 5.1 to 5.3 - {tail}");
        let rows = annotator.find(&text, ViewId::SOURCE, reference);
        let (i, span) = rows.spans.iter().next().unwrap_or_else(|| panic!("{text}"));
        let row = rows.get(i);
        assert_eq!(&text[span.range()], "from 5.1 to 5.3", "{text}");
        assert_eq!(row.start, DateTime::parse("2026-05-01T00:00").map(DateTime::local_seconds));
        assert_eq!(row.end, DateTime::parse("2026-05-03T00:00").map(DateTime::local_seconds));
    }
}

#[test]
fn a_preposition_does_not_turn_a_duration_count_into_january_fifth() {
    let annotator = TimeAnnotator::english();
    for (text, tail) in [
        ("Symptoms improve after 1.5 - 3 days of treatment.", "3 days"),
        ("after 1.5 - a day", "a day"),
        ("Samples were collected after 1.5 and 3 hours of treatment.", "3 hours"),
        ("Symptoms return after 1.5 and 3 days.", "3 days"),
        ("before 1.5 and 3 hours", "3 hours"),
        ("by 1.5 and 3 days", "3 days"),
        ("Wait times rose from 1.5 to 2.5 - 3 hours.", "3 hours"),
        ("between 1.5 and 2.5 – 3 days", "3 days"),
        ("Refunds arrive after 1.5 - 3 business days\n\nContact support for help.", "3 business days"),
        ("Refunds arrive after 1.5 - 3 business days https://example.com/returns for details", "3 business days"),
        ("Refunds arrive after 1.5 - 3 business days https://example.com/returns", "3 business days"),
        ("Plan on 1.5 to 3 business days for delivery.", "3 business days"),
        ("Count on 1.5 to 3 working days.", "3 working days"),
        ("Refunds arrive after 1.5 - 3 business days of processing.", "3 business days"),
        ("before 1.5 - 3 hours", "3 hours"),
        ("by 1.5 - 3 days", "3 days"),
        ("Refunds arrive after 1.5 - 2.5 business days.", "2.5 business days"),
        ("Refunds arrive after 1.5 - 3 business days.", "3 business days"),
        ("by 1.5 - three working days", "three working days"),
        ("on 1.5 – 3 days", "3 days"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let actual: Vec<_> = rows.spans.iter().map(|(i, s)| (&text[s.range()], rows.get(i).kind)).collect();
        assert_eq!(actual, [(tail, TimeKind::Duration)], "{text}");
    }
}

#[test]
fn an_explicit_range_can_start_on_a_date_and_end_at_a_relative_point() {
    let annotator = TimeAnnotator::english();
    let reference = DateTime::parse("2026-07-14T00:00");
    for (text, start, end) in [
        ("from 5.12 until a few days ago", "2026-05-12", "2026-07-11"),
        ("from 5.12 to several days ago", "2026-05-12", "2026-07-11"),
        ("between 5.12 and a few days ago", "2026-05-12", "2026-07-11"),
        ("from 5.12 to a few days after 5.20", "2027-05-12", "2027-05-23"),
        ("from 5.25 until two business days from today", "2026-05-25", "2026-07-16"),
        ("5.25 to several business days later", "2026-05-25", "2026-07-17"),
        ("from 5.12 until a few days from today", "2026-05-12", "2026-07-17"),
        ("from 5.12 until two business days from today", "2026-05-12", "2026-07-16"),
        ("between 5.12 and a few days from now", "2026-05-12", "2026-07-17"),
        ("from 5.12 until a few days before today", "2026-05-12", "2026-07-11"),
        ("from 5.12 until seven business days later", "2026-05-12", "2026-07-23"),
        ("from 5.05 to 3 business days from today", "2026-05-05", "2026-07-17"),
        ("from 12.5 until a few days before Christmas", "2026-12-05", "2026-12-22"),
        ("from 12.5 until a few days before December 25", "2026-12-05", "2026-12-22"),
        ("12.6 to two business days before Christmas", "2026-12-06", "2026-12-23"),
        ("12.5 to two business days before Christmas", "2026-12-05", "2026-12-23"),
        ("from 12.5 until two business days before Christmas", "2026-12-05", "2026-12-23"),
        ("from 10.5 until a few days before Thanksgiving", "2026-10-05", "2026-11-23"),
        ("5.12 to a few days ago", "2026-05-12", "2026-07-11"),
        ("from 1.5 to 3 business days ago", "2026-01-05", "2026-07-09"),
        ("5.12 until several days ago", "2026-05-12", "2026-07-11"),
        ("5.12 until seven business days ago", "2026-05-12", "2026-07-03"),
        ("from 5.12 until seven business days ago", "2026-05-12", "2026-07-03"),
        ("between 5.12 and 10 business days ago", "2026-05-12", "2026-06-30"),
        ("from 5.12 until two business days ago", "2026-05-12", "2026-07-10"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, reference);
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap_or_else(|| panic!("{text}"));
        let row = rows.get(i);
        assert_eq!(&text[span.range()], text);
        let seconds = |s| DateTime::parse(&format!("{s}T00:00")).map(DateTime::local_seconds);
        assert_eq!((row.start, row.end), (seconds(start), seconds(end)), "{text}");
        assert!(spans.next().is_none(), "{text}");
    }
}

#[test]
fn a_vague_count_does_not_depend_on_its_position_in_a_sentence() {
    let annotator = TimeAnnotator::english();
    for (text, expected, start) in [
        ("5.12 to a few days ago", "5.12 to a few days ago", "2026-05-12"),
        ("Down 5.12 to a few days ago", "5.12 to a few days ago", "2026-05-12"),
        ("between 1.5 and 3 business days later", "3 business days later", "2026-07-17"),
        ("between 1.25 and 3 working days later", "3 working days later", "2026-07-17"),
        ("1.5 to several business days later", "several business days later", "2026-07-17"),
        ("1.5 to several business days ago", "several business days ago", "2026-07-09"),
        ("1.5 to a few working days ago", "a few working days ago", "2026-07-09"),
        ("between 1.5 and 3 business days from now", "3 business days from now", "2026-07-17"),
        ("1.5 to several business days after tomorrow", "several business days after tomorrow", "2026-07-20"),
        ("1.5 - several days ago", "several days ago", "2026-07-11"),
        ("That was fast. 1.5 - several days ago", "several days ago", "2026-07-11"),
        ("1.5 to several business days from today", "several business days from today", "2026-07-17"),
        ("Delivery takes 1.5 to several business days from today.", "several business days from today", "2026-07-17"),
        ("between 1.5 and a few business days from today", "few business days from today", "2026-07-17"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!(&text[span.range()], expected, "{text}");
        assert_eq!(rows.get(i).start, DateTime::parse(&format!("{start}T00:00")).map(DateTime::local_seconds));
        assert!(spans.next().is_none(), "{text}");
    }
}

#[test]
fn count_connectors_and_shift_directions_share_the_same_decimal_guard() {
    let annotator = TimeAnnotator::english();
    for connector in ["to", "until", "through", "thru", "till", "til"] {
        for (prefix, tail, date) in [
            ("", "3 business days from today", "2026-07-17"),
            ("from ", "3 working days after today", "2026-07-17"),
            ("", "several business days after today", "2026-07-17"),
            ("", "several working days before today", "2026-07-09"),
            ("", "3 business days ago", "2026-07-09"),
        ] {
            let text = format!("{prefix}1.5 {connector} {tail}");
            let rows = annotator.find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
            // As with fractional months, "until", "till" and "til" can
            // independently introduce an upper bound on the move.
            let upper = matches!(connector, "until" | "till" | "til");
            let surface = if upper { format!("{connector} {tail}") } else { tail.to_owned() };
            let at = DateTime::parse(&format!("{date}T00:00")).map(DateTime::local_seconds);
            let (start, end) = if upper { (None, at) } else { (at, None) };
            let actual: Vec<_> = rows
                .spans
                .iter()
                .map(|(i, s)| {
                    let row = rows.get(i);
                    (&text[s.range()], row.timex, row.start, row.end)
                })
                .collect();
            assert_eq!(actual, [(surface.as_str(), date, start, end)], "{text}");
        }
    }
}

#[test]
fn a_start_bound_survives_an_unresolved_end_event() {
    let annotator = TimeAnnotator::english();
    for start in ["starting", "starting from", "starting on", "starting from on", "beginning", "beginning on", "since"]
    {
        let date = format!("{start} 2.5");
        let text = format!("Applications open {date} until three business days before the deadline.");
        let rows = annotator.find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let (i, span) = rows.spans.iter().next().unwrap_or_else(|| panic!("{text}"));
        assert_eq!(&text[span.range()], date, "{text}");
        assert_eq!(rows.get(i).start, DateTime::parse("2027-02-05T00:00").map(DateTime::local_seconds));
        assert_eq!(rows.get(i).end, None);
    }
}
