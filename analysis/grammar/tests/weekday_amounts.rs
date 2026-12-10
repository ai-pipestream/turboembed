use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn mentions<'a>(
    annotator: &TimeAnnotator,
    text: &'a str,
    reference: &str,
) -> Vec<(&'a str, TimeKind, TimeGrain, String)> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse(reference));
    rows.spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (&text[span.range()], row.kind, row.grain, row.timex.to_string())
        })
        .collect()
}

/// Steps one calendar day at a time from `from`, counting only Monday to
/// Friday and excluding `from`, `n` of them in `step`'s direction.
fn working_day(from: Date, n: i64, step: i64) -> Date {
    let mut date = from;
    let mut left = n;
    while left > 0 {
        date = date.plus_days(step).unwrap();
        if date.day_of_week() <= 5 {
            left -= 1;
        }
    }
    date
}

fn reference(date: Date) -> String {
    format!("{date}T00:00")
}

#[test]
fn weekday_shifts_skip_weekends() {
    let annotator = TimeAnnotator::english();
    // 2026-07-13 is a Monday; the week holds each day of the week.
    let monday = Date::new(2026, 7, 13).unwrap();
    for offset in 0..7 {
        let from = monday.plus_days(offset).unwrap();
        for n in 1..=10 {
            for (word, step) in [("after", 1), ("before", -1)] {
                let text = format!("{n} weekdays {word} today");
                let expected = working_day(from, n, step).to_string();
                assert_eq!(
                    mentions(&annotator, &text, &reference(from)),
                    [(text.as_str(), TimeKind::Date, TimeGrain::Day, expected)],
                    "{text} at {from}"
                );
            }
        }
    }
    // Spelled counts and calendar days keep their own readings.
    for (text, expected) in [
        ("two weekdays after today", "2026-07-21"),
        ("three weekdays from today", "2026-07-22"),
        ("two weekdays before today", "2026-07-15"),
        ("2 days after today", "2026-07-19"),
    ] {
        let expected = [(text, TimeKind::Date, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), expected, "{text}");
    }
}

#[test]
fn weekday_ranges_hold_working_days() {
    let annotator = TimeAnnotator::english();
    let monday = Date::new(2026, 7, 13).unwrap();
    for offset in 0..7 {
        let from = monday.plus_days(offset).unwrap();
        for n in 1..=7 {
            let first = working_day(from, 1, 1);
            let last = working_day(from, n, 1);
            let text = format!("next {n} weekdays");
            let expected = format!("({first},{},P{n}WD)", last.plus_days(1).unwrap());
            assert_eq!(
                mentions(&annotator, &text, &reference(from)),
                [(text.as_str(), TimeKind::DateRange, TimeGrain::Day, expected)],
                "{text} at {from}"
            );
            let earliest = working_day(from, n, -1);
            let text = format!("past {n} weekdays");
            let expected = format!("({earliest},{from},P{n}WD)");
            assert_eq!(
                mentions(&annotator, &text, &reference(from)),
                [(text.as_str(), TimeKind::DateRange, TimeGrain::Day, expected)],
                "{text} at {from}"
            );
        }
    }
    // Windows count their first day when it is a weekday, as business-day
    // windows do, and end the day after the last working day.
    for (text, at, expected) in [
        ("the next 3 weekdays", "2026-07-17T00:00", "(2026-07-20,2026-07-23,P3WD)"),
        ("within 3 weekdays", "2026-07-15T00:00", "(2026-07-15,2026-07-18,P3WD)"),
        ("within 3 weekdays", "2026-07-17T00:00", "(2026-07-17,2026-07-22,P3WD)"),
        ("within three weekdays", "2026-07-18T00:00", "(2026-07-18,2026-07-23,P3WD)"),
        ("3 weekdays starting July 18", "2026-07-17T00:00", "(2026-07-18,2026-07-23,P3WD)"),
        ("5 weekdays starting July 20", "2026-07-17T00:00", "(2026-07-20,2026-07-25,P5WD)"),
    ] {
        let span = text.strip_prefix("the ").unwrap_or(text);
        let expected = [(span, TimeKind::DateRange, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, at), expected, "{text} at {at}");
    }
}

#[test]
fn weekday_amounts_keep_whole_count_and_set_readings() {
    let annotator = TimeAnnotator::english();
    // A part of a weekday is a bare duration; it shifts no point and opens
    // no range, as a part of a business day does not.
    assert_eq!(
        mentions(&annotator, "1.5 weekdays", "2026-07-17T00:00"),
        [("1.5 weekdays", TimeKind::Duration, TimeGrain::Day, "P1.5WD".to_string())]
    );
    for text in [
        "1.5 weekdays after today",
        "next 1.5 weekdays",
        "past 1.5 weekdays",
        "within 1.5 weekdays",
        "1.5 weekdays starting July 20",
        // Weekday counts do not mix with clock units in relative ranges,
        // as business-day counts do not.
        "next 2 weekdays and 1 hour",
        "within 2 weekdays and 1 hour",
    ] {
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), [], "{text}");
    }
    // Sets name the days of the working week themselves and do not count.
    for (text, expected) in [("every weekday", "P1WD"), ("every two weekdays", "P2WD")] {
        let expected = [(text, TimeKind::Set, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, "2026-07-17T00:00"), expected, "{text}");
    }
}

#[test]
fn weekly_schedules_keep_parts_and_distinguish_calendar_dates() {
    use TimeKind::{Date, Set};
    let en = TimeAnnotator::english();
    let check = |text: &str, expected: &[(&str, TimeKind, &str)]| {
        let text = format!("📆 {text}");
        let rows = en.find(&text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let found: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| {
                let row = rows.get(ix);
                if row.kind == Set {
                    assert_eq!((row.start, row.end), (None, None), "{text}");
                }
                (&text[span.range()], row.kind, row.timex)
            })
            .collect();
        assert_eq!(found, expected, "{text}");
    };
    for (schedule, timex) in [
        ("weekly on Monday morning", "XXXX-WXX-1TMO"),
        ("every Monday morning", "XXXX-WXX-1TMO"),
        ("every Monday evening at 6", "XXXX-WXX-1T18"),
        ("each week on Friday\u{a0}afternoon", "XXXX-WXX-5TAF"),
        ("weekly on Sunday\tnight", "XXXX-WXX-7TNI"),
    ] {
        check(&format!("updated {schedule}"), &[(schedule, Set, timex)]);
    }
    for date in ["Tuesday, March 5", "Tuesday 5 March", "Tuesday, Mar 5"] {
        check(&format!("weekly on {date}"), &[("weekly", Set, "P1W"), (date, Date, "XXXX-03-05")]);
    }
    check(
        "weekly on Tuesday and Thursday",
        &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("Thursday", Set, "XXXX-WXX-4")],
    );
    check(
        "weekly on Tuesday and Thursday, March 5",
        &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("Thursday, March 5", Date, "XXXX-03-05")],
    );
    check("Tuesday and Thursday", &[("Tuesday", Date, "XXXX-WXX-2"), ("Thursday", Date, "XXXX-WXX-4")]);
    check("weekly on Tuesday, March 35", &[("weekly on Tuesday", Set, "XXXX-WXX-2")]);

    for schedule in ["each Monday", "every Monday", "once a week on Monday", "every week on Monday", "weekly on Monday"]
    {
        let first = format!("{schedule} morning");
        check(
            &format!("{first} and Thursday evening and Saturday"),
            &[
                (&first, Set, "XXXX-WXX-1TMO"),
                ("Thursday evening", Set, "XXXX-WXX-4TEV"),
                ("Saturday", Set, "XXXX-WXX-6"),
            ],
        );
    }
    check(
        "every other week on Tuesday and Thursday",
        &[("every other week", Set, "P2W"), ("Tuesday", Date, "XXXX-WXX-2"), ("Thursday", Date, "XXXX-WXX-4")],
    );
    check(
        "weekly on Tuesday and next Thursday",
        &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("next Thursday", Date, "2026-07-23")],
    );
    check(
        "weekly on Tuesday, May 2027",
        &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("May 2027", TimeKind::DateRange, "2027-05")],
    );
    for gap in ["\n", "\r\n", "\u{2028}", " https://example.org/ "] {
        for schedule in ["weekly on Monday", "every Monday"] {
            check(
                &format!("{schedule}{gap}morning"),
                &[(schedule, Set, "XXXX-WXX-1"), ("morning", TimeKind::TimeRange, "TMO")],
            );
        }
        for text in [format!("weekly on Tuesday{gap}and Thursday"), format!("weekly on Tuesday and{gap}Thursday")] {
            check(&text, &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("Thursday", Date, "XXXX-WXX-4")]);
        }
        check(
            &format!("weekly on Tuesday,{gap}March 5 2028"),
            &[("weekly on Tuesday", Set, "XXXX-WXX-2"), ("March 5 2028", Date, "2028-03-05")],
        );
    }
}
