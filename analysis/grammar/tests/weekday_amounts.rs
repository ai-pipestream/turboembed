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
