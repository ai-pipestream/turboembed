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
        // Across a leap day and a new year.
        ("3 business days after today", "2028-02-25T00:00", "2028-03-01"),
        ("2 business days before today", "2029-01-01T00:00", "2028-12-28"),
    ] {
        let expected = [(text, TimeKind::Date, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(&annotator, text, reference), expected, "{text} at {reference}");
    }
}

/// A window of business days holds that many working days and ends the
/// day after the last of them, whichever day it opens on.
#[test]
fn business_day_windows_hold_their_working_days() {
    let english = TimeAnnotator::english();
    let dutch = TimeAnnotator::dutch();
    // 2026-07-15 is a Wednesday, 2026-07-17 a Friday, 2026-07-18 a Saturday.
    for (annotator, text, reference, expected) in [
        (&english, "next 3 business days", "2026-07-17T00:00", "(2026-07-20,2026-07-23,P3BD)"),
        (&english, "next 3 business days", "2026-07-18T00:00", "(2026-07-20,2026-07-23,P3BD)"),
        (&english, "previous 3 business days", "2026-07-19T00:00", "(2026-07-15,2026-07-19,P3BD)"),
        (&english, "within 3 business days", "2026-07-15T00:00", "(2026-07-15,2026-07-18,P3BD)"),
        (&english, "within 3 business days", "2026-07-17T00:00", "(2026-07-17,2026-07-22,P3BD)"),
        (&english, "within 3 business days", "2026-07-18T00:00", "(2026-07-18,2026-07-23,P3BD)"),
        (&dutch, "binnen 3 werkdagen", "2026-07-18T00:00", "(2026-07-18,2026-07-23,P3BD)"),
        (&english, "5 business days starting July 20", "2026-07-17T00:00", "(2026-07-20,2026-07-25,P5BD)"),
        (&english, "4 business days starting July 22", "2026-07-17T00:00", "(2026-07-22,2026-07-28,P4BD)"),
        (&english, "3 business days starting July 18", "2026-07-17T00:00", "(2026-07-18,2026-07-23,P3BD)"),
    ] {
        let expected = [(text, TimeKind::DateRange, TimeGrain::Day, expected.to_string())];
        assert_eq!(mentions(annotator, text, reference), expected, "{text} at {reference}");
    }
    // A part of a working day makes no window, and less than one makes no
    // next range.
    for text in [
        "within 1.5 business days",
        "1.5 business days starting July 20",
        "next 0.5 business days",
        "next 1.5 business days",
        "past 1.5 business days",
    ] {
        assert_eq!(mentions(&english, text, "2026-07-15T00:00"), [], "{text}");
    }
}

#[test]
fn business_day_windows_can_start_at_the_minimum_date() {
    let start = DateTime::midnight(Date::MIN);
    let end = DateTime::midnight(Date::MIN.plus_days(1).unwrap());
    let english = TimeAnnotator::english();
    for text in ["within 1 business day", "1 business day starting today"] {
        let rows = english.find(text, ViewId::SOURCE, Some(start));
        let mentions: Vec<_> = rows
            .spans
            .iter()
            .map(|(i, span)| {
                let row = rows.get(i);
                (&text[span.range()], row.kind, row.start, row.end)
            })
            .collect();
        assert_eq!(mentions, [(text, TimeKind::DateRange, Some(start.local_seconds()), Some(end.local_seconds()))]);
    }
}
