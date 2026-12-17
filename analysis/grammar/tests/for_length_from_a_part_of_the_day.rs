//! A length starting at a part of a day runs from the start of that
//! part and reports the grain of its finest unit, as a length starting
//! from a day does. A part with no date takes only a length that ends
//! within 24 hours.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

/// Each mention of `text` as its kind, grain, TIMEX3 value and surface.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(TimeKind, TimeGrain, String, String)> {
    let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    rows.spans
        .iter()
        .map(|(i, span)| {
            let row = rows.get(i);
            (row.kind, row.grain, row.timex.to_string(), text[span.range()].to_owned())
        })
        .collect()
}

#[test]
fn a_length_from_a_part_reports_the_grain_of_its_finest_unit() {
    use TimeGrain::{Hour, Minute, Second};
    use TimeKind::{DateTimeRange, TimeRange};
    let english = TimeAnnotator::english();
    for (text, kind, grain, timex) in [
        ("2 hours starting tomorrow morning", DateTimeRange, Hour, "(2026-07-15T08,2026-07-15T10:00:00,PT2H)"),
        ("30 minutes starting tomorrow morning", DateTimeRange, Minute, "(2026-07-15T08:00,2026-07-15T08:30:00,PT30M)"),
        (
            "90 seconds starting tomorrow morning",
            DateTimeRange,
            Second,
            "(2026-07-15T08:00:00,2026-07-15T08:01:30,PT1M30S)",
        ),
        ("30 minutes starting tonight", DateTimeRange, Minute, "(2026-07-14T20:00,2026-07-14T20:30:00,PT30M)"),
        (
            "2 hours and 30 minutes starting tomorrow morning",
            DateTimeRange,
            Minute,
            "(2026-07-15T08:00,2026-07-15T10:30:00,PT2H30M)",
        ),
        ("3 days starting tomorrow morning", DateTimeRange, Hour, "(2026-07-15T08:00:00,2026-07-18T08:00:00,P3D)"),
        ("2 hours starting in the morning", TimeRange, Hour, "(T08,T10:00:00,PT2H)"),
        ("30 minutes starting in the morning", TimeRange, Minute, "(T08:00,T08:30:00,PT30M)"),
        ("10 hours starting in the evening", TimeRange, Hour, "(T16,T02:00:00,PT10H)"),
    ] {
        assert_eq!(mentions(&english, text), [(kind, grain, timex.to_owned(), text.to_owned())], "{text}");
    }
}

/// `2 days starting in the morning` was one span from 08:00 to 08:00.
/// A part with no date has no day to count whole days or 24 hours from,
/// so the length and the part stay two mentions.
#[test]
fn a_part_with_no_date_takes_no_length_of_a_day_or_more() {
    use TimeGrain::{Day, Hour, Month, PartOfDay, Week};
    let english = TimeAnnotator::english();
    for (text, length, grain, duration, part) in [
        ("2 days starting in the morning", "2 days", Day, "P2D", "TMO"),
        ("3 days starting morning", "3 days", Day, "P3D", "TMO"),
        ("2 weeks starting in the morning", "2 weeks", Week, "P2W", "TMO"),
        ("2 days starting in the evening", "2 days", Day, "P2D", "TEV"),
        ("1 month starting in the morning", "1 month", Month, "P1M", "TMO"),
        ("24 hours starting in the morning", "24 hours", Hour, "PT24H", "TMO"),
        ("48 hours starting in the morning", "48 hours", Hour, "PT48H", "TMO"),
        ("1 day and 2 hours starting in the morning", "1 day and 2 hours", Hour, "P1DT2H", "TMO"),
    ] {
        let bound = &text[length.len() + 1..];
        let want = [
            (TimeKind::Duration, grain, duration.to_owned(), length.to_owned()),
            (TimeKind::TimeRange, PartOfDay, part.to_owned(), bound.to_owned()),
        ];
        assert_eq!(mentions(&english, text), want, "{text}");
    }
}

/// A meal joins no day, a holiday or a longer period takes no part of
/// the day, and no length starts from a part graded by `early` or `late`,
/// so a head before a length from that point binds the point, negation
/// and all, and the meal or the part is a mention of its own or no
/// mention at all.
#[test]
fn a_head_binds_its_day_when_the_part_after_it_does_not_join_the_day() {
    let english = TimeAnnotator::english();
    for (text, want) in [
        (
            "at least 2 hours starting tomorrow lunch",
            vec![("at least 2 hours starting tomorrow", "2026-07-15T02:00:00")],
        ),
        ("more than 2 days starting tomorrow lunch", vec![("more than 2 days starting tomorrow", "2026-07-17")]),
        (
            "more than 2 hours starting tomorrow breakfast",
            vec![("more than 2 hours starting tomorrow", "2026-07-15T02:00:00")],
        ),
        (
            "no less than 2 hours starting christmas morning",
            vec![("no less than 2 hours starting christmas", "2026-12-25T02:00:00"), ("morning", "TMO")],
        ),
        (
            "less than 3 days starting christmas morning",
            vec![("less than 3 days starting christmas", "(2026-12-25,2026-12-28,P3D)"), ("morning", "TMO")],
        ),
        (
            "more than 2 hours starting next easter morning",
            vec![("more than 2 hours starting next easter", "2027-03-28T02:00:00"), ("morning", "TMO")],
        ),
        (
            "more than 2 days starting next week morning",
            vec![("more than 2 days starting next week", "2026-07-22"), ("morning", "TMO")],
        ),
        (
            "at least 2 hours starting tomorrow early morning",
            vec![("at least 2 hours starting tomorrow", "2026-07-15T02:00:00"), ("early morning", "TMO")],
        ),
        (
            "less than 3 days starting july 20 early morning",
            vec![("less than 3 days starting july 20", "(2026-07-20,2026-07-23,P3D)"), ("early morning", "TMO")],
        ),
        (
            "at least 2 hours starting next month evening",
            vec![("at least 2 hours starting next month", "2026-08-01T02:00:00"), ("evening", "TEV")],
        ),
    ] {
        let got: Vec<_> = mentions(&english, text).into_iter().map(|(_, _, timex, surface)| (surface, timex)).collect();
        let want: Vec<_> = want.into_iter().map(|(s, t)| (s.to_owned(), t.to_owned())).collect();
        assert_eq!(got, want, "{text}");
    }
}
