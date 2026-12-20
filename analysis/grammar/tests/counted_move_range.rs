//! A counted move from a yearless named date reads from the day the
//! lower count moves to to the end of the day the upper count moves to,
//! with the named date at its own upcoming occurrence, the one the
//! single move reads: `3 to 5 days after december 30` runs from
//! 2027-01-02, not a year early. Reference date 2026-07-14.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeGrain, TimeKind};
use turbo_grammar::TimeAnnotator;

fn seconds(text: &str) -> Option<i64> {
    DateTime::parse(text).map(DateTime::local_seconds)
}

#[test]
fn a_counted_move_from_a_yearless_named_date_uses_its_own_occurrence() {
    for (annotator, text, timex, start, end) in [
        (
            TimeAnnotator::english(),
            "3 to 5 days after december 30",
            "(2027-01-02,2027-01-04,P2D)",
            "2027-01-02T00:00",
            "2027-01-04T00:00",
        ),
        (
            TimeAnnotator::english(),
            "3 to 5 days from december 30",
            "(2027-01-02,2027-01-04,P2D)",
            "2027-01-02T00:00",
            "2027-01-04T00:00",
        ),
        (
            TimeAnnotator::english(),
            "3 to 5 days after january 10",
            "(2027-01-13,2027-01-15,P2D)",
            "2027-01-13T00:00",
            "2027-01-15T00:00",
        ),
        (
            TimeAnnotator::english(),
            "3 to 5 days after july 10",
            "(2027-07-13,2027-07-15,P2D)",
            "2027-07-13T00:00",
            "2027-07-15T00:00",
        ),
        (
            TimeAnnotator::spanish(),
            "de 3 a 5 días después del 30 de diciembre",
            "(2027-01-02,2027-01-04,P2D)",
            "2027-01-02T00:00",
            "2027-01-04T00:00",
        ),
        (
            TimeAnnotator::spanish(),
            "de 3 a 5 días después del 10 de enero",
            "(2027-01-13,2027-01-15,P2D)",
            "2027-01-13T00:00",
            "2027-01-15T00:00",
        ),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mut spans = rows.spans.iter();
        let (i, span) = spans.next().unwrap();
        assert!(spans.next().is_none(), "{text}");
        let row = rows.get(i);
        assert_eq!(&text[span.range()], text);
        assert_eq!(
            (row.kind, row.grain, row.timex.to_string(), row.start, row.end),
            (TimeKind::DateRange, TimeGrain::Day, timex.to_owned(), seconds(start), seconds(end)),
            "{text}",
        );
    }
}

#[test]
fn a_slash_date_and_a_moved_day_can_bound_a_range() {
    let annotator = TimeAnnotator::english_for_queries();
    for (text, timex) in [
        ("between 7/14 and 3 months from today", "(XXXX-07-14,2026-10-14,P92D)"),
        ("between 7/14 and 3 months after today", "(XXXX-07-14,2026-10-14,P92D)"),
        ("between 7/14 and 3 days from today", "(2026-07-14T12:00:00,2026-07-18T00:00:00,PT84H)"),
        ("between 7/14 and 3 weeks from today", "(2026-07-17T12:00:00,2026-08-05T00:00:00,PT444H)"),
        ("between 7/14 and 3 decades from today", "(2031-07-14,2056-07-14,P9132D)"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        let mentions = rows.spans.iter().map(|(i, span)| (&text[span.range()], rows.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(mentions, [(text, timex)], "{text}");
    }
}
