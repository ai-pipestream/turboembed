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
