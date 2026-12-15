//! A length from a year period starts on its first day: `2 weeks
//! starting the year` and `2 weeks starting year to date` run from
//! January 1. The document reading of `year to date` keeps its
//! reference-day end; the query reading takes that day in.
//! Reference: Tuesday 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, Option<i64>, Option<i64>);

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00:00").unwrap()
}

/// Each mention's surface and bounds, read on `reference`.
fn rows(annotator: &TimeAnnotator, text: &str, reference: Option<DateTime>) -> Vec<Row> {
    let rows = annotator.find(text, ViewId::SOURCE, reference);
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.start, r.end)
        })
        .collect()
}

#[test]
fn a_length_from_a_year_period_starts_on_january_first() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    for annotator in [&en, &query] {
        for text in ["2 weeks starting the year", "2 weeks starting year to date"] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(text.to_string(), day("2026-01-01"), day("2026-01-15"))],
                "{text}"
            );
        }
    }
}

#[test]
fn year_to_date_keeps_its_end_day_in_documents_and_takes_it_in_queries() {
    let plain = TimeAnnotator::english();
    assert_eq!(
        rows(&plain, "year to date", Some(reference())),
        vec![("year to date".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    assert_eq!(
        rows(&plain, "the year to date", Some(reference())),
        vec![("year to date".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    let inclusive = TimeAnnotator::english_for_queries().with_inclusive_end_day();
    assert_eq!(
        rows(&inclusive, "year to date", Some(reference())),
        vec![("year to date".to_string(), day("2026-01-01"), day("2026-07-15"))],
    );
}

/// A word that picks another year keeps its year: `last year to date`
/// is last year and no year to date, and so is `last fiscal year to
/// date`. The bound `to date` then reads alone, as after any period.
#[test]
fn a_relative_year_before_to_date_keeps_its_year() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    let to_date = || ("to date".to_string(), None, day("2026-07-14"));
    for annotator in [&en, &query] {
        for (text, year, start, end) in [
            ("last year to date", "last year", "2025-01-01", "2026-01-01"),
            ("prior year to date", "prior year", "2025-01-01", "2026-01-01"),
            ("previous year to date", "previous year", "2025-01-01", "2026-01-01"),
            ("past year to date", "past year", "2025-01-01", "2026-01-01"),
            ("next year to date", "next year", "2027-01-01", "2028-01-01"),
            ("coming year to date", "coming year", "2027-01-01", "2028-01-01"),
        ] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(year.to_string(), day(start), day(end)), to_date()],
                "{text}"
            );
        }
        for (text, year) in
            [("last fiscal year to date", "last fiscal year"), ("next school year to date", "next school year")]
        {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(year.to_string(), None, None), to_date()],
                "{text}"
            );
        }
        // The reference year's own forms are the year to date, and so is
        // the phrase after another sentence's year.
        let year_to_date = |surface: &str| (surface.to_string(), day("2026-01-01"), day("2026-07-14"));
        for text in ["this year to date", "current year to date", "fiscal year to date"] {
            assert_eq!(rows(annotator, text, Some(reference())), vec![year_to_date("year to date")], "{text}");
        }
        assert_eq!(
            rows(annotator, "Sales fell last year. Year to date they are up.", Some(reference())),
            vec![("last year".to_string(), day("2025-01-01"), day("2026-01-01")), year_to_date("Year to date")],
        );
        // Another period between the two is no kind of year.
        assert_eq!(
            rows(annotator, "last week year to date", Some(reference())),
            vec![("last week".to_string(), day("2026-07-06"), day("2026-07-13")), year_to_date("year to date")],
        );
    }
}
