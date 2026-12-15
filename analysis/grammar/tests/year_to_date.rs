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
