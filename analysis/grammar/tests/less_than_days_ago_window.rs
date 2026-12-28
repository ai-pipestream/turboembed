//! The grammar's own window for `less than 2 days ago` (#4491) runs
//! from the instant two days back to the reference instant, as the
//! fractional form's does, not from the moved day to the end of the
//! reference day.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00:00").unwrap()
}

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each mention of `text` as (surface, start, end) in epoch seconds.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let m = rows.get(ix);
            (text[span.range()].to_string(), m.start, m.end)
        })
        .collect()
}

#[test]
fn the_whole_day_window_ends_at_the_reference_instant() {
    let cases: &[(&TimeAnnotator, &str, &str)] = &[
        (&TimeAnnotator::english(), "less than 2 days ago", "2026-07-12T00:00:00"),
        (&TimeAnnotator::english(), "less than 1 day ago", "2026-07-13T00:00:00"),
        (&TimeAnnotator::english(), "less than 3 days ago", "2026-07-11T00:00:00"),
        (&TimeAnnotator::english(), "less than 2 weeks ago", "2026-06-30T00:00:00"),
        (&TimeAnnotator::english(), "less than 1.5 days ago", "2026-07-12T12:00:00"),
        (&TimeAnnotator::english(), "less than 3 hours ago", "2026-07-13T21:00:00"),
        (&TimeAnnotator::spanish(), "hace menos de 2 días", "2026-07-12T00:00:00"),
        (&TimeAnnotator::dutch(), "minder dan 2 dagen geleden", "2026-07-12T00:00:00"),
    ];
    let now = Some(reference().local_seconds());
    for (annotator, text, start) in cases {
        assert_eq!(mentions(annotator, text), vec![(text.to_string(), Some(at(start)), now)], "{text}");
    }
}

#[test]
fn the_future_window_keeps_its_bounds() {
    let english = TimeAnnotator::english();
    assert_eq!(
        mentions(&english, "in less than 2 days"),
        vec![("in less than 2 days".to_string(), Some(at("2026-07-14T00:00:00")), Some(at("2026-07-16T00:00:00")))]
    );
}

/// At a reference instant inside the day both strict windows are cut
/// at that instant, as the fractional forms' are: the past one ends
/// there and the future one starts there, not at the first instant of
/// the reference day, which would take the hours already gone into
/// `in less than 2 days`. The far bound stays the first instant of
/// the day the move lands on.
#[test]
fn both_strict_windows_are_cut_at_a_reference_inside_the_day() {
    let reference = DateTime::parse("2026-07-14T15:00:00").unwrap();
    let now = Some(reference.local_seconds());
    let cases: &[(&TimeAnnotator, &str, Option<i64>, Option<i64>)] = &[
        (&TimeAnnotator::english(), "less than 2 days ago", Some(at("2026-07-12T00:00:00")), now),
        (&TimeAnnotator::english(), "less than 1.5 days ago", Some(at("2026-07-12T12:00:00")), now),
        (&TimeAnnotator::english(), "in less than 2 days", now, Some(at("2026-07-16T00:00:00"))),
        (&TimeAnnotator::english(), "less than 2 days from now", now, Some(at("2026-07-16T00:00:00"))),
        (&TimeAnnotator::english(), "in less than 1 day", now, Some(at("2026-07-15T00:00:00"))),
        (&TimeAnnotator::english(), "in less than 1.5 days", now, Some(at("2026-07-15T12:00:00"))),
        (&TimeAnnotator::spanish(), "en menos de 2 días", now, Some(at("2026-07-16T00:00:00"))),
    ];
    for (annotator, text, start, end) in cases {
        let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
        assert_eq!(rows.check(), Ok(()), "{text}");
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = rows.get(ix);
                (text[span.range()].to_string(), m.start, m.end)
            })
            .collect();
        assert_eq!(got, vec![(text.to_string(), *start, *end)], "{text}");
    }
}
