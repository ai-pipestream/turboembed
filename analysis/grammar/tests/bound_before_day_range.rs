//! A relation word or sign bound whose point is a comma-joined `time,
//! date` before a genuine day range keeps the range whole: the bound
//! keeps only its time of day (`after 3pm, july 1 to july 5` is `after
//! 3pm` plus `july 1 to july 5`, not `after 3pm, july 1` plus `july 5`
//! alone) (#4736). A comma-joined date-time with no range after it keeps
//! its date, and a bare sign before the range is untouched.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, String, Option<i64>, Option<i64>);

/// Each row's surface, modifier and bounds, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<Row> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
        })
        .collect()
}

/// The bound alone and the whole range, as each reads on its own.
fn bound_then_range(annotator: &TimeAnnotator, bound: &str, range: &str) -> Vec<Row> {
    let mut expected = rows(annotator, bound);
    expected.extend(rows(annotator, range));
    expected
}

#[test]
fn a_relation_bound_keeps_the_whole_range() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        for (text, bound) in [
            ("after 3pm, july 1 to july 5", "after 3pm"),
            ("since 3pm, july 1 to july 5", "since 3pm"),
            ("before 3pm, july 1 to july 5", "before 3pm"),
        ] {
            assert_eq!(rows(&annotator, text), bound_then_range(&annotator, bound, "july 1 to july 5"), "{text}");
        }
    }
}

#[test]
fn a_bare_sign_before_the_range_keeps_it() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let text = "> 3pm, july 1 to july 5";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "> 3pm", "july 1 to july 5"), "{text}");
    }
}

#[test]
fn a_comma_joined_date_time_without_a_range_keeps_its_date() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let alone = rows(&annotator, "after 3pm, july 1");
        assert_eq!(alone.len(), 1);
        assert_eq!(alone[0].0, "after 3pm, july 1");
        assert_eq!(alone[0].1, "after");
        let since = rows(&annotator, "since 3pm, july 1");
        assert_eq!(since.len(), 1);
        assert_eq!(since[0].0, "since 3pm, july 1");
        assert_eq!(since[0].1, "since");
    }
}

#[test]
fn an_unbound_time_before_the_range_is_untouched() {
    for annotator in [TimeAnnotator::english(), TimeAnnotator::english_for_queries()] {
        let text = "3pm, july 1 to july 5";
        assert_eq!(rows(&annotator, text), bound_then_range(&annotator, "3pm", "july 1 to july 5"), "{text}");
    }
}
