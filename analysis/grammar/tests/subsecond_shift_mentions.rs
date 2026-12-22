//! The grammar moves no instant by a length that comes to no whole
//! number of seconds (#4493): `0.5 seconds ago` forms no mention at
//! all, rather than a point truncated toward the reference time.
//! Whole-second twins keep their exact starts.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00:00").unwrap()
}

/// Each mention of `text` as (surface, start epoch seconds).
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(ix, span)| (text[span.range()].to_string(), rows.get(ix).start)).collect()
}

#[test]
fn a_subsecond_shift_forms_no_mention() {
    let cases: &[(&TimeAnnotator, &str, &str)] = &[
        (&TimeAnnotator::english(), "0.5 seconds ago", "0.5 seconds"),
        (&TimeAnnotator::english(), "1.5 seconds ago", "1.5 seconds"),
        (&TimeAnnotator::english(), "2.5 seconds ago", "2.5 seconds"),
        (&TimeAnnotator::english(), "0.5 second ago", "0.5 second"),
        (&TimeAnnotator::english(), "in 0.5 seconds", "0.5 seconds"),
        (&TimeAnnotator::english(), "0.5 seconds from now", "0.5 seconds"),
        (&TimeAnnotator::english(), "less than 0.5 seconds ago", "0.5 seconds"),
        (&TimeAnnotator::english(), "more than 1.5 seconds ago", "1.5 seconds"),
        (&TimeAnnotator::english(), "1 minute and 0.5 seconds ago", "0.5 seconds"),
        (&TimeAnnotator::spanish(), "hace 0,5 segundos", "0,5 segundos"),
        (&TimeAnnotator::spanish(), "hace 1,5 segundos", "1,5 segundos"),
        (&TimeAnnotator::spanish(), "en 0,5 segundos", "0,5 segundos"),
        (&TimeAnnotator::dutch(), "0,5 seconde geleden", "0,5 seconde"),
        (&TimeAnnotator::dutch(), "1,5 seconden geleden", "1,5 seconden"),
        (&TimeAnnotator::dutch(), "over 0,5 seconden", "0,5 seconden"),
    ];
    let failures: Vec<String> = cases
        .iter()
        .filter_map(|(annotator, text, length)| {
            let got = mentions(annotator, text);
            got.iter()
                .any(|(surface, start)| surface.contains(length) && start.is_some())
                .then(|| format!("{text:?}: subsecond shift moved an instant in {got:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn whole_second_twins_keep_their_exact_starts() {
    let now = reference().local_seconds();
    let cases: &[(&TimeAnnotator, &str, i64)] = &[
        (&TimeAnnotator::english(), "2 seconds ago", now - 2),
        (&TimeAnnotator::english(), "in 2 seconds", now + 2),
        (&TimeAnnotator::english(), "2 seconds from now", now + 2),
        (&TimeAnnotator::english(), "0.5 minutes ago", now - 30),
        (&TimeAnnotator::english(), "1.5 minutes ago", now - 90),
        (&TimeAnnotator::spanish(), "hace 2 segundos", now - 2),
        (&TimeAnnotator::dutch(), "2 seconden geleden", now - 2),
    ];
    for (annotator, text, start) in cases {
        assert_eq!(mentions(annotator, text), vec![(text.to_string(), Some(*start))], "{text}");
    }
}
