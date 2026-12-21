//! A day range whose one bound is moved by a fraction of a day
//! (#4555) resolves to the end of the hour the move lands in, in
//! English, Spanish and Dutch. A fraction that is no whole number
//! of hours resolves no range and the bounds keep their own mentions.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each mention of `text` as (surface, start, end) in epoch seconds,
/// read on 2026-07-14.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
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
fn a_fractional_day_bound_resolves_the_range() {
    let cases: &[(&TimeAnnotator, &str, &str, &str)] = &[
        (
            &TimeAnnotator::english(),
            "between Monday and 1.5 days after today",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::english(),
            "from Monday to 1.5 days after today",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::spanish(),
            "entre el lunes y 1,5 días después de hoy",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
        (
            &TimeAnnotator::dutch(),
            "tussen maandag en 1,5 dagen na vandaag",
            "2026-07-13T00:00:00",
            "2026-07-15T13:00:00",
        ),
    ];
    for (annotator, text, start, end) in cases {
        assert_eq!(mentions(annotator, text), vec![(text.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

#[test]
fn an_unresolvable_bound_keeps_both_mentions() {
    let english = TimeAnnotator::english();
    for text in ["between Monday and 1.1 days after today", "between Monday and 36 hours after today"] {
        let got = mentions(&english, text);
        assert_eq!(got.len(), 2, "{text}: {got:?}");
        assert!(got.iter().all(|(surface, ..)| surface != text), "{text}: read as one range");
    }
    // The whole-day twin still reads its day range.
    assert_eq!(
        mentions(&english, "between Monday and 2 days after today"),
        vec![(
            "between Monday and 2 days after today".to_string(),
            Some(at("2026-07-13T00:00:00")),
            Some(at("2026-07-16T00:00:00"))
        )]
    );
}
