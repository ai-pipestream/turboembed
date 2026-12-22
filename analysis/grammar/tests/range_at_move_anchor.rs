//! A range whose start is the anchor day of a move right before it
//! (`36 hours after today to tomorrow`, #4558) forms no range from
//! that day: the moved point and the end bound keep their own
//! mentions, in English, Spanish and Dutch, for clock lengths and
//! fractions of a day. Plain ranges from the same day still form.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn at(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each mention of `text` as (surface, start) in epoch seconds, read
/// on 2026-07-14.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Option<i64>)> {
    let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(ix, span)| (text[span.range()].to_string(), rows.get(ix).start)).collect()
}

type Case<'a> = (&'a TimeAnnotator, &'a str, &'a [(&'a str, &'a str)]);

#[test]
fn no_range_starts_at_a_moves_anchor() {
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::english(),
            "36 hours after today to tomorrow",
            &[("36 hours after today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "2 hours after today through tomorrow",
            &[("2 hours after today", "2026-07-14T02:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "1.5 days after today to 2 days after today",
            &[("1.5 days after today", "2026-07-15T12:00:00"), ("2 days after today", "2026-07-16T00:00:00")],
        ),
        (
            &TimeAnnotator::spanish(),
            "36 horas después de hoy a mañana",
            &[("36 horas después de hoy", "2026-07-15T12:00:00"), ("mañana", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::dutch(),
            "36 uur na vandaag tot morgen",
            &[("36 uur na vandaag", "2026-07-15T12:00:00"), ("tot morgen", "")],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}

#[test]
fn plain_ranges_still_form() {
    for (annotator, text, start, end) in [
        (&TimeAnnotator::english(), "today to tomorrow", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::english(), "from today to tomorrow", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::spanish(), "hoy a mañana", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
        (&TimeAnnotator::dutch(), "vandaag tot morgen", "2026-07-14T00:00:00", "2026-07-15T00:00:00"),
    ] {
        let rows = annotator.find(text, ViewId::SOURCE, Some(DateTime::parse("2026-07-14T00:00:00").unwrap()));
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = rows.get(ix);
                (text[span.range()].to_string(), m.start, m.end)
            })
            .collect();
        assert_eq!(got, vec![(text.to_string(), Some(at(start)), Some(at(end)))], "{text}");
    }
}

/// Vague amounts and prefixed relations guard the anchor at the
/// document level too. The query trigger inventory omits `few` by
/// design, so these rows live here beside the other document rows.
#[test]
fn vague_and_prefixed_moves_keep_their_mentions() {
    let cases: &[Case<'_>] = &[
        (
            &TimeAnnotator::english(),
            "36 hours from today to tomorrow",
            &[("36 hours from today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "36h after today to tomorrow",
            &[("36h after today", "2026-07-15T12:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "few hours after today to tomorrow",
            &[("few hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "a few hours after today to tomorrow",
            &[("a few hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::english(),
            "several hours after today to tomorrow",
            &[("several hours after today", "2026-07-14T03:00:00"), ("tomorrow", "2026-07-15T00:00:00")],
        ),
        (
            &TimeAnnotator::spanish(),
            "doce horas después de hoy hasta mañana",
            &[("doce horas después de hoy", "2026-07-14T12:00:00"), ("hasta mañana", "")],
        ),
        (
            &TimeAnnotator::spanish(),
            "36 horas a partir de hoy hasta mañana",
            &[("36 horas a partir de hoy", "2026-07-15T12:00:00"), ("hasta mañana", "")],
        ),
        (
            &TimeAnnotator::dutch(),
            "twaalf uur na vandaag tot morgen",
            &[("twaalf uur na vandaag", "2026-07-14T12:00:00"), ("tot morgen", "")],
        ),
    ];
    for (annotator, text, want) in cases {
        let want: Vec<(String, Option<i64>)> =
            want.iter().map(|(s, t)| (s.to_string(), (!t.is_empty()).then(|| at(t)))).collect();
        assert_eq!(mentions(annotator, text), want, "{text}");
    }
}
