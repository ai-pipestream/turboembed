//! Bounds are whole seconds, so an instant moved by a length that comes
//! to no whole number of seconds reads the second that holds it:
//! `0.5 seconds ago` is the second before now, never the window from now
//! that truncating toward the reference time made (#4493).
//! Whole-second twins keep their exact starts.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, Relation};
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
fn a_subsecond_shift_reads_the_second_it_lands_in() {
    let now = reference().local_seconds();
    let (en, es, nl) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    let cases: &[(&TimeAnnotator, &str, i64)] = &[
        (&en, "0.5 seconds ago", now - 1),
        (&en, "1.5 seconds ago", now - 2),
        (&en, "2.5 seconds ago", now - 3),
        (&en, "0.5 second ago", now - 1),
        (&en, "in 0.5 seconds", now),
        (&en, "in 1.5 seconds", now + 1),
        (&en, "0.5 seconds from now", now),
        (&en, "1 minute and 0.5 seconds ago", now - 61),
        (&en, "1.5 seconds after today", now + 1),
        (&en, "1.5 seconds after tomorrow", now + 86_401),
        (&es, "hace 0,5 segundos", now - 1),
        (&es, "hace 1,5 segundos", now - 2),
        (&es, "en 0,5 segundos", now),
        (&nl, "0,5 seconde geleden", now - 1),
        (&nl, "1,5 seconden geleden", now - 2),
        (&nl, "over 0,5 seconden", now),
    ];
    for (annotator, text, start) in cases {
        assert_eq!(mentions(annotator, text), vec![(text.to_string(), Some(*start))], "{text}");
    }
}

/// A clock with no date moves too, within its day: `1.5 seconds after
/// 5pm` is the second from 17:00:01, and its TIMEX keeps the half.
#[test]
fn a_subsecond_move_of_a_clock_reads_the_second_it_lands_in() {
    let (en, es, nl) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    let cases: &[(&TimeAnnotator, &str, i64, &str)] = &[
        (&en, "1.5 secs after 5pm", 61_201, "T17:00:01.5"),
        (&en, "1.5 seconds before 5pm", 61_198, "T16:59:58.5"),
        (&en, "0.5 seconds before midnight", 86_399, "T23:59:59.5"),
        (&en, "one and a half seconds after 17:00", 61_201, "T17:00:01.5"),
        (&en, "1 minute and 0.25 seconds after 5pm", 61_260, "T17:01:00.25"),
        (&es, "1,5 segundos después de las 17:00", 61_201, "T17:00:01.5"),
        (&es, "un segundo y medio antes de las 17:00", 61_198, "T16:59:58.5"),
        (&nl, "1,5 seconde na 17:00", 61_201, "T17:00:01.5"),
        (&nl, "een seconde en een half voor 17:00", 61_198, "T16:59:58.5"),
    ];
    for (annotator, text, start, timex) in cases {
        let rows = annotator.find(text, ViewId::SOURCE, Some(reference()));
        let got: Vec<_> = rows
            .spans
            .iter()
            .map(|(ix, span)| (&text[span.range()], rows.get(ix).start, rows.get(ix).timex.to_string()))
            .collect();
        assert_eq!(got, vec![(*text, Some(*start), timex.to_string())], "{text}");
    }
}

/// A strict upper head reads a window, which has no end inside a second,
/// so it bounds nothing; any other head bounds the second the move lands
/// in, as a written `2026-07-13T23:59:58.5` is bounded.
#[test]
fn a_head_bounds_the_second_or_reads_no_window() {
    let now = reference().local_seconds();
    let en = TimeAnnotator::english();
    for text in ["less than 0.5 seconds ago", "under 1.5 seconds from now", "less than 1.5 secs after 5pm"] {
        let rows = en.find(text, ViewId::SOURCE, Some(reference()));
        assert!(!rows.spans.iter().any(|(_, span)| &text[span.range()] == text), "{text}");
    }
    let rows = en.find("more than 1.5 seconds ago", ViewId::SOURCE, Some(reference()));
    let got: Vec<_> = rows.spans.iter().map(|(ix, _)| (rows.get(ix).start, rows.get(ix).end)).collect();
    assert_eq!(got, vec![(None, Some(now - 2))]);
}

/// A span of a fraction of a second has no end inside a second, so none
/// is built, and its words are not lost to it: the length and the day
/// read on their own. A lower head bounds the second the moved instant
/// lands in.
#[test]
fn a_span_of_a_fraction_of_a_second_leaves_its_parts() {
    let tomorrow = reference().local_seconds() + 86_400;
    let en = TimeAnnotator::english();
    let got = mentions(&en, "0.5 seconds starting tomorrow");
    let surfaces: Vec<_> = got.iter().map(|(surface, _)| surface.as_str()).collect();
    assert_eq!(surfaces, ["0.5 seconds", "starting tomorrow"]);
    let got = mentions(&en, "more than 1.5 seconds starting tomorrow");
    assert_eq!(got, vec![("more than 1.5 seconds starting tomorrow".to_owned(), Some(tomorrow + 1))]);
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

/// `more than` such a length is an open bound on the second the moved
/// instant is in, over the whole phrase, and its TIMEX keeps the half.
#[test]
fn more_than_a_subsecond_move_of_a_day_bounds_the_second_it_lands_in() {
    let now = reference().local_seconds();
    let (after, before) = ((Some(now + 1), None), (None, Some(now - 2)));
    let (en, es, nl) = (TimeAnnotator::english(), TimeAnnotator::spanish(), TimeAnnotator::dutch());
    for (annotator, text, relation, bounds, timex) in [
        (&en, "more than 1.5 seconds after today", Relation::After, after, "2026-07-14T00:00:01.5"),
        (&en, "more than 1.5 seconds before today", Relation::Before, before, "2026-07-13T23:59:58.5"),
        (&es, "más de 1,5 segundos después de hoy", Relation::After, after, "2026-07-14T00:00:01.5"),
        (&es, "más de 1,5 segundos antes de hoy", Relation::Before, before, "2026-07-13T23:59:58.5"),
        (&nl, "meer dan 1,5 seconde na vandaag", Relation::After, after, "2026-07-14T00:00:01.5"),
        (&nl, "meer dan 1,5 seconde voor vandaag", Relation::Before, before, "2026-07-13T23:59:58.5"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, Some(reference()));
        let got: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| (&text[span.range()], times.get(ix)))
            .map(|(surface, m)| (surface, m.modifier.relation, (m.start, m.end), m.timex))
            .collect();
        assert_eq!(got, [(text, relation, bounds, timex)], "{text}");
    }
}
