//! A move takes a whole length or none of it. The words after `half` or
//! `and` inside a length are not moved on their own, a length with no
//! exact span moves no instant, and a clock that starts a range stays
//! the start of that range. A full stop ends the sentence of the move.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

/// The surface of each mention, read on 2026-07-14.
fn spans(annotator: &TimeAnnotator, text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans.iter().map(|(_, span)| text[span.range()].to_string()).collect()
}

fn check(annotator: &TimeAnnotator, want: &[(&str, &[&str])]) {
    let failures: Vec<String> = want
        .iter()
        .filter_map(|(text, surfaces)| {
            let got = spans(annotator, text);
            (got != *surfaces).then(|| format!("{text:?}: got {got:?}, want {surfaces:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_length_is_moved_whole_or_kept_apart() {
    let english = TimeAnnotator::english();
    check(
        &english,
        &[
            ("fewer than half an hour after today", &["half an hour", "after today"]),
            ("fewer than one and a half days before now", &["one and a half days", "before now"]),
            ("1 day and 3 hours before 5pm", &["1 day and 3 hours", "before 5pm"]),
            ("at least 30 minutes after 2 hours ago", &["30 minutes", "after 2 hours ago"]),
            ("more than 3 hours after 5pm to 7pm", &["more than 3 hours", "5pm to 7pm"]),
        ],
    );
}

/// A fraction of a month or a year has no exact span, so `now` is not
/// moved by it and the length and the point keep their own spans.
#[test]
fn a_length_with_no_exact_span_keeps_its_own_span() {
    let english = TimeAnnotator::english();
    check(
        &english,
        &[
            ("under 1.5 months after now", &["1.5 months", "after now"]),
            ("over 1.5 years before now", &["1.5 years", "before now"]),
            ("at least 1.5 months after now", &["1.5 months", "after now"]),
        ],
    );
}

#[test]
fn a_full_stop_ends_the_sentence_of_the_move() {
    let english = TimeAnnotator::english();
    check(
        &english,
        &[
            ("3 hours after today. To quit early, hurry", &["3 hours after today"]),
            ("3 hours after today. Until tomorrow, wait.", &["3 hours after today", "Until tomorrow"]),
            ("3 hours after tomorrow. At 9 we leave.", &["3 hours after tomorrow", "9"]),
            ("3 hours after 9 p.m. to 11 p.m.", &["3 hours", "9 p.m. to 11 p.m."]),
        ],
    );
}

/// A summed length whose last part is taken by what follows it
/// (`or less` bounds it, `later` moves it to the next event) is no
/// sum in the document grammar either: both mentions read as on
/// main. The plain joined sum under a head stays one mention.
#[test]
fn a_last_part_taken_by_what_follows_is_not_summed() {
    check(
        &TimeAnnotator::english(),
        &[
            ("videos over 5 minutes and 10 minutes or less", &["5 minutes", "10 minutes"]),
            ("at least 2 years and 5 years or less", &["2 years", "5 years"]),
            ("less than 5 days and 2 days or more", &["less than 5 days", "2 days"]),
            ("we waited for over 2 hours and 3 hours later the train came", &["2 hours", "3 hours later"]),
            ("he stayed more than 2 weeks and 1 week later he was gone", &["more than 2 weeks", "1 week later"]),
            ("the job took less than 2 days and 3 days later it failed", &["less than 2 days", "3 days later"]),
            ("more than 2 weeks and 1 week earlier", &["more than 2 weeks", "1 week"]),
            ("less than 2 days and 3 days", &["less than 2 days and 3 days"]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        &[
            ("más de 3 días y 5 días o menos", &["más de 3 días", "5 días"]),
            ("se quedó más de 2 días y 3 días después se fue", &["más de 2 días", "3 días después"]),
            ("más de 2 horas y 3 horas más tarde", &["más de 2 horas", "3 horas"]),
            // `después de hoy` anchors the move, so the sum stays whole.
            ("menos de 2 días y 3 días después de hoy", &["menos de 2 días y 3 días después de hoy"]),
        ],
    );
    check(
        &TimeAnnotator::dutch(),
        &[
            ("meer dan 2 dagen en 3 dagen later", &["meer dan 2 dagen", "3 dagen later"]),
            ("meer dan 2 dagen en 3 dagen", &["meer dan 2 dagen en 3 dagen"]),
        ],
    );
}
