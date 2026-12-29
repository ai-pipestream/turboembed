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
            ("fewer than half an hour after today", &["fewer than half an hour", "after today"]),
            ("fewer than one and a half days before now", &["fewer than one and a half days", "before now"]),
            ("1 day and 3 hours before 5pm", &["1 day and 3 hours", "before 5pm"]),
            ("at least 30 minutes after 2 hours ago", &["at least 30 minutes", "after 2 hours ago"]),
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
            ("at least 1.5 months after now", &["at least 1.5 months", "after now"]),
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
/// sum in the document grammar either: both mentions read on their
/// own, the first with its head. The plain joined sum under a head
/// stays one mention.
///
/// Issue #4860: the words a bound or a move leaves unread take the
/// last part the same way, and the move cues move one length too:
/// `max`, `at most`, `or under`, `como máximo`, `o menos de` with no
/// length after `de`, `old` and `, respectively` leave two mentions
/// in the grammar (the query layer bounds the second), and `más
/// tarde` / `daarna` move one day length from now, as `después` and
/// `later` move theirs.
#[test]
fn a_last_part_taken_by_what_follows_is_not_summed() {
    check(
        &TimeAnnotator::english(),
        &[
            ("videos over 5 minutes and 10 minutes or less", &["5 minutes", "10 minutes"]),
            ("at least 2 years and 5 years or less", &["at least 2 years", "5 years"]),
            ("less than 5 days and 2 days or more", &["less than 5 days", "2 days"]),
            ("we waited for over 2 hours and 3 hours later the train came", &["2 hours", "3 hours later"]),
            ("he stayed more than 2 weeks and 1 week later he was gone", &["more than 2 weeks", "1 week later"]),
            ("the job took less than 2 days and 3 days later it failed", &["less than 2 days", "3 days later"]),
            ("more than 2 weeks and 1 week earlier", &["more than 2 weeks", "1 week"]),
            ("hotel at least 3 nights and 7 nights max", &["at least 3 nights", "7 nights"]),
            ("at least 2 years and 5 years at most", &["at least 2 years", "5 years"]),
            ("over 5 minutes and 10 minutes or under", &["5 minutes", "10 minutes"]),
            ("kids over 5 years and 10 years old", &["5 years", "10 years"]),
            ("more than 2 years and 5 years, respectively", &["more than 2 years", "5 years"]),
            ("he stayed more than 2 days and 3 days after that he left", &["more than 2 days", "3 days"]),
            ("less than 2 days and 3 days", &["less than 2 days and 3 days"]),
            ("10 years old", &["10 years"]),
            ("3 days after that", &["3 days"]),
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
            ("al menos 3 días y 7 días como máximo", &["al menos 3 días", "7 días"]),
            ("más de 2 años y 5 años o menos de experiencia", &["más de 2 años", "5 años"]),
            ("se quedó más de 2 días y 3 días más tarde se fue", &["más de 2 días", "3 días más tarde"]),
            ("3 días más tarde", &["3 días más tarde"]),
            ("3 horas más tarde", &["3 horas"]),
        ],
    );
    check(
        &TimeAnnotator::dutch(),
        &[
            ("meer dan 2 dagen en 3 dagen later", &["meer dan 2 dagen", "3 dagen later"]),
            ("meer dan 2 dagen en 3 dagen", &["meer dan 2 dagen en 3 dagen"]),
            ("langer dan 2 dagen en 3 dagen daarna vertrok hij", &["langer dan 2 dagen", "3 dagen daarna"]),
            ("3 dagen daarna", &["3 dagen daarna"]),
            ("3 uur daarna", &["3 uur"]),
        ],
    );
    // The new moves read alike in the document and query grammars; a
    // clock length keeps main's plain reading.
    let spanish: &[(&str, &[&str])] = &[
        ("se quedó más de 2 días y 3 días más tarde se fue", &["más de 2 días", "3 días más tarde"]),
        ("3 días más tarde", &["3 días más tarde"]),
        ("3 horas más tarde", &["3 horas"]),
    ];
    check(&TimeAnnotator::spanish(), spanish);
    check(&TimeAnnotator::spanish_for_queries(), spanish);
    let dutch: &[(&str, &[&str])] = &[
        ("langer dan 2 dagen en 3 dagen daarna vertrok hij", &["langer dan 2 dagen", "3 dagen daarna"]),
        ("3 dagen daarna", &["3 dagen daarna"]),
        ("3 uur daarna", &["3 uur"]),
    ];
    check(&TimeAnnotator::dutch(), dutch);
    check(&TimeAnnotator::dutch_for_queries(), dutch);
}

/// An event after the sum takes the last part alone, and a day or a
/// clock moves the whole sum. A bare number there counts something. A
/// head of another language and a negation apart from its head sum
/// nothing.
#[test]
fn an_event_after_the_sum_keeps_its_last_part_apart() {
    check(
        &TimeAnnotator::english(),
        &[
            ("over 2 hours and 3 hours after the operation", &["2 hours", "3 hours"]),
            ("over 2 hours and 3 hours after 3 meetings", &["2 hours", "3 hours"]),
            ("over 2 hours and 3 hours after four meetings", &["2 hours", "3 hours"]),
            ("over 2 days and 3 days before the 3 meetings", &["2 days", "3 days"]),
            ("over 2 hours and 3 hours after 2 hours of surgery", &["2 hours", "3 hours", "2 hours"]),
            ("over 2 hours and 3 hours after 5pm", &["over 2 hours and 3 hours after 5pm"]),
            ("over 2 days and 3 days after Christmas", &["over 2 days and 3 days after Christmas"]),
            ("minstens 2 days and 3 days", &["2 days", "3 days"]),
            ("ten hoogste 2 days and 3 days", &["2 days", "3 days"]),
            ("no\nless 2 days and 3 days", &["2 days", "3 days"]),
            ("no - less 2 days and 3 days", &["2 days", "3 days"]),
            ("no-less 2 days and 3 days", &["2 days and 3 days"]),
            ("no\nmore than 2 days and 3 days", &["more than 2 days", "3 days"]),
        ],
    );
    check(
        &TimeAnnotator::spanish(),
        &[
            ("más de 2 horas y 3 horas después de la cirugía", &["más de 2 horas", "3 horas después"]),
            ("más de 2 días y 3 días después del parto", &["más de 2 días", "3 días después"]),
            ("más de 2 horas y 3 horas después de tres dosis", &["más de 2 horas", "3 horas después"]),
            ("más de 2 días y 3 días antes de la boda", &["más de 2 días", "3 días"]),
            ("más de 2 días y 3 días tras el parto", &["más de 2 días", "3 días"]),
            ("más de 2 días y 3 días hábiles", &["más de 2 días", "3 días hábiles"]),
            // The month keeps `después de`, which the sum would take from it.
            ("más de 2 días y 3 días después de julio", &["más de 2 días", "3 días", "después de julio"]),
            ("más de 2 días y 3 días después del lunes", &["más de 2 días y 3 días después del lunes"]),
            ("más de 2 horas y 3 horas después de las 5", &["más de 2 horas y 3 horas después de las 5"]),
        ],
    );
    check(
        &TimeAnnotator::dutch(),
        &[
            ("meer dan 2 dagen en 3 dagen na de operatie", &["meer dan 2 dagen", "3 dagen"]),
            ("meer dan 2 dagen en 3 dagen na drie vergaderingen", &["meer dan 2 dagen", "3 dagen"]),
            ("meer dan 2 dagen en 3 dagen eerder", &["meer dan 2 dagen", "3 dagen"]),
            ("meer dan 2 uur en 3 uur in de toekomst", &["meer dan 2 uur", "3 uur in de toekomst"]),
            ("meer dan 2 dagen en 3 dagen na maandag", &["meer dan 2 dagen en 3 dagen na maandag"]),
        ],
    );
}

/// Round 3: an event after `después de` or `después del` and Dutch
/// `in de toekomst` take the last part on their own in the document
/// and query grammars alike, a Dutch head sums nothing in the English
/// grammars, and a negated head split after its negation sums nothing.
/// A day or a clock after `de` or `del` still anchors the summed move.
#[test]
fn round_three_tails_and_heads_stay_apart() {
    let spanish: &[(&str, &[&str])] = &[
        ("duró más de 2 horas y 3 horas después de la cirugía", &["más de 2 horas", "3 horas después"]),
        ("duró más de 2 días y 3 días después del parto", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después de la fiesta", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después del lunes", &["más de 2 días y 3 días después del lunes"]),
        ("más de 2 horas y 3 horas después de las 5", &["más de 2 horas y 3 horas después de las 5"]),
        ("más de 2 días y 3 días antes de la fiesta", &["más de 2 días", "3 días"]),
        ("más de 2 días y 3 días a partir de la fiesta", &["más de 2 días", "3 días"]),
        ("más de 1 día y 3 días después del parto", &["más de 1 día", "3 días después"]),
        ("más de 2 meses y 3 meses después del parto", &["más de 2 meses", "3 meses después"]),
        // A bare clock anchors no length stated in days.
        ("más de 2 días y 3 días después de las 3", &["más de 2 días", "3 días", "después de las 3"]),
    ];
    check(&TimeAnnotator::spanish(), spanish);
    check(&TimeAnnotator::spanish_for_queries(), spanish);
}

#[test]
fn round_three_dutch_and_english_tails_stay_apart() {
    let dutch: &[(&str, &[&str])] = &[
        ("meer dan 2 uur en 3 uur in de toekomst", &["meer dan 2 uur", "3 uur in de toekomst"]),
        ("meer dan 2 dagen en 3 dagen in de toekomst", &["meer dan 2 dagen", "3 dagen in de toekomst"]),
        ("meer dan 2 uur en 3 uur", &["meer dan 2 uur en 3 uur"]),
    ];
    check(&TimeAnnotator::dutch(), dutch);
    check(&TimeAnnotator::dutch_for_queries(), dutch);
    let english: &[(&str, &[&str])] = &[
        ("minstens 2 days and 3 days", &["2 days", "3 days"]),
        ("ten minste 2 days and 3 days", &["2 days", "3 days"]),
        ("no\nmore than 2 days and 3 days", &["more than 2 days", "3 days"]),
        ("no - less 2 days and 3 days", &["2 days", "3 days"]),
    ];
    check(&TimeAnnotator::english(), english);
    check(&TimeAnnotator::english_for_queries(), english);
}

/// Round 4: an ordinal in the name of an event names no day, in the
/// document and query grammars alike, so the last part stands apart.
/// An ordinal anchored to a month, a weekday or this month moves the
/// whole sum.
#[test]
fn round_four_ordinal_events_stay_apart() {
    let english: &[(&str, &[&str])] = &[
        ("over 2 hours and 3 hours after the first dose", &["2 hours", "3 hours"]),
        ("over 2 days and 3 days after the second dose", &["2 days", "3 days"]),
        ("over 2 weeks and 3 weeks after the first surgery", &["2 weeks", "3 weeks"]),
        ("over 2 days and 3 days before the second wave", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the 21st birthday", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the third round", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the 1st session", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the twenty-first birthday", &["2 days", "3 days"]),
        ("over 2 days and 3 days after 21st birthday", &["2 days", "3 days"]),
        ("over 2 days and 3 days after first dose", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the 5th meeting", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the first day", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the first", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the 21st", &["2 days", "3 days"]),
        ("over 2 days and 3 days after the first monday", &["2 days", "3 days", "monday"]),
        ("over 2 days and 3 days after the 21st of july", &["over 2 days and 3 days after the 21st of july"]),
        ("over 2 days and 3 days after the first of august", &["over 2 days and 3 days after the first of august"]),
        ("over 2 days and 3 days after the second of july", &["over 2 days and 3 days after the second of july"]),
        ("over 2 days and 3 days after august 1st", &["over 2 days and 3 days after august 1st"]),
        (
            "over 2 days and 3 days after the first monday of august",
            &["over 2 days and 3 days after the first monday of august"],
        ),
        ("over 2 days and 3 days after monday the 21st", &["over 2 days and 3 days after monday the 21st"]),
        ("over 2 days and 3 days after the 21st this month", &["over 2 days and 3 days after the 21st this month"]),
    ];
    check(&TimeAnnotator::english(), english);
    check(&TimeAnnotator::english_for_queries(), english);
    let spanish: &[(&str, &[&str])] = &[
        ("más de 2 días y 3 días después de la primera dosis", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después del segundo parto", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después de la segunda dosis", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después del primero", &["más de 2 días", "3 días después"]),
        ("más de 2 días y 3 días después del primer lunes", &["más de 2 días", "3 días después", "lunes"]),
        ("más de 2 días y 3 días después del primero de mayo", &["más de 2 días y 3 días después del primero de mayo"]),
        ("más de 2 días y 3 días después del 1 de mayo", &["más de 2 días y 3 días después del 1 de mayo"]),
        ("más de 2 días y 3 días después del 21 de julio", &["más de 2 días y 3 días después del 21 de julio"]),
    ];
    check(&TimeAnnotator::spanish(), spanish);
    check(&TimeAnnotator::spanish_for_queries(), spanish);
    let dutch: &[(&str, &[&str])] = &[
        ("meer dan 2 dagen en 3 dagen na de eerste dosis", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na de tweede operatie", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na de derde ronde", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na de 21e verjaardag", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na de eerste", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na de 21e", &["meer dan 2 dagen", "3 dagen"]),
        ("meer dan 2 dagen en 3 dagen na 21e juli", &["meer dan 2 dagen en 3 dagen na 21e juli"]),
        ("meer dan 2 dagen en 3 dagen na 21 juli", &["meer dan 2 dagen en 3 dagen na 21 juli"]),
    ];
    check(&TimeAnnotator::dutch(), dutch);
    check(&TimeAnnotator::dutch_for_queries(), dutch);
}
