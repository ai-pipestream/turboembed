//! A bare day of the month anchors a moved day after a cue (`9 días
//! después de 15`), as `9 days after the 15th` does in English and as
//! `9 días después de el día 15` already does in Spanish. The bare day
//! never stands as a mention of its own: `después de 15` alone reads
//! nothing, like `after the 15th` in English. Invalid days, clocks,
//! durations and the month forms keep their readings. Covers the cases
//! filed as ai-pipestream/turboembed #4179. Holds in both document and
//! query grammars.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn check_both(text: &str, expected: &[(&str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        assert_eq!(times.check(), Ok(()), "{text}");
        let rows = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(rows, expected, "{text}");
    }
}

#[test]
fn a_bare_day_of_the_month_anchors_a_moved_day() {
    // Reference 2026-07-14: the 15th is tomorrow, the 3rd and the 10th of
    // July are past, so the next 3rd is 2026-08-03 and the next 10th is
    // 2026-08-10.
    check_both("9 días después de 15", &[("9 días después de 15", "2026-07-24")]);
    check_both("9 días después de 3", &[("9 días después de 3", "2026-08-12")]);
    check_both("9 días después del diez", &[("9 días después del diez", "2026-08-19")]);
    check_both("9 días después del 15", &[("9 días después del 15", "2026-07-24")]);
    check_both("9 días antes de 15", &[("9 días antes de 15", "2026-07-06")]);
    check_both("9 días a partir de 15", &[("9 días a partir de 15", "2026-07-24")]);
    check_both("9 días después de el día 15", &[("9 días después de el día 15", "2026-07-24")]);
}

#[test]
fn a_bare_day_of_the_month_binds_a_moved_day_range_end_to_end() {
    // The window binds as one range, as `de hoy a 9 días después del 15
    // de agosto` does; the timex end is the day the move lands on.
    check_both("de hoy a 9 días después de 15", &[("de hoy a 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")]);
    check_both("de hoy a 9 días después de 3", &[("de hoy a 9 días después de 3", "(2026-07-14,2026-08-12,P29D)")]);
    check_both("de hoy a 9 días a partir de 15", &[("de hoy a 9 días a partir de 15", "(2026-07-14,2026-07-24,P10D)")]);
    check_both(
        "desde hoy hasta 9 días después de 15",
        &[("desde hoy hasta 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")],
    );
    check_both(
        "entre hoy y 9 días después de 15",
        &[("entre hoy y 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")],
    );
    // A backward window plans nothing, as with a relative anchor: nine
    // days before the next 15th precedes today.
    check_both("de hoy a 9 días antes de 15", &[]);
    check_both("de hoy a 9 días antes de hoy", &[]);
}

#[test]
fn a_bare_day_after_a_cue_never_stands_alone() {
    for text in ["después de 15", "después del 15", "después del diez", "después de 3"] {
        check_both(text, &[]);
    }
}

#[test]
fn invalid_days_clocks_durations_and_month_forms_keep_their_readings() {
    // No day of the month in 32: the move has no anchor, so the length
    // reads alone and keeps its own day, as it did before.
    check_both("9 días después de 32", &[("9 días después", "2026-07-23")]);
    // A clock object after the cue is no day anchor.
    check_both("9 días después de 15:30", &[("9 días", "P9D"), ("después de 15:30", "T15:30")]);
    check_both("9 días después de 3 pm", &[("9 días", "P9D"), ("después de 3 pm", "T15")]);
    check_both("9 días después de las 3", &[("9 días", "P9D"), ("después de las 3", "T03")]);
    // A clock complement after the bare hour keeps the clock reading.
    check_both("9 días después de 3 en punto", &[("9 días", "P9D"), ("después de 3 en punto", "T03")]);
    check_both("9 días después de 3 y cuarto", &[("9 días", "P9D"), ("después de 3 y cuarto", "T03:15")]);
    // So do minutes counted to or past the hour.
    check_both("9 días después de tres menos diez", &[("9 días", "P9D"), ("después de tres menos diez", "T02:50")]);
    check_both("9 días después de 3 menos cuarto", &[("9 días", "P9D"), ("después de 3 menos cuarto", "T02:45")]);
    check_both("9 días después de tres y diez", &[("9 días", "P9D"), ("después de tres y diez", "T03:10")]);
    check_both("9 días después de 3 de la tarde", &[("9 días", "P9D"), ("después de 3 de la tarde", "T15")]);
    // A counted length after the cue is no day anchor: the move keeps the
    // default-day reading it has without an anchor, and the length reads
    // on its own, as before.
    check_both("9 días después de 3 días", &[("9 días después", "2026-07-23"), ("3 días", "P3D")]);
    // The month forms bind end to end, with the month, unchanged.
    check_both("9 días después de 15 de agosto", &[("9 días después de 15 de agosto", "2026-08-24")]);
    check_both("9 días después del 15 de agosto", &[("9 días después del 15 de agosto", "2026-08-24")]);
    // Relative days and weekdays keep their moved-day readings.
    check_both("9 días después de hoy", &[("9 días después de hoy", "2026-07-23")]);
    check_both("9 días después del lunes", &[("9 días después del lunes", "2026-07-29")]);
}
