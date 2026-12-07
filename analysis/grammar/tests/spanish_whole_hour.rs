use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

fn assert_mention(annotator: &TimeAnnotator, text: &str, span: &str, kind: TimeKind, timex: &str) {
    assert_mention_at(annotator, None, text, span, kind, timex);
}

fn assert_mention_at(
    annotator: &TimeAnnotator,
    reference: Option<DateTime>,
    text: &str,
    span: &str,
    kind: TimeKind,
    timex: &str,
) {
    let times = annotator.find(text, ViewId::SOURCE, reference);
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [(span, kind, timex)], "{text}");
}

#[test]
fn spanish_hour_words_distinguish_clock_context_from_duration() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, kind, timex) in [
        ("a las 14 horas", "14 horas", TimeKind::Time, "T14"),
        ("a la 1 hora", "1 hora", TimeKind::Time, "T01"),
        ("a la 1 hora de la tarde", "1 hora de la tarde", TimeKind::Time, "T13"),
        ("dura 14 horas", "14 horas", TimeKind::Duration, "PT14H"),
        ("a las 25 horas", "25 horas", TimeKind::Duration, "PT25H"),
    ] {
        assert_mention(&annotator, text, span, kind, timex);
    }
}

#[test]
fn spanish_hour_words_keep_elapsed_time_as_duration() {
    assert_mention(
        &TimeAnnotator::spanish(),
        "El paciente empeoró a las 14 horas de haber ingresado.",
        "14 horas",
        TimeKind::Duration,
        "PT14H",
    );
}

#[test]
fn spanish_hour_words_accept_zero_padded_midnight() {
    assert_mention(&TimeAnnotator::spanish(), "La alarma sonó a las 00 horas.", "00 horas", TimeKind::Time, "T00");
}

/// Hours counted from an event, per day or in a row stay durations,
/// whatever word names the event.
#[test]
fn spanish_hour_words_before_an_event_or_a_rate_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, timex) in [
        ("El sarpullido apareció a las 2 horas de haberse aplicado la crema.", "2 horas", "PT2H"),
        ("a las 2 horas de nacer", "2 horas", "PT2H"),
        ("a las 6 horas de la cirugía", "6 horas", "PT6H"),
        ("a las 3 horas del accidente", "3 horas", "PT3H"),
        ("a las 4 horas tras la dosis", "4 horas", "PT4H"),
        ("a las 6 horas luego de la cirugía", "6 horas", "PT6H"),
        ("a las 6 horas posteriores al ingreso", "6 horas", "PT6H"),
        ("a la 1 hora anterior al despegue", "1 hora", "PT1H"),
        ("a la 1 hora posterior al parto", "1 hora", "PT1H"),
        ("a las 6 horas antes del despegue", "6 horas", "PT6H"),
        ("a las 6 horas desde el inicio", "6 horas", "PT6H"),
        ("a las 6 horas contadas desde la última dosis", "6 horas", "PT6H"),
        ("a las 6 horas transcurridas", "6 horas", "PT6H"),
        ("La jornada se redujo a las 8 horas diarias.", "8 horas", "PT8H"),
        ("Se llegó a las 12 horas seguidas de trabajo.", "12 horas", "PT12H"),
        ("a la 1 hora de vida", "1 hora", "PT1H"),
        ("durante las 14 horas", "14 horas", "PT14H"),
    ] {
        assert_mention(&annotator, text, span, TimeKind::Duration, timex);
    }
}

/// A clock is an hour from 0 to 23: `a las 24 horas` counts a day.
#[test]
fn spanish_hour_words_stop_at_hour_23() {
    let annotator = TimeAnnotator::spanish();
    assert_mention(&annotator, "a las 23 horas", "23 horas", TimeKind::Time, "T23");
    assert_mention(&annotator, "a las 24 horas", "24 horas", TimeKind::Duration, "PT24H");
    assert_mention(&annotator, "a las 24 horas del ingreso", "24 horas", TimeKind::Duration, "PT24H");
}

/// A day part or a date after `de` still makes one longer clock, and a
/// place after the clock leaves it standing.
#[test]
fn spanish_hour_words_keep_day_parts_dates_and_places() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (text, span, kind, timex) in [
        ("a las 8 horas de la mañana", "8 horas de la mañana", TimeKind::Time, "T08"),
        ("a las 10 horas de la noche", "10 horas de la noche", TimeKind::Time, "T22"),
        ("a las 14 horas del viernes", "14 horas del viernes", TimeKind::DateTime, "XXXX-WXX-5T14"),
        ("La reunión será a las 10 horas en la sala 3.", "10 horas", TimeKind::Time, "T10"),
        ("A las 10 horas luego iremos al museo.", "10 horas", TimeKind::Time, "T10"),
        ("El museo abre a las 14 horas.", "14 horas", TimeKind::Time, "T14"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}
