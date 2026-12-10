use turbo_analysis::{Layer, ViewId};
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
    assert_eq!(times.check(), Ok(()), "{text}");
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [(span, kind, timex)], "{text}");
    // The surface match is the first copy of that text, so a repeated word
    // (`a la una de una cirugía`) cannot hide a span on the second copy.
    let start = text.find(span).unwrap_or_else(|| panic!("span missing from {text}"));
    let mut ranges = times.spans.iter().map(|(_, s)| s.range());
    assert_eq!(ranges.next(), Some(start..start + span.len()), "{text}");
    assert_eq!(ranges.next(), None, "{text}");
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

/// A stated event supplies the anchor. Until it is dated, the hour count
/// has a duration but no interval on the reference day.
#[test]
fn counts_relative_to_an_event_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    for reference in [None, DateTime::parse("2024-01-01T12:00")] {
        for (text, span, timex) in [
            ("a las 6 horas anteriores a la cirugía", "6 horas", "PT6H"),
            ("en las 6 horas anteriores al vuelo", "6 horas", "PT6H"),
            ("las 6 horas anteriores al ingreso", "6 horas", "PT6H"),
            ("los 3 días siguientes al parto", "3 días", "P3D"),
            ("las 2 horas siguientes al parto", "2 horas", "PT2H"),
            ("a las 2 horas siguientes a la toma", "2 horas", "PT2H"),
            ("a la 1 hora siguiente al vuelo", "1 hora", "PT1H"),
            ("a la 1 hora anterior a la dosis", "1 hora", "PT1H"),
            ("a las 3 horas posteriores a la dosis", "3 horas", "PT3H"),
        ] {
            assert_mention_at(&annotator, reference, text, span, TimeKind::Duration, timex);
        }
    }
}

#[test]
fn without_an_event_previous_and_following_hours_keep_their_interval() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2024-01-01T12:00");
    for (text, span, timex) in [
        ("las 6 horas anteriores", "6 horas anteriores", "(2024-01-01T06:00:00,2024-01-01T12:00:00,PT6H)"),
        ("las 2 horas siguientes.", "2 horas siguientes", "(2024-01-01T12:00:00,2024-01-01T14:00:00,PT2H)"),
        ("las 6 horas anteriores a", "6 horas anteriores", "(2024-01-01T06:00:00,2024-01-01T12:00:00,PT6H)"),
        ("las 6 horas anteriores al.", "6 horas anteriores", "(2024-01-01T06:00:00,2024-01-01T12:00:00,PT6H)"),
        ("las 6 horas anteriores a la.", "6 horas anteriores", "(2024-01-01T06:00:00,2024-01-01T12:00:00,PT6H)"),
        ("las 6 horas anteriores sin pausa", "6 horas anteriores", "(2024-01-01T06:00:00,2024-01-01T12:00:00,PT6H)"),
    ] {
        assert_mention_at(&annotator, reference, text, span, TimeKind::DateTimeRange, timex);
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

/// More hours counted from an event stay durations, and a word of the
/// time lexicon after `de` that makes no date leaves the duration too.
#[test]
fn spanish_hour_words_counted_from_more_events_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, timex) in [
        ("a las 24 horas de la cirugía", "24 horas", "PT24H"),
        ("a las 5 horas del ingreso", "5 horas", "PT5H"),
        ("a las 6 horas del inicio", "6 horas", "PT6H"),
        ("a las 3 horas de iniciado el tratamiento", "3 horas", "PT3H"),
        ("a las 12 horas de iniciar el tratamiento", "12 horas", "PT12H"),
        ("a las 12 horas de ayuno", "12 horas", "PT12H"),
        ("a las 14 horas de Madrid", "14 horas", "PT14H"),
        ("a las 6 horas de este tratamiento", "6 horas", "PT6H"),
        ("Llegó al hospital. A las 12 horas del alta, seguía estable.", "12 horas", "PT12H"),
        ("El paciente, a las 2 horas de nacer, lloraba.", "2 horas", "PT2H"),
        ("a las 14 horas del", "14 horas", "PT14H"),
    ] {
        assert_mention(&annotator, text, span, TimeKind::Duration, timex);
    }
}

/// A date after `de` makes one reading with the clock, and so does a
/// reading before `a las` that ends in it, whatever follows the hours.
#[test]
fn spanish_hour_words_join_dates_and_readings_before_them() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (text, span, kind, timex) in [
        ("a las 14 horas de hoy", "14 horas de hoy", TimeKind::DateTime, "2024-01-01T14"),
        ("a las 20 horas de ayer", "20 horas de ayer", TimeKind::DateTime, "2023-12-31T20"),
        ("a las 10 horas del domingo", "10 horas del domingo", TimeKind::DateTime, "XXXX-WXX-7T10"),
        ("a las 9 horas de este martes", "9 horas de este martes", TimeKind::DateTime, "2024-01-02T09"),
        ("a las 14 horas del 3 de mayo de 2024", "14 horas del 3 de mayo de 2024", TimeKind::DateTime, "2024-05-03T14"),
        ("a las 10 horas, antes de la comida", "10 horas", TimeKind::Time, "T10"),
        ("Abre de las 8 a las 20 horas diarias.", "de las 8 a las 20 horas", TimeKind::TimeRange, "(T08,T20,PT12H)"),
        ("Se da cada día a las 8 horas tras el desayuno.", "cada día a las 8 horas", TimeKind::Set, "T08"),
        ("tan temprano como a las 14 horas de nacer", "tan temprano como a las 14 horas", TimeKind::TimeRange, "T14"),
        ("a las 8 en punto a las 14 horas diarias", "8 en punto a las 14 horas", TimeKind::TimeRange, "(T08,T14,PT6H)"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}

/// The hour-word rule makes no clock where the hours are counted and
/// nothing could take the clock in, rather than making one for `keep` to
/// drop: counted text costs no more than it did before the rule.
#[test]
fn spanish_hour_word_clock_is_not_built_for_counted_hours() {
    use turbo_grammar::{Grammar, Parser, SPANISH_TIMES};
    let mut parser = Parser::new(&SPANISH_TIMES);
    let mut clocks = |text: &str| {
        parser.parse(text);
        let rules = SPANISH_TIMES.rules();
        let name = |rule: u16| rules.get(usize::from(rule)).map_or("", |r| r.name);
        parser
            .chart()
            .nodes
            .iter()
            .filter(|n| matches!(name(n.rule), "clock_hour_word" | "clock_hours_word" | "clock_spaced_h"))
            .count()
    };
    for text in [
        "El paciente empeoró a las 2 horas de nacer.",
        "a las 14h",
        "a las 6 h tras la dosis",
        "a las 4 horas tras la dosis",
        "La jornada se redujo a las 8 horas diarias.",
        "a las 5 horas del ingreso",
        "a las 6 horas de la cirugía",
        "a las 6 horas luego de la cirugía",
        "a las 6 horas antes del despegue",
        "a la 1 hora anterior al despegue",
        "Llegó al hospital. A las 12 horas del alta, seguía estable.",
    ] {
        assert_eq!(clocks(text), 0, "{text}");
    }
    for text in [
        "El museo abre a las 14 horas.",
        "a las 14 h",
        "a las 8 horas de la mañana",
        "a las 14 horas del viernes",
        "a las 14 horas de hoy",
        "Abre de las 8 a las 20 horas diarias.",
    ] {
        assert_eq!(clocks(text), 1, "{text}");
    }
}

/// `6 horas antes` counts back from an event, said or not: at the end of a
/// phrase or before `y` the hours stay a duration. `antes` that starts a
/// phrase of its own leaves the clock.
#[test]
fn spanish_hour_words_before_antes_alone_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    for (text, span, kind, timex) in [
        ("a las 6 horas antes", "6 horas", TimeKind::Duration, "PT6H"),
        ("La medicación se suspendió a las 6 horas antes.", "6 horas", TimeKind::Duration, "PT6H"),
        ("a las 6 horas antes, el equipo revisó todo", "6 horas", TimeKind::Duration, "PT6H"),
        ("a las 6 horas antes y después de la cirugía", "6 horas", TimeKind::Duration, "PT6H"),
        ("Llegó a las 14 horas antes que nadie.", "14 horas", TimeKind::Time, "T14"),
    ] {
        assert_mention(&annotator, text, span, kind, timex);
    }
}

/// A number said in words after `de` is a day only with its month, so
/// `de una cirugía` counts hours where `del dos de mayo` dates the clock.
#[test]
fn spanish_hour_words_before_a_number_in_words_stay_durations() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (text, span, kind, timex) in [
        ("a las 6 horas de una cirugía", "6 horas", TimeKind::Duration, "PT6H"),
        ("a las 6 horas de un paciente", "6 horas", TimeKind::Duration, "PT6H"),
        ("a las 2 horas de dos dosis", "2 horas", TimeKind::Duration, "PT2H"),
        ("a las 2 horas del primer día", "2 horas", TimeKind::Duration, "PT2H"),
        ("a las 2 horas del segundo día", "2 horas", TimeKind::Duration, "PT2H"),
        ("a las 2 horas de una de las dosis", "2 horas", TimeKind::Duration, "PT2H"),
        ("a las 14 horas del dos de mayo", "14 horas del dos de mayo", TimeKind::DateTime, "XXXX-05-02T14"),
        ("a las 10 horas del primero de mayo", "10 horas del primero de mayo", TimeKind::DateTime, "XXXX-05-01T10"),
        ("a las 14 horas del 3", "14 horas del 3", TimeKind::DateTime, "XXXX-XX-03T14"),
        ("a las 14 horas del dos mayo", "14 horas del dos mayo", TimeKind::DateTime, "XXXX-05-02T14"),
        ("a las 14 horas del próximo lunes", "14 horas del próximo lunes", TimeKind::DateTime, "2024-01-08T14"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}

/// Without a month, a spelled cardinal after a bare `de` (`a las 6 de una
/// cirugía`) is not a day of the month, while digits (`a las siete del 15`),
/// ordinals (`a las 6 del primero`), spelled days after `del` (`a las seis
/// del quince`) and month-qualified dates (`a las 6 del dos de mayo`) still
/// date the clock.
#[test]
fn spanish_clocks_before_spelled_cardinals_do_not_become_days() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (text, span, kind, timex) in [
        ("a las 6 de una cirugía", "6", TimeKind::Time, "T06"),
        ("a las 6 de un paciente", "6", TimeKind::Time, "T06"),
        ("a las 6 de dos dosis", "6", TimeKind::Time, "T06"),
        ("a las 6:30 de una cirugía", "6:30", TimeKind::Time, "T06:30"),
        ("a las 6:30 de dos dosis", "6:30", TimeKind::Time, "T06:30"),
        ("a las siete del 15", "siete del 15", TimeKind::DateTime, "XXXX-XX-15T07"),
        ("a las 6:30 del 15", "6:30 del 15", TimeKind::DateTime, "XXXX-XX-15T06:30"),
        ("a las 6 del primero", "6 del primero", TimeKind::DateTime, "XXXX-XX-01T06"),
        ("a las 6:30 del primero", "6:30 del primero", TimeKind::DateTime, "XXXX-XX-01T06:30"),
        ("a las 6 del dos de mayo", "6 del dos de mayo", TimeKind::DateTime, "XXXX-05-02T06"),
        ("a las 6:30 del dos de mayo", "6:30 del dos de mayo", TimeKind::DateTime, "XXXX-05-02T06:30"),
        ("a las seis del quince", "seis del quince", TimeKind::DateTime, "XXXX-XX-15T06"),
        ("a las 6:30 del veinte", "6:30 del veinte", TimeKind::DateTime, "XXXX-XX-20T06:30"),
        ("a las 7 del treinta y uno", "7 del treinta y uno", TimeKind::DateTime, "XXXX-XX-31T07"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}

/// Boundaries around the spelled-cardinal refusal: the rest of the cardinals
/// the number grammar spells through 31, feminine and masculine nouns, a
/// following verb, `de` against `del`, a month after the spelled day, the
/// spelled day `uno`, and combining accents. The span is the hour's own bytes.
#[test]
fn spanish_spelled_day_boundaries_keep_the_hour_bytes() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    for (cardinal, noun) in [
        ("tres", "pacientes"),
        ("tres", "enfermeras"),
        ("cuatro", "cajas"),
        ("diez", "dosis"),
        ("quince", "dosis"),
        ("dieciséis", "dosis"),
        ("diecisiete", "casos"),
        ("veinte", "dosis"),
        ("veintiún", "pacientes"),
        ("veintiuna", "dosis"),
        ("veintidós", "dosis"),
        ("veintitrés", "casos"),
        ("veintiséis", "dosis"),
        ("treinta", "dosis"),
        ("treinta y un", "pacientes"),
        ("treinta y una", "cirugías"),
    ] {
        let text = format!("a las 6 de {cardinal} {noun}");
        assert_mention_at(&annotator, reference, &text, "6", TimeKind::Time, "T06");
    }
    for (text, span, kind, timex) in [
        ("a las 6 de tres", "6", TimeKind::Time, "T06"),
        ("a las 6 de treinta y uno", "6", TimeKind::Time, "T06"),
        ("a las seis de una cirugía", "seis", TimeKind::Time, "T06"),
        ("a las seis y media de una cirugía", "seis y media", TimeKind::Time, "T06:30"),
        ("a las 6:30 de tres dosis", "6:30", TimeKind::Time, "T06:30"),
        ("a la una de una cirugía", "una", TimeKind::Time, "T01"),
        ("a las dos de dos dosis", "dos", TimeKind::Time, "T02"),
        ("a las 6 de una empieza", "6", TimeKind::Time, "T06"),
        ("a las 6 de dos comienza la cirugía", "6", TimeKind::Time, "T06"),
        ("a las 6 DE una cirugía", "6", TimeKind::Time, "T06"),
        ("a las 6 de una cirugi\u{301}a", "6", TimeKind::Time, "T06"),
        ("a las 6 de diecise\u{301}is dosis", "6", TimeKind::Time, "T06"),
        ("a las 6 de veintiu\u{301}n pacientes", "6", TimeKind::Time, "T06"),
        ("a las 6 de treinta y u\u{301}na cirugías", "6", TimeKind::Time, "T06"),
        ("a las 6 de dos de mayo", "6 de dos de mayo", TimeKind::DateTime, "XXXX-05-02T06"),
        ("a las 6 de uno de mayo", "6 de uno de mayo", TimeKind::DateTime, "XXXX-05-01T06"),
        ("a las 6 de primero", "6", TimeKind::Time, "T06"),
        ("a las 6 de 15 dosis", "6", TimeKind::Time, "T06"),
        ("a las 6 de primera dosis", "6", TimeKind::Time, "T06"),
        ("a las 6 de 1ª dosis", "6", TimeKind::Time, "T06"),
        ("a las 6 de 1º", "6", TimeKind::Time, "T06"),
        ("a las 6 de la tarde de 2º turno", "6 de la tarde", TimeKind::Time, "T18"),
        ("a las 6 del 1º", "6 del 1º", TimeKind::DateTime, "XXXX-XX-01T06"),
        ("a las 6 de la tarde del 2º", "6 de la tarde del 2º", TimeKind::DateTime, "XXXX-XX-02T18"),
        ("a las 6 de 1º de mayo", "6 de 1º de mayo", TimeKind::DateTime, "XXXX-05-01T06"),
        ("a las 6 del uno", "6 del uno", TimeKind::DateTime, "XXXX-XX-01T06"),
        ("a las seis del uno", "seis del uno", TimeKind::DateTime, "XXXX-XX-01T06"),
        ("a las 6 DEL quince", "6 DEL quince", TimeKind::DateTime, "XXXX-XX-15T06"),
        ("a las 6 del diecise\u{301}is", "6 del diecise\u{301}is", TimeKind::DateTime, "XXXX-XX-16T06"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}

#[test]
fn spaced_h_after_an_hour_takes_the_same_clock_context_as_horas() {
    let annotator = TimeAnnotator::spanish();
    let reference = DateTime::parse("2024-01-01T12:00");
    for (text, span, kind, timex) in [
        ("a las 14 h", "14 h", TimeKind::Time, "T14"),
        ("a las 14h", "14h", TimeKind::Time, "T14"),
        ("a las 00h", "00h", TimeKind::Time, "T00"),
        ("a las 2h de la cirugía", "2h", TimeKind::Duration, "PT2H"),
        ("a las 14h diarias", "14h", TimeKind::Duration, "PT14H"),
        ("a las 24h", "24h", TimeKind::Duration, "PT24H"),
        ("a las 14h del martes", "14h del martes", TimeKind::DateTime, "XXXX-WXX-2T14"),
        ("a las 00 h.", "00 h", TimeKind::Time, "T00"),
        ("a la 1 h", "1 h", TimeKind::Time, "T01"),
        ("a las 23\u{a0}h", "23\u{a0}h", TimeKind::Time, "T23"),
        ("a las 8 h de la noche", "8 h de la noche", TimeKind::Time, "T20"),
        ("a las 8 h del viernes", "8 h del viernes", TimeKind::DateTime, "XXXX-WXX-5T08"),
        ("dura 14 h", "14 h", TimeKind::Duration, "PT14H"),
        ("durante las 14 h", "14 h", TimeKind::Duration, "PT14H"),
        ("a las 24 h", "24 h", TimeKind::Duration, "PT24H"),
        ("a las 2 h de la cirugía", "2 h", TimeKind::Duration, "PT2H"),
        ("a las 6 h tras la dosis", "6 h", TimeKind::Duration, "PT6H"),
        ("a las 6 h de este tratamiento", "6 h", TimeKind::Duration, "PT6H"),
    ] {
        assert_mention_at(&annotator, reference, text, span, kind, timex);
    }
}

#[test]
fn a_skipped_address_or_line_break_cannot_join_an_hour_to_its_unit() {
    let annotator = TimeAnnotator::spanish();
    for gap in ["\n", "\r\n", "\u{2028}", " https://x.example "] {
        for text in [format!("a las 14{gap}h"), format!("a las 14:30{gap}h"), format!("duró 14{gap}h")] {
            let times = annotator.find(&text, ViewId::SOURCE, None);
            for (_, span) in times.spans.iter() {
                assert!(!text[span.range()].contains(gap), "{text:?}: {span:?}");
            }
        }
    }
    assert_mention(&annotator, "a las 14\th", "14\th", TimeKind::Time, "T14");
}

/// A clock and the date on the next line are one date and time.
#[test]
fn spanish_clock_takes_the_date_on_the_next_line() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2016-11-07T00:00").unwrap());
    for (text, span, timex) in [
        ("a las 9:30\ndel 5 de mayo", "9:30\ndel 5 de mayo", "XXXX-05-05T09:30"),
        ("a las 9:30 del\n5 de mayo", "9:30 del\n5 de mayo", "XXXX-05-05T09:30"),
        ("a las 23 horas\ndel 5 de mayo", "23 horas\ndel 5 de mayo", "XXXX-05-05T23"),
        ("a las 20 h de la noche de\n05/05/2026", "20 h de la noche de\n05/05/2026", "2026-05-05T20"),
        ("a las 14h\ndel martes", "14h\ndel martes", "XXXX-WXX-2T14"),
    ] {
        assert_mention_at(&annotator, reference, text, span, TimeKind::DateTime, timex);
    }
}

/// `a las 24h` / `24 h` / `24 horas` before a date or part of the day is
/// the end of that day (`T24`, next day's `00:00`; midnight, second 0,
/// with no date), while bare `a las 24h` or counted 24 hours stay `PT24H`.
#[test]
fn spanish_hour_24_is_end_of_day_before_a_date_or_day_part() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    let may_16 = DateTime::parse("2026-05-16T00:00").unwrap().local_seconds();
    let tuesday = DateTime::parse("2026-05-12T00:00").unwrap().local_seconds();
    for unit in ["h", " h", " horas"] {
        let bare = format!("a las 24{unit}");
        assert_mention_at(&annotator, reference, &bare, &format!("24{unit}"), TimeKind::Duration, "PT24H");

        for (tail, kind, timex, expected_start) in [
            ("del 15 de mayo de 2026", TimeKind::DateTime, "2026-05-15T24", Some(may_16)),
            ("del lunes", TimeKind::DateTime, "XXXX-WXX-1T24", Some(tuesday)),
            // With no date, the start at hour 24 is midnight, second 0.
            ("de la noche", TimeKind::Time, "T24", Some(0)),
        ] {
            let text = format!("a las 24{unit} {tail}");
            let expected_span = format!("24{unit} {tail}");
            let times = annotator.find(&text, ViewId::SOURCE, reference);
            assert_eq!(times.check(), Ok(()), "{text}");
            let rows: Vec<_> = times
                .spans
                .iter()
                .map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex, times.get(i).start))
                .collect();
            assert_eq!(rows, [(expected_span.as_str(), kind, timex, expected_start)], "{text}");
        }

        // Counted or non-date tails keep the 24-hour duration.
        for tail in ["del ingreso", "de la cirugía", "diarias", "en la sala"] {
            let text = format!("a las 24{unit} {tail}");
            assert_mention_at(&annotator, reference, &text, &format!("24{unit}"), TimeKind::Duration, "PT24H");
        }
    }
}

/// `a las 0h` / `0 h` / `0 horas` before a month, holiday or season keeps
/// midnight (`T00`) beside the calendar mention, while elapsed zero hours
/// before an event still emit no time mention.
#[test]
fn spanish_hour_0_keeps_midnight_before_a_month_holiday_or_season() {
    let annotator = TimeAnnotator::spanish();
    let reference = Some(DateTime::parse("2026-05-10T12:00").unwrap());
    for zero in ["0", "00"] {
        for unit in ["h", " h", " horas"] {
            let clock_span = format!("{zero}{unit}");
            for (tail, date_span, date_kind, date_timex) in [
                ("de mayo", "mayo", TimeKind::DateRange, "XXXX-05"),
                ("de navidad", "navidad", TimeKind::Date, "XXXX-12-25"),
                ("de verano", "verano", TimeKind::DateRange, "SU"),
                ("de enero de 2027", "enero de 2027", TimeKind::DateRange, "2027-01"),
            ] {
                let text = format!("a las {clock_span} {tail}");
                let times = annotator.find(&text, ViewId::SOURCE, reference);
                let rows: Vec<_> = times
                    .spans
                    .iter()
                    .map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex))
                    .collect();
                assert_eq!(
                    rows,
                    [(clock_span.as_str(), TimeKind::Time, "T00"), (date_span, date_kind, date_timex)],
                    "{text}"
                );
            }
            for event in ["de nacer", "de la cirugía", "de este tratamiento", "del alta"] {
                let text = format!("a las {clock_span} {event}");
                let times = annotator.find(&text, ViewId::SOURCE, reference);
                assert!(times.kind.is_empty(), "{text}: {:?}", times.kind);
            }
        }
    }
}
