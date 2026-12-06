//! A clock written with colons keeps its minutes and seconds when a word
//! such as `horas`, `hours` or `uren` follows: the digits after the colon
//! never start a duration of their own.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;
use turbo_grammar::time::zone::Region;

type Make = fn() -> TimeAnnotator;

/// Each row as its source text, kind and timex, with zones off and on.
fn rows(make: Make, text: &str, zones: bool) -> Vec<(String, TimeKind, String)> {
    let a = if zones { make().with_time_zones(Region::Unspecified) } else { make() };
    let reference = Some(DateTime::parse("2024-01-01T12:00").unwrap());
    let times = a.find(text, ViewId::SOURCE, reference);
    assert_eq!(times.check(), Ok(()), "{text}");
    times
        .spans
        .iter()
        .map(|(i, s)| (text[s.range()].to_string(), times.get(i).kind, times.get(i).timex.to_string()))
        .collect()
}

fn expect(make: Make, text: &str, zones: bool, expected: &[(&str, TimeKind, &str)]) {
    let expected: Vec<_> = expected.iter().map(|&(s, k, t)| (s.to_string(), k, t.to_string())).collect();
    assert_eq!(rows(make, text, zones), expected, "{text}, zones {zones}");
}

#[test]
fn a_clock_before_an_hour_word_is_one_time() {
    let es: Make = TimeAnnotator::spanish;
    let en: Make = TimeAnnotator::english;
    let nl: Make = TimeAnnotator::dutch;
    for (make, text, clock, timex) in [
        (es, "a las 14:30 horas", "14:30", "T14:30"),
        (es, "La reunión es a las 14:30 horas", "14:30", "T14:30"),
        (es, "Llamada a las 02:30 hora local", "02:30", "T02:30"),
        (es, "14:30 horas", "14:30", "T14:30"),
        (es, "a las 9:05 horas", "9:05", "T09:05"),
        (es, "02:30 hora de Paris", "02:30", "T02:30"),
        (es, "02:30\nhora de Madrid", "02:30", "T02:30"),
        (en, "at 14:30 hours", "14:30", "T14:30"),
        (en, "at 14:30 hour", "14:30", "T14:30"),
        (en, "at 14:30 minutes", "14:30", "T14:30"),
        (en, "at 7:56:30 hours", "7:56:30", "T07:56:30"),
        (nl, "om 14:30 uren", "14:30", "T14:30"),
    ] {
        for zones in [false, true] {
            expect(make, text, zones, &[(clock, TimeKind::Time, timex)]);
        }
    }
}

#[test]
fn clocks_that_already_held_their_minutes_are_unchanged() {
    let es: Make = TimeAnnotator::spanish;
    let nl: Make = TimeAnnotator::dutch;
    for (make, text, clock, timex) in [
        (es, "a las 14:30", "14:30", "T14:30"),
        (es, "a las 14:30 h", "14:30 h", "T14:30"),
        (es, "a las 14:30:15 horas", "14:30:15", "T14:30:15"),
        (nl, "om 14:30 uur", "14:30 uur", "T14:30"),
    ] {
        for zones in [false, true] {
            expect(make, text, zones, &[(clock, TimeKind::Time, timex)]);
        }
    }
    // A zone said after the hour word still belongs to the clock.
    let text = "a las 02:30 hora de Madrid";
    expect(es, text, false, &[("02:30", TimeKind::Time, "T02:30")]);
    expect(es, text, true, &[("02:30 hora de Madrid", TimeKind::Time, "T02:30+01:00")]);
}

#[test]
fn durations_outside_a_clock_still_read() {
    let es: Make = TimeAnnotator::spanish;
    let en: Make = TimeAnnotator::english;
    let nl: Make = TimeAnnotator::dutch;
    for (make, text, duration) in [
        (es, "dura 30 horas", "30 horas"),
        (en, "for 30 hours", "30 hours"),
        (nl, "duurt 30 uur", "30 uur"),
        // A colon after a word is a label, not a clock.
        (es, "Tiempo:30 horas", "30 horas"),
        (en, "Total:30 hours", "30 hours"),
        (en, "Task 123:30 hours", "30 hours"),
        (es, "Tarea 123:30 horas", "30 horas"),
        (nl, "Taak 123:30 uren", "30 uren"),
        (en, "Task 25:30 hours", "30 hours"),
    ] {
        for zones in [false, true] {
            expect(make, text, zones, &[(duration, TimeKind::Duration, "PT30H")]);
        }
    }
    for zones in [false, true] {
        expect(en, "Task 14:60 hours", zones, &[("60 hours", TimeKind::Duration, "PT60H")]);
        expect(
            en,
            "Task 14:30:60 hours",
            zones,
            &[("14:30", TimeKind::Time, "T14:30"), ("60 hours", TimeKind::Duration, "PT60H")],
        );
    }
}
