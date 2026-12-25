//! `hrs` and `hs` abbreviate `horas` in a Spanish clock: `a las 15 hrs`
//! is 15:00, as `a las 15 horas` and `a las 15 h` are. A dotted hour and
//! minute before an hour word is a clock too, never a decimal count of
//! hours: `a las 15.30 hrs` is 15:30. A count of hours keeps its reading
//! wherever `horas` keeps one.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

const UNITS: [&str; 4] = ["horas", "hrs", "hs", "h"];

fn mentions(text: &str) -> Vec<(String, TimeKind, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times
        .spans
        .iter()
        .map(|(ix, span)| {
            let time = times.get(ix);
            (text[span.range()].to_owned(), time.kind, time.timex.to_owned())
        })
        .collect()
}

/// The single mention of `template` with `{u}` replaced by each unit.
fn each_unit(template: &str, kind: TimeKind, timex: &str) {
    for unit in UNITS {
        let text = template.replace("{u}", unit);
        let found = mentions(&text);
        assert_eq!(found.len(), 1, "{text}: {found:?}");
        assert_eq!((found[0].1, found[0].2.as_str()), (kind, timex), "{text}: {found:?}");
    }
}

#[test]
fn an_abbreviated_hour_word_after_a_las_is_a_clock() {
    for (template, timex) in [
        ("a las 15 {u}", "T15"),
        ("reunión a las 15 {u}", "T15"),
        ("a las 9 {u}", "T09"),
        ("a la 1 {u}", "T01"),
        ("a las 0 {u}", "T00"),
        ("a las 23 {u}", "T23"),
        ("a las 15 {u}.", "T15"),
        ("a las 15 {u}, sala 2", "T15"),
        ("a las 15 {u} en punto", "T15"),
        ("a las 15 {u} por favor", "T15"),
        ("a las 10 {u} luego iremos", "T10"),
        ("a las 14 {u} de la tarde", "T14"),
        ("a las 2 {u} y media", "T02:30"),
    ] {
        each_unit(template, TimeKind::Time, timex);
    }
    assert_eq!(mentions("A LAS 15 HRS"), mentions("A LAS 15 HORAS").into_iter().map(hrs).collect::<Vec<_>>());
    assert_eq!(mentions("a las 15 Hs")[0].1, TimeKind::Time);
}

fn hrs((surface, kind, timex): (String, TimeKind, String)) -> (String, TimeKind, String) {
    (surface.replace("HORAS", "HRS"), kind, timex)
}

#[test]
fn the_clock_joins_a_day_and_a_range() {
    for (template, kind, timex) in [
        ("hoy a las 15 {u}", TimeKind::DateTime, "2026-07-14T15"),
        ("mañana a las 9 {u}", TimeKind::DateTime, "2026-07-15T09"),
        ("el lunes a las 15 {u}", TimeKind::DateTime, "XXXX-WXX-1T15"),
        ("a las 15 {u} del lunes", TimeKind::DateTime, "XXXX-WXX-1T15"),
        ("a las 14 {u} del viernes", TimeKind::DateTime, "XXXX-WXX-5T14"),
        ("desde las 9 {u} hasta las 15 {u}", TimeKind::TimeRange, "(T09,T15,PT6H)"),
        ("de las 9 {u} a las 15 {u}", TimeKind::TimeRange, "(T09,T15,PT6H)"),
        ("entre las 9 {u} y las 15 {u}", TimeKind::TimeRange, "(T09,T15,PT6H)"),
        ("hasta las 2 {u} y media", TimeKind::TimeRange, "T02:30"),
        ("hoy a las 15.30 {u}", TimeKind::DateTime, "2026-07-14T15:30"),
    ] {
        each_unit(template, kind, timex);
    }
}

#[test]
fn a_dotted_hour_and_minute_before_an_hour_word_is_a_clock() {
    for (template, timex) in [
        ("a las 15.30 {u}", "T15:30"),
        ("reunión a las 15.30 {u}", "T15:30"),
        ("a las 15.30 {u}.", "T15:30"),
        ("a las 9.05 {u}", "T09:05"),
        ("a las 0.30 {u}", "T00:30"),
        ("a las 1.30 {u}", "T01:30"),
        ("a la 1.30 {u}", "T01:30"),
        ("y las 15.30 {u}", "T15:30"),
        ("a las 15.30 {u} de la tarde", "T15:30"),
    ] {
        each_unit(template, TimeKind::Time, timex);
    }
    each_unit("a las 15.30 {u} del viernes", TimeKind::DateTime, "XXXX-WXX-5T15:30");
}

#[test]
fn a_count_of_hours_stays_a_count() {
    for (template, timex) in [
        ("15 {u}", "PT15H"),
        ("dura 15 {u}", "PT15H"),
        ("tras 15 {u}", "PT15H"),
        ("las 15 {u}", "PT15H"),
        ("para las 15 {u}", "PT15H"),
        ("durante las 15 {u}", "PT15H"),
        ("a las 24 {u}", "PT24H"),
        ("a las 25 {u}", "PT25H"),
        ("a las 15 {u} de la cirugía", "PT15H"),
        ("a las 2 {u} de nacer", "PT2H"),
        ("a las 6 {u} antes", "PT6H"),
        (">= las 3 {u} de espera", "PT3H"),
        ("a las 2 {u} y media de la cirugía", "PT2.5H"),
        ("a las 3 {u} siguientes a la cirugía", "PT3H"),
        // A decimal count: no minute has one digit, sixty or more, or a comma.
        ("15.30 {u}", "PT15.3H"),
        ("dura 15.30 {u}", "PT15.3H"),
        ("tardó 15.30 {u}", "PT15.3H"),
        ("de 15.30 {u}", "PT15.3H"),
        ("las 15.30 {u}", "PT15.3H"),
        ("para las 15.30 {u}", "PT15.3H"),
        ("a las 7.5 {u}", "PT7.5H"),
        ("a las 15.60 {u}", "PT15.6H"),
        ("a las 15.75 {u}", "PT15.75H"),
        ("a las 15,30 {u}", "PT15.3H"),
        ("a las 15.300 {u}", "PT15300H"),
        ("a las 3.5 {u} de espera", "PT3.5H"),
        ("a las 15.30 {u} de viaje", "PT15.3H"),
        ("a las 15.30 {u} diarias", "PT15.3H"),
    ] {
        each_unit(template, TimeKind::Duration, timex);
    }
}
