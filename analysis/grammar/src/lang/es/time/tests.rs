//! The Spanish time rules on texts of their own. The Recognizers-Text
//! cases are in `tests/spec/spanish.rs`.

use turbo_analysis_layers::DateTime;

use super::*;
use crate::engine::Parser;
use crate::time::resolve;

mod spelled_hour;

/// Each mention as `text|kind|timex|modifier`, with its preferred
/// reading, against the reference `at`.
fn found(text: &str, at: &str) -> Vec<String> {
    let now = DateTime::parse(at).unwrap();
    let mut p = Parser::new(&SPANISH_TIMES);
    p.parse(text);
    let mut ms = Vec::new();
    p.select(text, Output::Time, &mut ms);
    ms.iter()
        .map(|m| {
            let rule = SPANISH_TIMES.rules()[usize::from(p.chart().nodes[m.node as usize].rule)].name;
            let shown = &text[m.start as usize..m.end as usize];
            match p.times().get(&m.value).and_then(|v| resolve(&v, now)) {
                Some(r) => {
                    let a = r.alternatives[r.preferred];
                    format!("{shown}|{}|{}|{}", r.kind.name(), a.timex, r.modifier)
                }
                None => format!("{shown}|unresolved {rule}"),
            }
        })
        .collect()
}

const AT: &str = "2024-05-15T12:00:00";

fn one(text: &str) -> String {
    let f = found(text, AT);
    assert_eq!(f.len(), 1, "{text}: {f:?}");
    f[0].clone()
}

fn none(text: &str) {
    let f = found(text, AT);
    assert!(f.is_empty(), "{text}: {f:?}");
}

fn none_at(text: &str, at: &str) {
    let f = found(text, at);
    assert!(f.is_empty(), "{text}: {f:?}");
}

#[test]
fn clock_times() {
    assert_eq!(one("Me voy a las cinco"), "cinco|time|T05|");
    assert_eq!(one("a las doce y cuarto"), "doce y cuarto|time|T12:15|");
    assert_eq!(one("a las tres menos diez"), "tres menos diez|time|T02:50|");
    assert_eq!(one("El concierto empieza a las 21.30"), "21.30|time|T21:30|");
    assert_eq!(one("sale a las 9 de la noche"), "9 de la noche|time|T21|");
    // An hour needs `las` before it; `00` names none.
    none("Tengo dos hermanos y tres primas");
    none("Hay 00 resultados");
    // `5a` is no clock time in Spanish: `1ª` is an ordinal.
    none("Quedó en 1ª posición");
}

#[test]
fn dates() {
    assert_eq!(one("31 de set. de 2026"), "31 de set. de 2026|date|2026-09-31|");
    assert_eq!(one("set. de 2026"), "set. de 2026|daterange|2026-09|");
    assert_eq!(one("31 de abril de 2026"), "31 de abril de 2026|date|2026-04-31|");
    assert_eq!(one("El 2 de febrero de 1990 nació"), "2 de febrero de 1990|date|1990-02-02|");
    assert_eq!(one("Vivo en la calle 5 de mayo"), "5 de mayo|date|XXXX-05-05|");
    assert_eq!(one("Voy a comprar pan mañana"), "mañana|date|2024-05-16|");
    assert_eq!(one("vence el 3/4/2025"), "3/4/2025|date|2025-04-03|");
    assert_eq!(one("hasta el sáb. temprano"), "hasta el sáb.|daterange|XXXX-WXX-6|before");
    // `la mañana` is a morning; `el mar` is the sea.
    none("La mañana fue fría");
    none("El mar estaba tranquilo");
}

#[test]
fn relative_weekdays() {
    // 2024-05-15 is a Wednesday.
    assert_eq!(one("el día lunes"), "el día lunes|date|XXXX-WXX-1|");
    assert_eq!(one("desde el día lunes"), "desde el día lunes|daterange|XXXX-WXX-1|since");
    assert_eq!(one("a partir del día lunes"), "a partir del día lunes|daterange|XXXX-WXX-1|since");
    assert_eq!(one("el día viernes pasado"), "el día viernes pasado|date|2024-05-10|");
    assert_eq!(one("el lunes que viene"), "lunes que viene|date|2024-05-20|");
    assert_eq!(one("el viernes pasado"), "viernes pasado|date|2024-05-10|");
    assert_eq!(one("este pasado lunes"), "este pasado lunes|date|2024-05-13|");
    assert_eq!(one("el jueves de la próxima semana"), "jueves de la próxima semana|date|2024-05-23|");
}

#[test]
fn del_only_anchors_dia_in_the_same_phrase() {
    assert_eq!(one("a partir del\ndía lunes"), "a partir del\ndía lunes|daterange|XXXX-WXX-1|since");
    for gap in ["\n\n", "\u{2029}", " https://x.example/a "] {
        assert_eq!(found(&format!("del{gap}día lunes"), AT), found("día lunes", AT), "{gap:?}");
    }
}

#[test]
fn dates_with_times() {
    assert_eq!(
        one("Nos vemos el próximo martes a las 3 de la tarde"),
        "próximo martes a las 3 de la tarde|datetime|2024-05-21T15|"
    );
    assert_eq!(
        one("El partido es el 15 de agosto de 2024 a las 20:00"),
        "15 de agosto de 2024 a las 20:00|datetime|2024-08-15T20:00|"
    );
    assert_eq!(one("Llegamos pasado mañana por la mañana"), "pasado mañana por la mañana|datetimerange|2024-05-17TMO|");
    assert_eq!(one("Esta noche cenamos pescado"), "Esta noche|datetimerange|2024-05-15TNI|");
}

#[test]
fn periods_and_modifiers() {
    assert_eq!(one("Desde el año pasado no viene"), "Desde el año pasado|daterange|2023|since");
    assert_eq!(one("Vuelvo a mediados de marzo"), "mediados de marzo|daterange|XXXX-03|mid");
    assert_eq!(one("Hay que entregarlo antes del viernes"), "antes del viernes|daterange|XXXX-WXX-5|before");
    assert_eq!(one("el fin de semana que viene"), "el fin de semana que viene|daterange|2024-W21-WE|");
    assert_eq!(one("En 1998 nació mi hermana"), "1998|daterange|1998|");
    // The year of `el año anterior a la boda` is the reference's own.
    assert_eq!(one("el año anterior a la boda"), "año|daterange|2024|");
    // A holiday is related to what follows in the same way; with no
    // complement the word names the last one.
    assert_eq!(one("la navidad anterior a la boda"), "navidad|date|XXXX-12-25|");
    assert_eq!(one("la navidad siguiente al viaje"), "navidad|date|XXXX-12-25|");
    assert_eq!(one("la navidad anterior"), "navidad anterior|date|2023-12-25|");
    // A year said after the holiday names it: the relative word joins
    // the mention and moves nothing.
    assert_eq!(one("la próxima navidad"), "próxima navidad|date|2024-12-25|");
    assert_eq!(one("la próxima navidad de 2027"), "próxima navidad de 2027|date|2027-12-25|");
    assert_eq!(one("el próximo viernes santo de 2028"), "próximo viernes santo de 2028|date|2028-04-14|");
    assert_eq!(
        found("la semana santa anterior de 2020", AT),
        ["semana santa|daterange|(2025-04-13,2025-04-21,P8D)|", "anterior de 2020|daterange|2020|before"]
    );
}

#[test]
fn ranges() {
    assert_eq!(one("Trabajo de lunes a viernes"), "de lunes a viernes|daterange|(2024-05-13,2024-05-17,P4D)|");
    assert_eq!(one("de lunes a mar"), "de lunes a mar|daterange|(2024-05-20,2024-05-21,P1D)|");
    assert_eq!(one("Abrimos de 8 a 14"), "de 8 a 14|timerange|(T08,T14,PT6H)|");
    assert_eq!(
        one("Termino dentro de una hora"),
        "dentro de una hora|datetimerange|(2024-05-15T12:00:00,2024-05-15T13:00:00,PT1H)|"
    );
    // `martes 4 a las siete` is a day and a time, not a range from 4.
    assert_eq!(one("el martes 4 a las siete"), "martes 4 a las siete|datetime|XXXX-WXX-2T07|");
    // A day does not run to a bare year.
    assert_eq!(one("vendió el 31-dic-1994"), "31-dic-1994|date|1994-12-31|");
}

#[test]
fn durations_shifts_and_sets() {
    assert_eq!(one("Estudió durante tres horas y media"), "tres horas y media|duration|PT3.5H|");
    assert_eq!(one("Nos vimos hace un año"), "hace un año|date|2023-05-15|");
    assert_eq!(one("Hace dos semanas que no la veo"), "Hace dos semanas|date|2024-05-01|");
    assert_eq!(one("Riego las plantas cada dos semanas"), "cada dos semanas|set|P2W|");
    assert_eq!(one("Abrimos todos los días"), "todos los días|set|P1D|");
    // `diario` is also a newspaper.
    none("Lo leí en el diario");
}

#[test]
fn multiword_counts_form_one_duration() {
    for (words, hours) in [
        ("dos mil", 2000),
        ("ciento veinte y cinco", 125),
        ("veinte y una", 21),
        ("doscientas treinta y dos", 232),
        ("dos mil ciento veinte y nueve", 2129),
    ] {
        let text = format!("{words} horas");
        assert_eq!(one(&text), format!("{text}|duration|PT{hours}H|"));
    }
    // Whole-day units take the same multiword counts: weeks, months and
    // qualified business days, singular as well as plural.
    for (count, unit, shown) in [
        ("dos mil", "semanas", "P2000W"),
        ("una", "semana", "P1W"),
        ("ciento veinte y cinco", "meses", "P125M"),
        ("dos mil", "días hábiles", "P2000BD"),
        ("un", "día hábil", "P1BD"),
        ("tres mil", "días laborables", "P3000BD"),
        ("doscientas treinta y dos", "semanas", "P232W"),
    ] {
        let text = format!("{count} {unit}");
        assert_eq!(one(&text), format!("{text}|duration|{shown}|"));
    }
    assert_eq!(one("a las dos y cinco"), "dos y cinco|time|T02:05|");
    assert_eq!(one("a las veinte y cinco minutos"), "cinco minutos|duration|PT5M|");
    assert_eq!(one("entre veinte y cinco horas"), "cinco horas|duration|PT5H|");
    for text in ["diecinueve y cinco horas", "veinte y diez horas", "veinte y cero horas", "veinte, y cinco horas"] {
        assert!(found(text, AT).iter().all(|m| !m.starts_with(text)), "{text}");
    }
}

/// A multiword count before a whole-day unit keeps its day range and cue
/// in one mention, like the digits and one-word counts do.
#[test]
fn multiword_counts_keep_their_moved_day_range() {
    assert_eq!(
        one("de hoy a dos mil días a partir de hoy"),
        "de hoy a dos mil días a partir de hoy|daterange|(2024-05-15,2029-11-05,P2000D)|"
    );
    assert_eq!(
        one("de hoy a doscientas treinta y dos semanas a partir de hoy"),
        "de hoy a doscientas treinta y dos semanas a partir de hoy|daterange|(2024-05-15,2028-10-25,P1624D)|"
    );
    assert_eq!(
        one("de hoy a tres días hábiles a partir de hoy"),
        "de hoy a tres días hábiles a partir de hoy|daterange|(2024-05-15,2024-05-20,P5D)|"
    );
    assert_eq!(
        one("de hoy a dos mil días hábiles a partir de hoy"),
        "de hoy a dos mil días hábiles a partir de hoy|daterange|(2024-05-15,2032-01-14,P2800D)|"
    );
}

/// `fin de semana` is the weekend, never the end of this week; `fin de
/// mes` and `fin de la semana` stay ends.
#[test]
fn fin_de_semana_is_no_end_of_the_week() {
    assert_eq!(one("fin de semana"), "fin de semana|daterange|2024-W20-WE|");
    assert_eq!(one("el fin de semana"), "el fin de semana|daterange|2024-W20-WE|");
    assert_eq!(one("al fin de semana"), "fin de semana|daterange|2024-W20-WE|");
    assert_eq!(one("este fin de semana"), "este fin de semana|daterange|2024-W20-WE|");
    assert_eq!(one("fin de mes"), "fin de mes|daterange|2024-05|end");
    assert_eq!(one("fin de la semana"), "fin de la semana|daterange|2024-W20|end");
    assert_eq!(one("fin de mañana"), "fin de mañana|datetime|2024-05-16T23:59:59|");
}

/// `semana santa` is Holy Week, Palm Sunday through Easter Sunday. The
/// `semana` of `fin de semana` or `fines de semana` is the weekend's, so
/// before `santa` the weekend stays and a place such as `santa cruz`
/// keeps its first word. With the article the end is Holy Week's.
#[test]
fn fin_de_semana_santa_is_the_weekend() {
    let holy = "(2025-04-13,2025-04-21,P8D)";
    assert_eq!(one("semana santa"), format!("semana santa|daterange|{holy}|"));
    assert_eq!(one("fin de la semana santa"), format!("fin de la semana santa|daterange|{holy}|end"));
    assert_eq!(one("finales de semana santa"), format!("finales de semana santa|daterange|{holy}|end"));
    for (text, weekend) in [
        ("fin de semana santa", "fin de semana"),
        ("el fin de semana santa", "el fin de semana"),
        ("este fin de semana santa", "este fin de semana"),
        ("fin de semana santa cruz", "fin de semana"),
        ("fin de semana santa fe", "fin de semana"),
        ("fin de semana-santa", "fin de semana"),
        ("hoteles fin de semana santa marta", "fin de semana"),
    ] {
        assert_eq!(one(text), format!("{weekend}|daterange|2024-W20-WE|"), "{text}");
    }
    assert_eq!(
        found("fin de semana santa de 2028", AT),
        ["fin de semana|daterange|2024-W20-WE|", "2028|daterange|2028|"]
    );
    assert_eq!(found("fines de semana santa", AT), found("fines de semana", AT));
    assert_eq!(found("fines de semana santa cruz", AT), found("fines de semana", AT));
}

/// A year after a relative Holy Week names that run: the relative word
/// joins the mention and moves nothing, as for a single-day holiday.
#[test]
fn relative_semana_santa_with_a_year_names_that_run() {
    let run_2028 = "(2028-04-09,2028-04-17,P8D)";
    assert_eq!(one("la próxima semana santa de 2028"), format!("próxima semana santa de 2028|daterange|{run_2028}|"));
    assert_eq!(one("próxima semana santa 2028"), format!("próxima semana santa 2028|daterange|{run_2028}|"));
    assert_eq!(
        one("anterior semana santa de 2020"),
        "anterior semana santa de 2020|daterange|(2020-04-05,2020-04-13,P8D)|"
    );
    // `esta` moves nothing and stays outside, with a year as without one.
    assert_eq!(one("esta semana santa de 2028"), format!("semana santa de 2028|daterange|{run_2028}|"));
}

#[test]
fn end_of_day_takes_the_named_day() {
    for (text, day) in [
        ("al final del dia mañana", "2024-05-16"),
        ("al final del día de hoy", "2024-05-15"),
        ("al final del día de mañana", "2024-05-16"),
        ("al final del día de ayer", "2024-05-14"),
        ("al final del día del lunes", "XXXX-WXX-1"),
        ("al final del día", "2024-05-15"),
    ] {
        assert_eq!(one(text), format!("{text}|datetime|{day}T23:59:59|"));
    }
    assert_eq!(
        found("al final del día de julio", AT),
        ["al final del día|datetime|2024-05-15T23:59:59|", "julio|daterange|XXXX-07|"]
    );
    for text in ["el día de mañana", "del día de mañana"] {
        assert_eq!(one(text), format!("{text}|date|2024-05-16|"));
    }
    assert_eq!(one("el día de la mañana"), "el día de la mañana|datetimerange|2024-05-15TMO|");
}

/// A web-address chunk the lexer skips joins no two times: a candidate
/// whose internal gap holds the chunk is dropped, so `mañana` and
/// `por la tarde` each stand alone, as the no-address controls with a
/// visible word in the gap already do. The no-address rows still compose,
/// a chunk without `://` and a plain word gap change nothing, and the
/// clock shapes beside the chunk keep their two readings.
#[test]
fn a_skipped_address_chunk_does_not_bridge_two_times() {
    let at = "2026-07-14T00:00:00";
    for (text, want) in [
        ("mañana https://x.example/a por la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("el lunes https://x.example/a por la mañana", &["lunes|date|XXXX-WXX-1|", "por la mañana|timerange|TMO|"][..]),
        ("hoy https://x.example/a por la noche", &["hoy|date|2026-07-14|", "por la noche|timerange|TNI|"][..]),
        ("mañana https://x.example/a por la mañana", &["mañana|date|2026-07-15|", "por la mañana|timerange|TMO|"][..]),
        ("hoy https://x.example/a por la tarde", &["hoy|date|2026-07-14|", "por la tarde|timerange|TEV|"][..]),
        ("el lunes https://x.example/a por la noche", &["lunes|date|XXXX-WXX-1|", "por la noche|timerange|TNI|"][..]),
        ("a las 3 https://x.example/a mañana", &["3|time|T03|", "mañana|date|2026-07-15|"][..]),
        ("el lunes https://x.example/a a las 3", &["lunes|date|XXXX-WXX-1|", "3|time|T03|"][..]),
        ("mañana x.example/a por la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("mañana gap por la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("mañana por la tarde", &["mañana por la tarde|datetimerange|2026-07-15TEV|"][..]),
        ("el lunes por la mañana", &["lunes por la mañana|datetimerange|XXXX-WXX-1TMO|"][..]),
        ("hoy por la noche", &["hoy por la noche|datetimerange|2026-07-14TNI|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text}");
    }
}

/// A paragraph break joins no two times, as in the English keep: across
/// a blank line or U+2029 a moved day and its part of the day each read
/// alone, while one line break or an ordinary space still composes and
/// the skipped-address rows from the sibling guard are unchanged.
#[test]
fn a_paragraph_break_does_not_bridge_two_times() {
    let at = "2026-07-14T00:00:00";
    for (text, want) in [
        ("mañana\n\npor la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("mañana\u{2029}por la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("el lunes\n\npor la mañana", &["lunes|date|XXXX-WXX-1|", "por la mañana|timerange|TMO|"][..]),
        ("el lunes\u{2029}por la mañana", &["lunes|date|XXXX-WXX-1|", "por la mañana|timerange|TMO|"][..]),
        ("hoy\n\npor la noche", &["hoy|date|2026-07-14|", "por la noche|timerange|TNI|"][..]),
        ("mañana\r\n\r\npor la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("mañana\n \npor la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("por la tarde\n\nmañana", &["por la tarde|timerange|TEV|", "mañana|date|2026-07-15|"][..]),
        ("mañana https://x.example/a por la tarde", &["mañana|date|2026-07-15|", "por la tarde|timerange|TEV|"][..]),
        ("mañana\npor la tarde", &["mañana\npor la tarde|datetimerange|2026-07-15TEV|"][..]),
        ("mañana por la tarde", &["mañana por la tarde|datetimerange|2026-07-15TEV|"][..]),
        ("el lunes\npor la mañana", &["lunes\npor la mañana|datetimerange|XXXX-WXX-1TMO|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text:?}");
    }
}

/// A clock before `por la <parte>` keeps the clock in the part of the day,
/// as the `de la` sibling does: `a las 3 por la tarde` is one T15 time and
/// `mañana a las 3 por la tarde` one datetime, with the day, the spelled
/// and minuted clocks, and the weekday composing the same way. `por la`
/// alone still stands apart, the prose `Regresare por la tarde` keeps its
/// own reading, a late part does not swallow a clock, and the percent and
/// `por favor` controls are unchanged.
#[test]
fn a_clock_before_por_la_keeps_the_clock_in_the_part() {
    let at = "2026-07-14T00:00:00";
    for (text, want) in [
        ("a las 3 por la tarde", &["3 por la tarde|time|T15|"][..]),
        ("a las 3 de la tarde", &["3 de la tarde|time|T15|"][..]),
        ("mañana a las 3 por la tarde", &["mañana a las 3 por la tarde|datetime|2026-07-15T15|"][..]),
        ("mañana a las 3 de la tarde", &["mañana a las 3 de la tarde|datetime|2026-07-15T15|"][..]),
        ("mañana a las 3", &["mañana a las 3|datetime|2026-07-15T03|"][..]),
        ("el lunes a las 3 por la tarde", &["lunes a las 3 por la tarde|datetime|XXXX-WXX-1T15|"][..]),
        ("a las 3 y media por la tarde", &["3 y media por la tarde|time|T15:30|"][..]),
        ("a las tres por la tarde", &["tres por la tarde|time|T15|"][..]),
        ("a las 15 por la tarde", &["15 por la tarde|time|T15|"][..]),
        ("a las 3 por la mañana", &["3 por la mañana|time|T03|"][..]),
        ("por la tarde", &["por la tarde|timerange|TEV|"][..]),
        ("Regresare por la tarde", &["por la tarde|timerange|TEV|"][..]),
        ("Regresare por la noche", &["por la noche|timerange|TNI|"][..]),
        ("a las 3 mas tarde por la noche", &["3|time|T03|", "mas tarde por la noche|timerange|TNI|end"][..]),
        ("a las 3 por ciento", &[][..]),
        ("a las 3 por favor", &["3|time|T03|"][..]),
        ("a las 3", &["3|time|T03|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text}");
    }
}

/// A spelled hour above twelve reads like its digit (#4042): the de la,
/// por la and minute forms compose one clock, with and without `las`
/// before them, and a spelled hour joins a range as its digit does.
/// Thirteen and twenty-three are valid hours; twenty-four keeps the
/// midnight reading of `a las 24`; an hour past twenty-four stays no
/// clock, and a refused clock leaves a standing `por la` part while a
/// `de la` part alone is no mention, as for digits. Counted controls keep
/// their readings: `quince horas` stays a duration, `quince personas`
/// counts, and a date keeps its day.
#[test]
fn spelled_hours_above_twelve_compose_like_their_digits() {
    for (text, want) in [
        ("a las quince de la tarde", &["quince de la tarde|time|T15|"][..]),
        ("a las catorce de la tarde", &["catorce de la tarde|time|T14|"][..]),
        ("quince y media de la tarde", &["quince y media de la tarde|time|T15:30|"][..]),
        ("a las quince por la tarde", &["quince por la tarde|time|T15|"][..]),
        ("a las quince y media por la tarde", &["quince y media por la tarde|time|T15:30|"][..]),
        ("a las trece de la tarde", &["trece de la tarde|time|T13|"][..]),
        ("a las veintitrés de la noche", &["veintitrés de la noche|time|T23|"][..]),
        ("a las veinticuatro de la noche", &["veinticuatro de la noche|time|T00|"][..]),
        ("a las quince y cuarto de la tarde", &["quince y cuarto de la tarde|time|T15:15|"][..]),
        ("a las quince menos cuarto de la tarde", &["quince menos cuarto de la tarde|time|T14:45|"][..]),
        ("las quince y media de la tarde", &["quince y media de la tarde|time|T15:30|"][..]),
        ("entre las catorce y las quince", &["entre las catorce y las quince|timerange|(T14,T15,PT1H)|"][..]),
        ("a las veinticinco por la tarde", &["por la tarde|timerange|TEV|"][..]),
        ("a las quince horas", &["quince horas|duration|PT15H|"][..]),
        ("a las quince", &["quince|time|T15|"][..]),
        ("el quince de mayo a las quince", &["quince de mayo a las quince|datetime|XXXX-05-15T15|"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, AT), want, "{text}");
    }
    // An invalid hour stays no clock; on the de la shapes the phrase reads
    // as nothing, as it does for digits and as `de la tarde` alone does.
    for text in ["a las veinticinco de la tarde", "a las treinta de la tarde"] {
        none(text);
    }
    none("a las quince personas");
}

/// A bare clock before `por la <parte>` stands alone when a skipped
/// address chunk or a paragraph break between them refuses the #4019
/// composite: the clock keeps its own mention beside the part, as the
/// `de la` sibling and the day-plus-part rows already do (#4041). A
/// visible word or one line break in the gap changes nothing, no-gap
/// text still composes one clock, and the `por ciento` and `por favor`
/// controls are unchanged.
#[test]
fn a_gap_before_por_la_keeps_the_bare_clock() {
    let at = "2026-07-14T00:00:00";
    for (text, want) in [
        ("a las 3 https://x.example/a por la tarde", &["3|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3 https://x.example/a por la mañana", &["3|time|T03|", "por la mañana|timerange|TMO|"][..]),
        ("a las 15 https://x.example/a por la tarde", &["15|time|T15|", "por la tarde|timerange|TEV|"][..]),
        ("a las tres https://x.example/a por la tarde", &["tres|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3\n\npor la tarde", &["3|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3\r\n\r\npor la tarde", &["3|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3\u{2029}por la tarde", &["3|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3 https://x.example/a de la tarde", &["3|time|T03|"][..]),
        ("a las 3 https://x.example/a mañana", &["3|time|T03|", "mañana|date|2026-07-15|"][..]),
        ("a las 3 gap por la tarde", &["3|time|T03|", "por la tarde|timerange|TEV|"][..]),
        ("a las 3\npor la tarde", &["3\npor la tarde|time|T15|"][..]),
        ("a las 3 por la tarde", &["3 por la tarde|time|T15|"][..]),
        ("a las 3 por favor", &["3|time|T03|"][..]),
        ("a las 3 por ciento", &[][..]),
        ("a las 3 mas tarde por la noche", &["3|time|T03|", "mas tarde por la noche|timerange|TNI|end"][..]),
    ] {
        let want: Vec<String> = want.iter().map(|row| row.to_string()).collect();
        assert_eq!(found(text, at), want, "{text}");
    }
    // `por la` with no part of the day after it is no composite either;
    // the bare hour stays suppressed as before.
    none_at("a las 3 https://x.example/a por la mesa", at);
}

#[test]
fn centuries() {
    let c21 = "|daterange|(2000-01-01,2100-01-01,P100Y)|";
    assert_eq!(one("el siglo XXI"), format!("siglo XXI{c21}"));
    assert_eq!(one("el siglo xxi"), format!("siglo xxi{c21}"));
    assert_eq!(one("el siglo 21"), format!("siglo 21{c21}"));
    assert_eq!(one("el siglo veintiuno"), format!("siglo veintiuno{c21}"));
    assert_eq!(one("el siglo 21º"), format!("siglo 21º{c21}"));
    assert_eq!(one("el 21º siglo"), format!("21º siglo{c21}"));
    assert_eq!(one("el siglo XIX"), "siglo XIX|daterange|(1800-01-01,1900-01-01,P100Y)|");
    assert_eq!(one("antes del siglo XXI"), format!("antes del siglo XXI{c21}before"));
    // A numeral in mixed case or past the table, a century past the
    // thirtieth, a leading zero, and a spelled ordinal before `siglo` that
    // may end a longer one read as nothing.
    none("el siglo Xxi");
    none("el siglo XIIII");
    none("el siglo XXXI");
    none("el siglo 31");
    none("el siglo 021");
    none("el vigésimo primer siglo");
    none("Luis XIV");
    // A spelled number or ordinal reads whole: its tens alone are no
    // century. `y` before another mention is no part of the number.
    none("el siglo treinta y uno");
    none("el siglo trigésimo primero");
    // `un` and `una` before a noun are the article, not the first
    // century; `dos` before `mil` is the head of two thousand.
    none("durante el siglo una gran guerra");
    none("en el siglo un cambio");
    none("el siglo dos mil");
    assert_eq!(one("el siglo vigésimo primero"), format!("siglo vigésimo primero{c21}"));
    let c20 = "|daterange|(1900-01-01,2000-01-01,P100Y)|";
    assert_eq!(
        found("el siglo veintiuno y el siglo veinte", AT),
        [format!("siglo veintiuno{c21}"), format!("siglo veinte{c20}")]
    );
}

/// A word after `siglo` holds back a relative century only when it is a
/// Roman numeral, all in one case and as the subtractive rule spells it.
/// A numeral past the thirtieth century then reads nothing, in either
/// case; `mi` and `di` are words.
#[test]
fn a_relative_century_before_a_word_that_is_no_numeral() {
    let next = "el próximo siglo|daterange|(2100-01-01,2200-01-01,P100Y)|";
    for word in ["CIVIL", "civil", "CDMX", "VVV", "XIIII", "xiiii", "MMMM", "IL", "Xxi", "xXI", "MI", "mi", "DI", "di"]
    {
        assert_eq!(found(&format!("el próximo siglo {word}"), AT), [next], "{word}");
    }
    for numeral in ["XXXI", "xxxi", "CD", "cd", "MMXXVI", "mmxxvi", "XL", "xl"] {
        none(&format!("el próximo siglo {numeral}"));
    }
}

/// The table holds each numeral as the subtractive rule spells its value.
#[test]
fn roman_numerals_spell_their_values() {
    let spell = |mut n: usize| {
        let mut s = String::new();
        for (v, r) in [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")] {
            while n >= v {
                s.push_str(r);
                n -= v;
            }
        }
        s
    };
    for (i, numeral) in lexicon::ROMAN_NUMERALS.iter().enumerate() {
        assert_eq!(*numeral, spell(i + 1));
    }
}

/// `entre` before a spelled `treinta y uno` with no article after its
/// `y`: one day, the 31st, not the 30th and the 1st.
#[test]
fn entre_and_a_spelled_thirty_one_is_one_day() {
    assert_eq!(one("entre el treinta y uno de julio"), "treinta y uno de julio|date|XXXX-07-31|");
    assert_eq!(one("entre treinta y uno de julio"), "treinta y uno de julio|date|XXXX-07-31|");
    assert_eq!(one("entre el treinta y un de julio"), "treinta y un de julio|date|XXXX-07-31|");
    assert_eq!(one("entre el treinta y una de julio"), "treinta y una de julio|date|XXXX-07-31|");
    assert_eq!(one("entre el treinta y uno de julio de 2025"), "treinta y uno de julio de 2025|date|2025-07-31|");
    // `treinta y dos` is no day: the reading is the one with no `entre`.
    for garbage in ["treinta y dos de julio", "treinta y nueve de julio"] {
        assert_eq!(found(&format!("entre el {garbage}"), AT), found(garbage, AT), "{garbage}");
        assert_eq!(found(&format!("entre {garbage}"), AT), found(garbage, AT), "{garbage}");
    }
    // The 30th and the 31st are two days, and so are two 31sts.
    assert_eq!(
        one("entre el treinta y el treinta y uno de julio"),
        "entre el treinta y el treinta y uno de julio|daterange|(XXXX-07-30,XXXX-07-31,P1D)|"
    );
    assert_eq!(
        one("entre treinta y treinta y uno de julio"),
        "entre treinta y treinta y uno de julio|daterange|(XXXX-07-30,XXXX-07-31,P1D)|"
    );
    assert_eq!(
        one("entre treinta y uno y treinta y uno de julio"),
        "entre treinta y uno y treinta y uno de julio|daterange|(XXXX-07-31,XXXX-07-31,P0D)|"
    );
    // A digit 30 before `y uno` is no spelled number: the two days that
    // `el 30 y el 1` are.
    let reading = |text: &str| one(text).split_once('|').map(|(_, r)| r.to_owned());
    assert_eq!(reading("entre el 30 y uno de julio"), reading("entre el 30 y el 1 de julio"));
}
