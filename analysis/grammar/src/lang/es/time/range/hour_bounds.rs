//! Clock bounds of Spanish ranges: the article and unit of an hour bound
//! (`las 9 horas`, `la una`), and whether the two bounds of a clock range
//! are said alike (`de las 5 a las 7`).

use crate::engine::Ctx;
use crate::lang::en::time::range as en;
use crate::lang::en::time::{emit_clock, term};
use crate::time::spec::{Clock, Meridiem, Shown};
use crate::value::Value;

fn hour_unit(word: &str) -> bool {
    matches!(word, "hora" | "horas" | "h" | "hrs" | "hs")
}

/// The article and unit make a range endpoint. Outside a range this
/// reading cannot turn `de las 9 horas de viaje` into a clock.
pub(in crate::lang::es::time) fn b_hour_bound(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(c.word(c.start), "la" | "las")
        || !matches!(c.word(c.before()?), "de" | "desde" | "entre" | "a" | "hasta" | "y")
        || crate::lang::en::time::clock::dig_len(&v[1]) > 2
        || term(&v[1]).0 > 23
        || c.lexeme(c.end - 1).glued
        || part_follows(c)
        || super::super::same_line_half_past(c, c.end - 1)
    {
        return None;
    }
    let hour = term(&v[1]).0 as u8;
    // An end bound `las 2 horas` after `9 de la mañana` can still be
    // 14:00, as `las 2` is; the range reads it against its start.
    let end = matches!(c.word(c.before()?), "a" | "hasta" | "y");
    let padded = crate::lang::en::time::clock::dig_len(&v[1]) == 2 && hour < 10;
    let meridiem = if end && (1..=12).contains(&hour) && !padded { Meridiem::Unknown } else { Meridiem::Day };
    emit_clock(c, Clock::new(hour, 0, 0, Shown::Hour, meridiem)?)
}

/// `las 2 h de la tarde` is a clock with its part of the day, which the
/// clock rules read; an hour bound would leave the part to the range.
fn part_follows(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|de| part_at(c, de))
}

/// Whether `de la tarde` (or another part of the day) starts at `de`.
fn part_at(c: &Ctx<'_>, de: usize) -> bool {
    de + 2 < c.lexed.len()
        && c.word(de) == "de"
        && matches!(c.word(de + 1), "la" | "las")
        && matches!(c.word(de + 2), "mañana" | "manana" | "tarde" | "noche" | "madrugada")
}

/// Whether an event counts the whole hours of a `desde` or `hasta` bound
/// with its unit at `unit` (`hasta las 2 horas de la cirugía`). An hour
/// past noon, a noun for the day (`de ese día`, `del mismo día`, `de la
/// víspera`, `de un lunes`) and a bare `de` (`de Madrid`, `de madrid`,
/// `de viaje`) keep the clock of a notice: `hasta las 20 horas de ese día`.
fn event_counts(c: &Ctx<'_>, unit: usize) -> bool {
    if !c.word(unit - 1).parse::<u8>().is_ok_and(|hour| hour <= 12) || !super::super::counted_after(c, unit) {
        return false;
    }
    let mut i = unit + 2;
    if i > c.lexed.len() || !matches!(c.word(unit + 1), "de" | "del") {
        return true;
    }
    const DETERMINERS: &[&str] = &[
        "el",
        "la",
        "ese",
        "esa",
        "este",
        "esta",
        "aquel",
        "aquella",
        "mismo",
        "misma",
        "primer",
        "primera",
        "cada",
        "dicho",
        "dicha",
        "propio",
        "propia",
        "segundo",
        "tercer",
        "cuarto",
        "quinto",
        "sexto",
        "todos",
        "los",
        "las",
        "esos",
        "dichos",
        "ambos",
        "cualquier",
        "un",
        "una",
        "unos",
        "unas",
    ];
    // A bare `de` goes on to a place or a kind of hours, not to an event.
    if c.word(unit + 1) == "de" && !(i < c.lexed.len() && DETERMINERS.contains(&c.word(i))) {
        return false;
    }
    // A noun for the day anywhere in the next words keeps the clock,
    // whatever stands before it: `del séptimo día`, `del primer lunes`.
    let day = |i: usize| {
        matches!(
            c.word(i),
            "día"
                | "dia"
                | "días"
                | "dias"
                | "víspera"
                | "vispera"
                | "jornada"
                | "fecha"
                | "fin"
                | "semana"
                | "mes"
                | "feriado"
                | "festivo"
                | "feriados"
                | "festivos"
        ) || day_name(c.word(i))
    };
    if (i..c.lexed.len().min(unit + 6)).any(day) {
        return false;
    }
    // A query window can end before the noun, at a determiner or at a
    // number said in words (`del séptimo`).
    while i < c.lexed.len() && i < unit + 5 && (DETERMINERS.contains(&c.word(i)) || number_word(c.word(i))) {
        i += 1;
    }
    i < c.lexed.len() && EVENTS.contains(&c.word(i).strip_suffix('s').unwrap_or(c.word(i)))
}

/// Events whose hours are counted. Any other noun keeps the clock (`del
/// turno`, `del cierre`, `de la capital`).
const EVENTS: &[&str] = &[
    "accidente",
    "administración",
    "administracion",
    "admisión",
    "admision",
    "alta",
    "anestesia",
    "cesárea",
    "cesarea",
    "cirugía",
    "cirugia",
    "exposición",
    "exposicion",
    "extracción",
    "extraccion",
    "infarto",
    "ingesta",
    "ingreso",
    "intervención",
    "intervencion",
    "intervencione",
    "inyección",
    "inyeccion",
    "inyeccione",
    "lesión",
    "lesion",
    "lesione",
    "nacimiento",
    "operación",
    "operacion",
    "operacione",
    "parto",
    "procedimiento",
    "toma",
    "trasplante",
    "traumatismo",
    "vacunación",
    "vacunacion",
];

/// A number or an ordinal said in words.
fn number_word(word: &str) -> bool {
    use crate::engine::Grammar as _;
    super::super::SPANISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim.0 < crate::lang::es::DIMS)
}

/// A weekday, a month or a holiday: `de un lunes`, `del pasado julio`.
fn day_name(word: &str) -> bool {
    use crate::engine::Grammar as _;
    let entries = super::super::SPANISH_TIMES.lexicon().lookup(word);
    entries.iter().any(|e| [super::super::WEEKDAY, super::super::MONTH, super::super::HOLIDAY].contains(&e.dim))
}

/// A comparison or range cannot stop just before the unit in `las 9 horas`.
/// A lone bound after `desde` or `hasta` is still a clock (`hasta las 14
/// horas`), unless the other bound with its own unit is next to it or the
/// words after the unit count its hours (`hasta las 2 horas de la
/// cirugía`).
pub(in crate::lang::es::time) fn unit_follows(c: &Ctx<'_>) -> bool {
    let Some(unit) = c.after().filter(|&i| hour_unit(c.word(i))) else { return false };
    // `las 2 h de la tarde` is read by the clock rules, as on its own.
    if part_at(c, unit + 1) {
        return false;
    }
    // `2h y media` is one half-past clock, or a duration when the hours
    // are counted. A bare `hasta las 2` must not outrank that reading.
    if super::super::same_line_half_past(c, unit) {
        return true;
    }
    // Only digits can be a bound with its unit, and only an hour is one
    // (`b_hour_bound`).
    let digits = |i: usize| (c.word(i).len() <= 2).then(|| c.word(i).parse::<u8>().ok()).flatten();
    if digits(unit - 1).is_none() {
        return false;
    }
    let hour = |i: usize| digits(i).is_some_and(|h| h <= 23);
    // Without an article no hour bound can take the unit in: `de 9 a 14 h`.
    let article = |i: usize| matches!(c.word(i), "la" | "las");
    if !article(c.start) && !c.before().is_some_and(article) {
        return false;
    }
    let Some(before) = c.before() else { return true };
    let Some(cue) = (if matches!(c.word(before), "la" | "las") { before.checked_sub(1) } else { Some(before) }) else {
        return true;
    };
    // The other bound only counts when the whole range is on one line,
    // where it can form (`paired`).
    let one_line = |from: usize, to: usize| {
        to < c.lexed.len()
            && (from..to).all(|i| {
                c.text[c.lexeme(i).end as usize..c.lexeme(i + 1).start as usize]
                    .chars()
                    .all(crate::time::comparison::horizontal_space)
            })
    };
    // The word after the unit joins the bounds; `y` does after `entre`.
    let joins = |and: bool| {
        unit + 1 < c.lexed.len() && (matches!(c.word(unit + 1), "a" | "hasta") || (and && c.word(unit + 1) == "y"))
    };
    match c.word(cue) {
        "desde" => {
            let join = unit + 1;
            let end = if join + 1 < c.lexed.len() && article(join + 1) { join + 2 } else { join + 1 };
            (hour(unit - 1) && join < c.lexed.len() && matches!(c.word(join), "hasta" | "a") && one_line(cue, end))
                || event_counts(c, unit)
        }
        // `desde las 9 horas hasta las 14 horas`: the start is a bound with
        // its unit, not a count of hours or a clock (`9 horas hasta las 14 horas`).
        "hasta" => {
            cue >= 4
                && hour_unit(c.word(cue - 1))
                && !c.lexeme(cue - 1).glued
                && hour(cue - 2)
                && article(cue - 3)
                && matches!(c.word(cue - 4), "de" | "desde" | "entre")
                && one_line(cue - 4, unit)
                || event_counts(c, unit)
        }
        // The start of a range: its join comes after the unit.
        "de" | "entre" if hour(unit - 1) && joins(c.word(cue) == "entre") => true,
        // The end of a range: the start comes before the join.
        "a" | "y" if cue >= 1 && (hour_unit(c.word(cue - 1)) || hour(cue - 1)) => true,
        // After any other cue a lone bound is a clock as well (`antes de
        // las 19 h`), unless the words after the unit count its hours
        // (`después de las 9 horas de viaje`).
        _ => super::super::counted_after(c, unit),
    }
}

pub(in crate::lang::es::time) fn both_hour_bounds(c: &Ctx<'_>) -> bool {
    let Some(start) = (c.start..c.end - 1).find(|&i| hour_unit(c.word(i))) else { return false };
    // Two joined units are clocks, never counts: `de 9h a 14h de verano`.
    hour_unit(c.word(c.end - 1)) && !(c.lexeme(start).glued && c.lexeme(c.end - 1).glued)
}

/// Whether a clock range says its bounds alike: `a las` in the middle
/// (`5 a las 7`) wants `las` or a `de` before the start, as in `de las 5
/// a las 7`; otherwise the `a las` starts a time of its own.
fn paired(c: &Ctx<'_>) -> bool {
    // Only a range whose start names its unit (`las 9 horas`) keeps to
    // one line.
    // That is the start bound: the unit comes before the word that joins
    // the bounds.
    let unit_bound = |i: usize| hour_unit(c.word(i)) && !c.lexeme(i).glued && matches!(c.word(i - 2), "la" | "las");
    let join = (c.start + 1..c.end).find(|&i| matches!(c.word(i), "a" | "hasta" | "y")).unwrap_or(c.end);
    if (c.start + 2..join).any(unit_bound) && !crate::time::comparison::horizontal_gaps(c, c.start) {
        return false;
    }
    if matches!(c.word(c.start), "las" | "la" | "de" | "desde" | "entre")
        || (c.word(c.start) == "a" && c.start + 1 < c.end && c.word(c.start + 1) == "partir")
        || super::super::after_article(c)
    {
        return true;
    }
    !(c.start..c.end.saturating_sub(1)).any(|i| c.word(i) == "a" && matches!(c.word(i + 1), "las" | "la"))
}

pub(in crate::lang::es::time) fn b_trange(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    paired(c).then(|| en::b_trange(v, c))?
}

pub(in crate::lang::es::time) fn b_lrange(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    paired(c).then(|| en::b_lrange(v, c))?
}
