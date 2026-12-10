//! Times of day: `7:56:30`, `5 p.m.`, `14h`, `siete y media`, `ocho y
//! veinte de la noche`, `seis menos cinco`, `8 menos cuarto`, `mediodía`,
//! and the parts of the day: `por la mañana`, `temprano en la mañana`,
//! `pasado el mediodía`.

use turbo_analysis_layers::Modifier;

use crate::engine::{Ctx, Grammar, Item, Kind, Node, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock as en;
use crate::lang::en::time::{clock_of, emit_clock, r, term};
use crate::time::spec::{Clock, Meridiem, Part, Shown};
use crate::value::Value;

use super::super::{INT, NUMERAL};
use super::{
    AMBIG, AMPM, ART, BARE, CLOCK, DE, DIG, HOLIDAY, MONTH, OF_PART, PART, PARTD, SEASON, SPANISH_TIMES, after_article,
    counted_clock, counts_hours,
};

/// An hour in one or two digits. `00` with no clock article names no hour.
/// Hour 24 with its unit (`24h`, `24 h`, `24 horas`) stays 24 (`T24`, end
/// of day); a bare `24` keeps the upstream midnight reading (`T00`). A
/// colon after it (`24:00`, `24:01`) is not this hour: those forms are
/// refused, not folded to `00`.
fn b_bare_dig(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A zero amount makes no duration to outrank a bare `0`. Leave the
    // entire phrase to the hour rule so a date can still take midnight.
    if matches!(c.raw(c.start), "0" | "00")
        && after_article(c)
        && let Some(unit) = c.after()
        && matches!(c.word(unit), "hora" | "horas" | "h")
    {
        let hours = Ctx { end: unit + 1, ..*c };
        if crate::time::comparison::horizontal_gaps(&hours, c.start) && super::counts_hours(&hours) {
            return None;
        }
    }
    if c.raw(c.start) == "00" && !after_article(c) {
        return None;
    }
    if term(&v[0]).0 == 24 {
        if hour_24_with_minutes(c) {
            return None;
        }
        if unit_follows_digit(c) {
            return end_of_day(v, c);
        }
    }
    en::b_bare_dig(v, c)
}

/// The end-of-day clock `T24` for hour 24 in one or two digits; `024h` is
/// no hour, as `014h` is none.
fn end_of_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if en::dig_len(&v[0]) > 2 {
        return None;
    }
    emit_clock(c, Clock::new(24, 0, 0, Shown::Hour, Meridiem::Day)?)
}

/// The hour unit (`h`, `hora`, `horas`) right after the digit at `c.start`,
/// glued or spaced: end-of-day hour 24 is the reading of the unit forms.
fn unit_follows_digit(c: &Ctx<'_>) -> bool {
    c.start + 1 < c.lexed.len() && matches!(c.word(c.start + 1), "h" | "hora" | "horas")
}

/// Hour 24 written with minutes or seconds: `24:00`, `24:01`, `24h01`,
/// `24 h 30`. A minute unit still counts (`24 horas 30 minutos`).
fn hour_24_with_minutes(c: &Ctx<'_>) -> bool {
    let colon = c.start + 1;
    if colon < c.lexed.len() && c.lexeme(colon).glued && c.is_punct(colon, ':') {
        return true;
    }
    let mut i = c.start + 1;
    if i < c.lexed.len() && matches!(c.word(i), "h" | "hora" | "horas") {
        i += 1;
    }
    if i >= c.lexed.len() || c.lexeme(i).kind != Kind::Numeral {
        return false;
    }
    let next = i + 1;
    next >= c.lexed.len() || !matches!(c.word(next), "minuto" | "minutos" | "min" | "m")
}

/// Whether a date or part of the day may follow `a las 24h` / `24 h` / `24 horas`.
/// A following numeral is minutes (`24h01`, `24 h 30`), not a date.
fn hour_24_follows(c: &Ctx<'_>) -> bool {
    let Some(a) = c.after() else { return false };
    if c.lexeme(a).kind == Kind::Numeral {
        return false;
    }
    matches!(c.word(a), "de" | "del" | "el" | "a" | ",") || !SPANISH_TIMES.lexicon().lookup(c.word(a)).is_empty()
}

/// Colon clocks. Hour 24 written with minutes or seconds (`24:00`, `24:01`,
/// `24:00:01`) is refused. The English builder would fold 24 to 0, which
/// names the start of the day.
fn b_colon(v: &[Value], c: &Ctx<'_>, shown: Shown) -> Option<Value> {
    let hour: u8 = en::digits(c, c.start)?.parse().ok()?;
    if hour == 24 {
        return None;
    }
    match shown {
        Shown::Second => en::b_hms(v, c),
        _ => en::b_hm(v, c),
    }
}

/// Whether `de` or `del` after an hour names a month, holiday or season
/// (`de mayo`, `de navidad`, `de verano`, `de enero de 2027`), which stays
/// beside the clock rather than counting elapsed hours from an event.
fn de_calendar_period(c: &Ctx<'_>) -> bool {
    let Some(a) = c.after() else { return false };
    if !matches!(c.word(a), "de" | "del") {
        return false;
    }
    let mut i = a + 1;
    if i < c.lexed.len() && matches!(c.word(i), "el" | "la" | "los" | "las") {
        i += 1;
    }
    if i >= c.lexed.len() {
        return false;
    }
    if c.word(i) == "año" && i + 1 < c.lexed.len() && c.word(i + 1) == "nuevo" {
        return true;
    }
    SPANISH_TIMES
        .lexicon()
        .lookup(c.word(i))
        .iter()
        .any(|e| matches!(e.dim, MONTH | HOLIDAY | SEASON) && e.flags & AMBIG == 0)
}

/// Whether an hour-word clock stands on its own: hour 24 must combine with a
/// date or day part, and counted hours stay durations unless `de` introduces
/// a month, holiday or season.
pub(super) fn keep_hour_word(node: &Node, c: &Ctx<'_>) -> bool {
    if clock_of(c, &node.value).is_some_and(|k| k.hour == 24) {
        return false;
    }
    !counts_hours(c) || de_calendar_period(c)
}

/// A whole hour from 0 to 23 said with `h`, `hora` or `horas` after `a la` or
/// `a las`: `a las 14 horas` is 14:00, while `a las 24 horas` alone counts a
/// day. Hour 24 still builds a clock (`T24`, end of day) when a date or part
/// of the day may follow; `keep` drops a standalone hour 24.
/// Where an event or a rate follows (`a las 2 horas de nacer`) the hours
/// are counted and no clock is made, unless a date, a day part or a
/// reading before `a las` could take it in; the grammar's `keep` then
/// drops the clock alone.
fn b_hour_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let i = c.start;
    let h = term(&v[0]).0;
    if i < 2 || c.word(i - 2) != "a" || !matches!(c.word(i - 1), "la" | "las") || h > 24 || counted_clock(c) {
        return None;
    }
    if h == 24 {
        if !hour_24_follows(c) {
            return None;
        }
        return end_of_day(v, c);
    }
    en::b_bare_dig(v, c)
}

/// A spelled count of minutes, 1 to 59.
fn minutes(v: &Value) -> Option<i64> {
    let n = v.num()?;
    (n.has(crate::value::flag::SPELLED) && !n.has(crate::value::flag::DIGITS)).then_some(())?;
    let m = n.value.to_i64()?;
    (1..60).contains(&m).then_some(m)
}

/// An hour and `m` minutes after it: `siete y media`.
fn after(c: &Ctx<'_>, v: &Value, m: i64) -> Option<Value> {
    en::minutes_past(c, m, v)
}

/// `m` minutes before an hour: `seis menos cinco` is 5:55.
fn before(c: &Ctx<'_>, v: &Value, m: i64) -> Option<Value> {
    let k = clock_of(c, v)?;
    if k.shown != Shown::Hour || !(1..60).contains(&m) {
        return None;
    }
    let hour = if k.hour == 0 { 23 } else { k.hour - 1 };
    // `1 menos cuarto` is 12:45; a known half stays the half of the hour
    // said.
    let hour = if hour == 0 && k.meridiem != Meridiem::Day { 12 } else { hour };
    let meridiem = if k.hour == 12 && k.meridiem == Meridiem::Pm { Meridiem::Am } else { k.meridiem };
    let meridiem = if hour > 12 { Meridiem::Day } else { meridiem };
    emit_clock(c, Clock::new(hour, (60 - m) as u8, 0, Shown::Minute, meridiem)?)
}

fn b_half(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    after(c, &v[0], 30)
}

fn b_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    after(c, &v[0], 15)
}

/// `una y veintidós`: minutes in words after `y`; small ones only after
/// `las`, as `dos y tres` more often counts.
fn b_and_minutes(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let m = minutes(&v[1])?;
    (m >= 10 || after_article(c)).then(|| after(c, &v[0], m))?
}

fn b_less_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    before(c, &v[0], 15)
}

fn b_less_minutes(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    before(c, &v[0], minutes(&v[1])?)
}

/// A clock and a part of the day said after it: `5 de la tarde`.
fn b_clock_of_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let k = en::clock_in_part(c, &v[0], &v[1])?;
    if k.hour > 12 && k.meridiem != Meridiem::Day {
        return None;
    }
    emit_clock(c, k)
}

/// A part of the day, from the `PART` term last among the children.
fn b_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::b_part_any(v, c)
}

fn b_afternoon(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::emit_part(c, Part::Afternoon, Modifier::NONE)
}

/// The end of a part of the day said as a reading: `al final del pasado
/// mediodía`, `más tarde pasado el mediodía`.
fn b_late_partd(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let p = en::part_value(c, v.last()?)?;
    if !matches!(p, Part::Dawn | Part::Morning | Part::Afternoon | Part::Evening | Part::Night) {
        return None;
    }
    en::emit_part(c, p, Modifier::portion(turbo_analysis_layers::Portion::End))
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    // Halves of the day.
    rr("ampm_am", AMPM, &[word("am")], en::b_am),
    rr("ampm_pm", AMPM, &[word("pm")], en::b_pm),
    rr("ampm_a_m", AMPM, &[word("a"), word("."), word("m"), opt_word(".")], en::b_am),
    rr("ampm_p_m", AMPM, &[word("p"), word("."), word("m"), opt_word(".")], en::b_pm),
    // Digits.
    rr("dig", DIG, &[node(NUMERAL)], en::b_dig),
    // Hours that need `las` before them.
    rr("bare_dig", BARE, &[node(DIG)], b_bare_dig),
    rr("bare_word", BARE, &[node(INT)], en::b_bare_word),
    rr("bare_dot", BARE, &[node(NUMERAL)], en::b_bare_dot),
    // Clock times.
    rr("clock_hm", CLOCK, &[node(DIG), glued_word(":"), glued(DIG)], |v, c| b_colon(v, c, Shown::Minute)),
    rr("clock_hms", CLOCK, &[node(DIG), glued_word(":"), glued(DIG), glued_word(":"), glued(DIG)], |v, c| {
        b_colon(v, c, Shown::Second)
    }),
    rr("clock_hhmm", CLOCK, &[node(DIG)], en::b_hhmm_zero),
    rr("clock_bare_ampm", CLOCK, &[node(BARE), node(AMPM)], en::b_clock_ampm),
    rr("clock_ampm", CLOCK, &[node(CLOCK), node(AMPM)], en::b_clock_ampm),
    rr("clock_bare_h", CLOCK, &[node(DIG), glued_word("h")], |v, c| {
        if c.start >= 2 && c.word(c.start - 2) == "a" && after_article(c) {
            crate::time::comparison::horizontal_gaps(c, c.start - 2).then(|| b_hour_word(v, c))?
        } else {
            b_bare_dig(v, c)
        }
    }),
    rr("clock_h", CLOCK, &[node(CLOCK), word("h")], |v, c| {
        crate::time::comparison::horizontal_gaps(c, c.end - 2).then_some(v[0])
    }),
    // In an explicit clock context, prefer the clock over an equal-span duration.
    r("clock_hour_word", CLOCK, 3, &[node(DIG), word("hora")], b_hour_word),
    r("clock_hours_word", CLOCK, 3, &[node(DIG), word("horas")], b_hour_word),
    r("clock_spaced_h", CLOCK, 3, &[node(DIG), word("h")], |v, c| {
        if c.lexeme(c.end - 1).glued || !crate::time::comparison::horizontal_gaps(c, c.start.checked_sub(2)?) {
            return None;
        }
        b_hour_word(v, c)
    }),
    rr("clock_en_punto", CLOCK, &[node(BARE), word("en"), word("punto")], en::b_same_clock),
    rr("clock_y_media", CLOCK, &[node(BARE), word("y"), word("media")], b_half),
    rr("clock_y_cuarto", CLOCK, &[node(BARE), word("y"), word("cuarto")], b_quarter),
    rr("clock_y_minutes", CLOCK, &[node(BARE), word("y"), node(INT)], b_and_minutes),
    rr("clock_word_minutes", CLOCK, &[node(INT), node(INT)], en::b_bare_word_minutes),
    rr("clock_menos_cuarto", CLOCK, &[node(BARE), word("menos"), word("cuarto")], b_less_quarter),
    rr("clock_menos_minutes", CLOCK, &[node(BARE), word("menos"), node(INT)], b_less_minutes),
    rr("clock_c_menos_cuarto", CLOCK, &[node(CLOCK), word("menos"), word("cuarto")], b_less_quarter),
    rr("clock_mediodia", CLOCK, &[word("mediodia")], en::b_noon),
    rr("clock_medio_dia", CLOCK, &[word("medio"), word("dia")], en::b_noon),
    rr("clock_medianoche", CLOCK, &[word("medianoche")], en::b_midnight),
    // Parts of the day.
    rr("of_part", OF_PART, &[node(DE), node(ART), node(PART)], b_part),
    rr("of_part_de", OF_PART, &[node(DE), node(PART)], b_part),
    rr("of_part_a_la", OF_PART, &[word("a"), word("la"), node(PART)], b_part),
    rr("partd_of", PARTD, &[node(OF_PART)], |v, _| Some(v[0])),
    rr("partd_por_la", PARTD, &[word("por"), word("la"), node(PART)], b_part),
    rr("partd_en_la", PARTD, &[word("en"), word("la"), node(PART)], b_part),
    rr("partd_madrugada", PARTD, &[word("madrugada")], |_, c| en::emit_part(c, Part::Dawn, Modifier::NONE)),
    rr("partd_early", PARTD, &[word("temprano"), word("en"), word("la"), node(PART)], en::b_early_part),
    rr("partd_later_en", PARTD, &[word("mas"), word("tarde"), word("en"), word("la"), node(PART)], en::b_late_part),
    rr("partd_later_por", PARTD, &[word("mas"), word("tarde"), word("por"), word("la"), node(PART)], en::b_late_part),
    rr("partd_end", PARTD, &[word("final"), word("de"), word("la"), node(PART)], en::b_late_part),
    rr("partd_afternoon", PARTD, &[word("pasado"), opt_word("el"), word("mediodia")], b_afternoon),
    rr("partd_afternoon_dia", PARTD, &[word("pasado"), opt_word("el"), word("medio"), word("dia")], b_afternoon),
    rr("partd_later_partd", PARTD, &[word("mas"), word("tarde"), node(PARTD)], b_late_partd),
    rr("partd_later_por_el", PARTD, &[word("mas"), word("tarde"), word("por"), word("el"), node(PARTD)], b_late_partd),
    rr("partd_end_partd", PARTD, &[word("final"), node(DE), node(PARTD)], b_late_partd),
    // A clock in a part of the day.
    rr("clock_of_part", CLOCK, &[node(BARE), node(OF_PART)], b_clock_of_part),
    rr("clock_c_of_part", CLOCK, &[node(CLOCK), node(OF_PART)], b_clock_of_part),
    rr("clock_part_at", CLOCK, &[node(PARTD), word("a"), word("las"), node(CLOCK)], en::b_part_clock),
    rr("clock_part_at_bare", CLOCK, &[node(PARTD), word("a"), word("las"), node(BARE)], en::b_part_clock),
];
