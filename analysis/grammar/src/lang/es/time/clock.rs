//! Times of day: `7:56:30`, `5 p.m.`, `14h`, `siete y media`, `ocho y
//! veinte de la noche`, `seis menos cinco`, `8 menos cuarto`, `mediodía`,
//! and the parts of the day: `por la mañana`, `temprano en la mañana`,
//! `pasado el mediodía`.

use turbo_analysis_layers::Modifier;

use crate::engine::{Ctx, Item, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock as en;
use crate::lang::en::time::{clock_of, emit_clock, r, term};
use crate::time::spec::{Clock, Meridiem, Part, Shown};
use crate::value::Value;

use super::super::{INT, NUMERAL};
use super::{AMPM, ART, BARE, CLOCK, DE, DIG, OF_PART, PART, PARTD, after_article, counted_clock};

/// Reject the bare hour before it can form a clock, a dated clock or a
/// range. Rejecting only the full match would leave its first hour behind.
fn starts_count(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    if !after_article(c) {
        return false;
    }
    if counted_after(c, next) {
        return true;
    }
    // In a range the noun after the second number also qualifies the first.
    let Some(head) = c.start.checked_sub(2) else { return false };
    let bound = next + 2;
    bound < c.lexed.len()
        && matches!((c.word(head), c.word(next)), ("entre", "y" | "a" | "hasta") | ("de" | "desde", "a" | "hasta"))
        && matches!(c.word(next + 1), "la" | "las")
        && (c.raw(bound).bytes().all(|b| b.is_ascii_digit()) || super::counted_number(c, bound))
        && counted_after(c, bound + 1)
}

/// Whether a counted noun starts at `next`, the lexeme after an hour, or
/// after the hour's minutes: `dos personas`, `dos y media personas`,
/// `dos y treinta y cinco personas`.
fn counted_after(c: &Ctx<'_>, next: usize) -> bool {
    use crate::time::comparison::horizontal_gaps;

    let followed_by_noun = |end| {
        end < c.lexed.len()
            && super::counted_noun_follows(&Ctx { end, ..*c })
            && horizontal_gaps(&Ctx { end: end + 1, ..*c }, c.start)
    };
    if followed_by_noun(next) {
        return true;
    }
    if next + 2 >= c.lexed.len() {
        return false;
    }
    let minutes = next + 1;
    let tail = c.word(minutes);
    if !matches!(c.word(next), "y" | "menos")
        || !(matches!(tail, "media" | "cuarto") || super::counted_number(c, minutes))
    {
        return false;
    }
    let long = matches!(tail, "treinta" | "cuarenta" | "cincuenta")
        && minutes + 3 < c.lexed.len()
        && c.word(minutes + 1) == "y"
        && super::counted_number(c, minutes + 2);
    followed_by_noun(minutes + if long { 3 } else { 1 })
}

/// An hour in one or two digits; `00` alone names no hour.
fn b_bare_dig(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A zero amount makes no duration to outrank a bare `0`. Leave the
    // entire phrase to the hour rule so a date can still take midnight.
    if c.raw(c.start) == "0"
        && after_article(c)
        && let Some(unit) = c.after()
        && matches!(c.word(unit), "hora" | "horas" | "h")
    {
        let hours = Ctx { end: unit + 1, ..*c };
        if crate::time::comparison::horizontal_gaps(&hours, c.start) && super::counts_hours(&hours) {
            return None;
        }
    }
    (c.raw(c.start) != "00").then(|| en::b_bare_dig(v, c))?
}

/// A whole hour from 0 to 23 said with `h`, `hora` or `horas` after `a la`
/// or `a las`: `a las 14 horas` and `y las 14 h` are 14:00, but
/// `a las 24 horas` counts a day. The spaced `h` form also follows a
/// comparison sign (`<= las 3 h`); `hora`/`horas` after a sign stay on the
/// bare path, which keeps the signed quantity readings (`>= las 3 horas de
/// espera` counts hours) and the bare surface.
/// Where an event or a rate follows (`a las 2 horas de nacer`) the hours
/// are counted and no clock is made, unless a date, a day part or a
/// reading before the cue could take it in; the grammar's `keep` then
/// drops the clock alone.
fn b_hour_word(v: &[Value], c: &Ctx<'_>, signed_spaced_h: bool) -> Option<Value> {
    let i = c.start;
    let cue_ok = i >= 2
        && (matches!(c.word(i - 2), "a" | "y")
            || (signed_spaced_h
                && matches!(c.word(i - 2), "<" | ">" | "=" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")));
    if i < 2 || !cue_ok || !matches!(c.word(i - 1), "la" | "las") || term(&v[0]).0 > 23 || counted_clock(c) {
        return None;
    }
    en::b_bare_dig(v, c)
}

/// A half-past clock with an hour unit after a clock cue and article, as in
/// `hasta las 2 h y media` or `a las 2 horas y media`. `dura 2 h y media`
/// and `durante las 2 horas y media` stay durations.
fn b_hour_unit_half(v: &[Value], c: &Ctx<'_>, spaced_h: bool) -> Option<Value> {
    let i = c.start;
    if i < 2
        || !matches!(c.word(i - 1), "la" | "las")
        || !half_past_cue(c, i - 2)
        || term(&v[0]).0 > 23
        || (spaced_h && c.lexeme(i + 1).glued)
        || !crate::time::comparison::horizontal_gaps(c, i - 1)
        || counted_clock(c)
    {
        return None;
    }
    let hour = en::b_bare_dig(v, c)?;
    after(c, &hour, 30)
}

/// The clock cue at `cue` before `la`/`las` in a half-past clock. `de` is a
/// cue after a comparison (`antes de`, `después de`, `más tarde de`, `a
/// partir de`) or as the start of a range (`de las 2 h y media a las 4 h`);
/// `espera de las 2 h y media` counts hours.
fn half_past_cue(c: &Ctx<'_>, cue: usize) -> bool {
    match c.word(cue) {
        "de" => {
            cue.checked_sub(1).is_some_and(|w| matches!(c.word(w), "antes" | "despues" | "tarde" | "partir"))
                || (c.end < c.lexed.len() && matches!(c.word(c.end), "a" | "hasta"))
        }
        w => matches!(
            w,
            "a" | "desde"
                | "hasta"
                | "entre"
                | "y"
                | "que"
                | "como"
                | "<"
                | ">"
                | "="
                | "\u{2264}"
                | "\u{2265}"
                | "\u{2a7d}"
                | "\u{2a7e}"
        ),
    }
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
    rr("bare_dig", BARE, &[node(DIG)], |v, c| (!starts_count(c)).then(|| b_bare_dig(v, c))?),
    rr("bare_word", BARE, &[node(INT)], |v, c| (!starts_count(c)).then(|| en::b_bare_word(v, c))?),
    rr("bare_dot", BARE, &[node(NUMERAL)], en::b_bare_dot),
    // Clock times.
    rr("clock_hm", CLOCK, &[node(DIG), glued_word(":"), glued(DIG)], en::b_hm),
    rr("clock_hms", CLOCK, &[node(DIG), glued_word(":"), glued(DIG), glued_word(":"), glued(DIG)], en::b_hms),
    rr("clock_hhmm", CLOCK, &[node(DIG)], en::b_hhmm_zero),
    rr("clock_bare_ampm", CLOCK, &[node(BARE), node(AMPM)], en::b_clock_ampm),
    rr("clock_ampm", CLOCK, &[node(CLOCK), node(AMPM)], en::b_clock_ampm),
    rr("clock_bare_h", CLOCK, &[node(DIG), glued_word("h")], |v, c| {
        // `2h y media` belongs to the half-past rule, including when that
        // rule leaves a counted duration (`hasta las 2h y media de viaje`).
        if super::same_line_half_past(c, c.end - 1) {
            return None;
        }
        if c.start >= 2 && c.word(c.start - 2) == "a" && after_article(c) {
            crate::time::comparison::horizontal_gaps(c, c.start - 2).then(|| b_hour_word(v, c, false))?
        } else {
            b_bare_dig(v, c)
        }
    }),
    rr("clock_h", CLOCK, &[node(CLOCK), word("h")], |v, c| {
        crate::time::comparison::horizontal_gaps(c, c.end - 2).then_some(v[0])
    }),
    // In an explicit clock context, prefer the clock over an equal-span duration.
    r("clock_hour_word", CLOCK, 3, &[node(DIG), word("hora")], |v, c| b_hour_word(v, c, false)),
    r("clock_hours_word", CLOCK, 3, &[node(DIG), word("horas")], |v, c| b_hour_word(v, c, false)),
    r("clock_spaced_h", CLOCK, 3, &[node(DIG), word("h")], |v, c| {
        if c.lexeme(c.end - 1).glued || !crate::time::comparison::horizontal_gaps(c, c.start.checked_sub(2)?) {
            return None;
        }
        b_hour_word(v, c, true)
    }),
    r("clock_hour_y_media", CLOCK, 3, &[node(DIG), word("hora"), word("y"), word("media")], |v, c| {
        b_hour_unit_half(v, c, false)
    }),
    r("clock_hours_y_media", CLOCK, 3, &[node(DIG), word("horas"), word("y"), word("media")], |v, c| {
        b_hour_unit_half(v, c, false)
    }),
    r("clock_spaced_h_y_media", CLOCK, 3, &[node(DIG), word("h"), word("y"), word("media")], |v, c| {
        b_hour_unit_half(v, c, true)
    }),
    r("clock_glued_h_y_media", CLOCK, 3, &[node(DIG), glued_word("h"), word("y"), word("media")], |v, c| {
        b_hour_unit_half(v, c, false)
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
