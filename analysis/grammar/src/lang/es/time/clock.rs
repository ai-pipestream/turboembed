//! Times of day: `7:56:30`, `5 p.m.`, `14h`, `siete y media`, `ocho y
//! veinte de la noche`, `seis menos cinco`, `8 menos cuarto`, `mediodía`,
//! and the parts of the day: `por la mañana`, `temprano en la mañana`,
//! `pasado el mediodía`.

use turbo_analysis_layers::Modifier;

use crate::engine::{Ctx, Grammar, Item, Kind, Node, Rule, glued, glued_word, node, opt_word, word};
use crate::lang::en::time::clock as en;
use crate::lang::en::time::{clock_of, emit_clock, r, term, tval};
use crate::time::spec::{Clock, Meridiem, Part, Shown};
use crate::value::Value;

use super::super::{INT, NUMERAL};
use super::spelled_hour::{b_bare_word, bare_count, counted_word, counts_above_twelve};
use super::{
    AMBIG, AMPM, ART, BARE, CLOCK, DE, DIG, HOLIDAY, MONTH, OF_PART, PART, PARTD, SEASON, SPANISH_TIMES, after_article,
    counted_clock, counts_hours,
};

/// Reject the bare hour before it can form a clock, a dated clock or a
/// range. Rejecting only the full match would leave its first hour behind.
fn starts_count(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    if !after_article(c) {
        return false;
    }
    if counted_after(c, c.start, next) {
        return true;
    }
    // In a range the word after the second number also qualifies the first.
    let bound = next + 2;
    if bound >= c.lexed.len() || !matches!(c.word(next + 1), "la" | "las") {
        return false;
    }
    // A query can omit the opening `de` of `de las ocho a las veinte semanas`.
    let between = c.word(next) == "y" && c.start >= 2 && c.word(c.start - 2) == "entre";
    (between || matches!(c.word(next), "a" | "hasta"))
        && (counts_above_twelve(c, bound)
            || (c.raw(bound).bytes().all(|b| b.is_ascii_digit()) || super::counted_number(c, bound))
                && counted_after(c, bound, bound + 1))
}

/// Whether a counted noun agreeing with the hour at `hour`, or a percent,
/// starts at `next`, the lexeme after that hour, or after its minutes:
/// `dos personas`, `dos y media personas`, `dos y treinta y cinco
/// personas`, `tres por ciento`.
fn counted_after(c: &Ctx<'_>, hour: usize, next: usize) -> bool {
    use crate::time::comparison::horizontal_gaps;

    // Check units directly after the number. After minutes they can
    // finish a clock instead: "a las cinco y veinte minutos".
    let followed_by_noun = |noun| {
        noun < c.lexed.len()
            && (super::counted_noun_at(c, hour, noun)
                || super::percent_at(c, noun)
                || (noun == next && bare_count(c, noun)))
            && horizontal_gaps(&Ctx { end: noun + 1, ..*c }, c.start)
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

/// An hour in one or two digits. `00` with no clock article names no hour.
/// Hour 24 with its unit (`24h`, `24 h`, `24 horas`) stays 24 (`T24`, end
/// of day); a bare `24` keeps the upstream midnight reading (`T00`). A
/// colon after it (`24:00`, `24:01`) is not this hour: the colon rules
/// read exact `24:00` and refuse the rest.
fn b_bare_dig(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A zero amount makes no duration to outrank a bare `0`. Leave the
    // entire phrase to the hour rule so a date can still take midnight.
    if matches!(c.raw(c.start), "0" | "00")
        && after_article(c)
        && let Some(unit) = c.after()
        && is_hour_unit(c.word(unit))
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

/// The hour unit after a clock's digits: `h`, `hora`, `horas`, or the
/// abbreviations `hrs` and `hs` of `horas`.
pub(super) fn is_hour_unit(word: &str) -> bool {
    matches!(word, "h" | "hora" | "horas" | "hrs" | "hs")
}

/// The hour unit (`h`, `hora`, `horas`) right after the digit at `c.start`,
/// glued or spaced: end-of-day hour 24 is the reading of the unit forms.
fn unit_follows_digit(c: &Ctx<'_>) -> bool {
    c.start + 1 < c.lexed.len() && is_hour_unit(c.word(c.start + 1))
}

/// Hour 24 written with minutes or seconds: `24:00`, `24:01`, `24h01`,
/// `24 h 30`. A minute unit still counts (`24 horas 30 minutos`).
fn hour_24_with_minutes(c: &Ctx<'_>) -> bool {
    let colon = c.start + 1;
    if colon < c.lexed.len() && c.lexeme(colon).glued && c.is_punct(colon, ':') {
        return true;
    }
    let mut i = c.start + 1;
    if i < c.lexed.len() && is_hour_unit(c.word(i)) {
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

/// Whether a weekday, a month, a holiday or a day word comes right before
/// the cue of `a las 24h` (`el lunes a las 24h`, `2026-05-15 a las 24h`),
/// and no half goes on past the unit (`24 horas y media`).
fn date_precedes(c: &Ctx<'_>) -> bool {
    let Some(day) = c.start.checked_sub(3) else { return false };
    let year = c.word(day).len() == 4 && c.word(day).bytes().all(|b| b.is_ascii_digit());
    let day = if year && day >= 2 && matches!(c.word(day - 1), "de" | "del") { day - 2 } else { day };
    let names = |i: usize, dims: &[crate::engine::Dim]| {
        SPANISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| dims.contains(&e.dim))
    };
    // The last figure of a date in digits, or the day after a weekday:
    // `2026-05-15`, `15/05/2026`, `el lunes 20`.
    let figure = day >= 1
        && c.lexeme(day).kind == Kind::Numeral
        && (c.lexeme(day).glued && matches!(c.word(day - 1), "-" | "/") || names(day - 1, &[super::WEEKDAY]));
    let half = |a: usize| c.word(a) == "y" && a + 1 < c.lexed.len() && matches!(c.word(a + 1), "media" | "cuarto");
    !c.after().is_some_and(half)
        && c.word(c.start - 2) == "a"
        && crate::time::comparison::horizontal_gaps(c, day)
        && (figure || names(day, &[super::WEEKDAY, MONTH, HOLIDAY, super::DAYWORD]))
}

/// Colon clocks. Exact `24:00` and `24:00:00` keep the upstream midnight
/// reading (`T00:00`), which signed query bounds rely on (`> las 24:00`).
/// Hour 24 with a minute or second past zero (`24:01`, `24:00:01`) is
/// refused: the English builder would fold it to `00:01`. `24:00` is no
/// clock inside `24:00:01` either.
fn b_colon(v: &[Value], c: &Ctx<'_>, shown: Shown) -> Option<Value> {
    let hour: u8 = en::digits(c, c.start)?.parse().ok()?;
    let zero = |i: usize| en::digits(c, i).is_some_and(|d| d == "00");
    let glued = |i: usize| i < c.lexed.len() && c.lexeme(i).glued;
    let seconds_follow = glued(c.start + 3) && c.is_punct(c.start + 3, ':') && glued(c.start + 4);
    let midnight = match shown {
        Shown::Second => zero(c.start + 2) && zero(c.start + 4),
        _ => zero(c.start + 2) && !seconds_follow,
    };
    if hour == 24 && !midnight {
        return None;
    }
    match shown {
        Shown::Second => en::b_hms(v, c),
        _ => en::b_hm(v, c),
    }
}

/// A glued hour and minutes: `15h30`, `9h05`, `07h30`. The same clock as
/// `15:30`: the hour in one or two digits, the minutes in two, the half of
/// the day left open under 13. Hour 24 with minutes stays refused
/// (`24h01`, `24h30`), as the colon rules refuse it, and a minute unit
/// after the minutes (`15h30min`) stays a duration. So does a length
/// that the next words count (`las 2h30 de vuelo`, `2h10 de duración`),
/// as in `a las 2 horas de nacer`.
fn b_glued_hm(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let hour = en::digits(c, c.start)?;
    if hour.len() > 2 {
        return None;
    }
    let minute = en::digits(c, c.start + 2)?;
    if minute.len() != 2 {
        return None;
    }
    let (h, m): (u8, u8) = (hour.parse().ok()?, minute.parse().ok()?);
    if h == 24 {
        return None;
    }
    let unit = c.start + 3;
    if unit < c.lexed.len() && c.lexeme(unit).glued && matches!(c.word(unit), "m" | "min" | "minuto" | "minutos") {
        return None;
    }
    // `antes` opens a new phrase after hour and minutes, as `después`
    // does (`a las 15h30 antes de la cena`), and counts no hours.
    let antes = unit < c.lexed.len() && c.word(unit) == "antes";
    if !antes && super::counted_after(c, unit - 1) {
        return None;
    }
    en::hm(c, i64::from(h), i64::from(m), 0, Shown::Minute)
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
    !counts_hours(c) || de_calendar_period(c) || super::compose::numbered_day_apart(c)
}

/// A whole hour from 0 to 23 said with `h`, `hora` or `horas` after `a la`
/// or `a las`: `a las 14 horas` and `y las 14 h` are 14:00, while
/// `a las 24 horas` alone counts a day. Hour 24 still builds a clock
/// (`T24`, end of day) when a date or part of the day may follow; `keep`
/// drops a standalone hour 24. The spaced `h` form also follows a
/// comparison sign (`<= las 3 h`); `hora`/`horas` after a sign stay on the
/// bare path, which keeps the signed quantity readings (`>= las 3 horas de
/// espera` counts hours) and the bare surface.
/// Where an event or a rate follows (`a las 2 horas de nacer`) the hours
/// are counted and no clock is made, unless a date, a day part or a
/// reading before the cue could take it in; the grammar's `keep` then
/// drops the clock alone.
fn b_hour_word(v: &[Value], c: &Ctx<'_>, signed_spaced_h: bool) -> Option<Value> {
    let i = c.start;
    let h = term(&v[0]).0;
    let cue_ok = i >= 2
        && (matches!(c.word(i - 2), "a" | "y")
            || (signed_spaced_h
                && matches!(c.word(i - 2), "<" | ">" | "=" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")));
    if i < 2 || !cue_ok || !matches!(c.word(i - 1), "la" | "las") || h > 24 || counted_clock(c) {
        return None;
    }
    if h == 24 {
        if !hour_24_follows(c) && !date_precedes(c) {
            return None;
        }
        return end_of_day(v, c);
    }
    en::b_bare_dig(v, c)
}

/// A dotted clock said with its hour unit after `a la` or `a las`: `a las
/// 15.30 horas` and `a las 15.30 hrs` are 15:30, where the number alone
/// would amount 15.3 hours. With no such cue, or where the hours are
/// counted (`a las 15.30 horas de viaje`), the length keeps the phrase.
fn b_dot_hour_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let i = c.start;
    if i < 2
        || !matches!(c.word(i - 2), "a" | "y")
        || !matches!(c.word(i - 1), "la" | "las")
        || !crate::time::comparison::horizontal_gaps(c, i - 2)
        || counted_clock(c)
    {
        return None;
    }
    en::b_bare_dot(v, c)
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
pub(super) fn half_past_cue(c: &Ctx<'_>, cue: usize) -> bool {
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
/// `las`, as `dos y tres` more often counts. After an hour above twelve
/// said in words, a unit right after the minutes takes the count (`a las
/// quince y veinte minutos` is an hour and a duration, as `a las 15 y 20
/// minutos` is), and so does any other counted word (`hasta las trece y
/// catorce semanas`), so no clock is made. An hour up to twelve keeps its
/// minutes: `a las cinco y veinte minutos` is 5:20.
fn b_and_minutes(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let m = minutes(&v[1])?;
    let counted = unit_follows(c) || c.after().is_some_and(|n| counted_word(c, n));
    if counted && spelled_above_twelve(c, &v[0]) {
        return None;
    }
    (m >= 10 || after_article(c)).then(|| after(c, &v[0], m))?
}

/// Whether an hour or minute unit follows the match: it counts the number
/// before it rather than naming a clock (`veinte y cinco horas`).
fn unit_follows(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|n| matches!(c.word(n), "hora" | "horas" | "h" | "minuto" | "minutos" | "min" | "m"))
}

/// Whether the hour `v` at the start of the match is one above twelve
/// said in words, which reads on the 24-hour clock.
fn spelled_above_twelve(c: &Ctx<'_>, v: &Value) -> bool {
    c.lexeme(c.start).kind == Kind::Word && clock_of(c, v).is_some_and(|k| k.meridiem == Meridiem::Day)
}

fn b_less_quarter(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    before(c, &v[0], 15)
}

fn b_less_minutes(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    before(c, &v[0], minutes(&v[1])?)
}

/// A clock and a part of the day said after it: `5 de la tarde`.
/// A clock in a `por la` part of the day: `a las 3 por la tarde` keeps
/// its clock, as the `de la` sibling does. Only a plain part composes
/// one; `mas tarde por la ...` and the other readings keep their own
/// mentions.
fn b_clock_por_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    use turbo_analysis_layers::Modifier;
    match tval(c, v.last()?) {
        Some(crate::time::spec::TimeValue::Point { modifier, clip: false, .. }) if modifier == Modifier::NONE => {}
        _ => return None,
    }
    b_clock_of_part(&[v[0], *v.last()?], c)
}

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
    // The undotted spaced form, as in `las 3 p m` and `las tres a m`.
    rr("ampm_a_m_words", AMPM, &[word("a"), word("m")], en::b_am),
    rr("ampm_p_m_words", AMPM, &[word("p"), word("m")], en::b_pm),
    // Digits.
    rr("dig", DIG, &[node(NUMERAL)], en::b_dig),
    // Hours that need `las` before them.
    rr("bare_dig", BARE, &[node(DIG)], |v, c| (!starts_count(c)).then(|| b_bare_dig(v, c))?),
    rr("bare_word", BARE, &[node(INT)], |v, c| (!starts_count(c)).then(|| b_bare_word(v, c))?),
    rr("bare_dot", BARE, &[node(NUMERAL)], en::b_bare_dot),
    // Clock times.
    rr("clock_hm", CLOCK, &[node(DIG), glued_word(":"), glued(DIG)], |v, c| b_colon(v, c, Shown::Minute)),
    rr("clock_hms", CLOCK, &[node(DIG), glued_word(":"), glued(DIG), glued_word(":"), glued(DIG)], |v, c| {
        b_colon(v, c, Shown::Second)
    }),
    rr("clock_glued_hm", CLOCK, &[node(DIG), glued_word("h"), glued(DIG)], b_glued_hm),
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
    r("clock_hrs_word", CLOCK, 3, &[node(DIG), word("hrs")], |v, c| b_hour_word(v, c, false)),
    r("clock_hs_word", CLOCK, 3, &[node(DIG), word("hs")], |v, c| b_hour_word(v, c, false)),
    // `a las 15.30 horas` is 15:30, never 15.3 hours.
    r("clock_dot_hora", CLOCK, 3, &[node(NUMERAL), word("hora")], b_dot_hour_word),
    r("clock_dot_horas", CLOCK, 3, &[node(NUMERAL), word("horas")], b_dot_hour_word),
    r("clock_dot_h", CLOCK, 3, &[node(NUMERAL), word("h")], b_dot_hour_word),
    r("clock_dot_hrs", CLOCK, 3, &[node(NUMERAL), word("hrs")], b_dot_hour_word),
    r("clock_dot_hs", CLOCK, 3, &[node(NUMERAL), word("hs")], b_dot_hour_word),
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
    r("clock_hrs_y_media", CLOCK, 3, &[node(DIG), word("hrs"), word("y"), word("media")], |v, c| {
        b_hour_unit_half(v, c, false)
    }),
    r("clock_hs_y_media", CLOCK, 3, &[node(DIG), word("hs"), word("y"), word("media")], |v, c| {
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
    // `a las 3 por la tarde` keeps its clock in the part of the day, as
    // the `de la` sibling does; `por la` alone still stands apart.
    rr("clock_por_part", CLOCK, &[node(BARE), node(PARTD)], b_clock_por_part),
    rr("clock_c_por_part", CLOCK, &[node(CLOCK), node(PARTD)], b_clock_por_part),
    rr("clock_part_at", CLOCK, &[node(PARTD), word("a"), word("las"), node(CLOCK)], en::b_part_clock),
    rr("clock_part_at_bare", CLOCK, &[node(PARTD), word("a"), word("las"), node(BARE)], en::b_part_clock),
];
