//! Dates with times of day: `tomorrow 8:00am`, `9am on Tuesday`, `this
//! evening`, `tuesday in the morning`, `five-thirty tomorrow evening`;
//! the present (`now`); and points moved by a duration: `in 5 minutes`,
//! `2 days ago`, `3 days after January 12th`.

use turbo_analysis_layers::{Modifier, Portion, Relation, TimeGrain};

use crate::engine::{Ctx, Grammar, Item, Kind, Rule, node, opt_word, word};
use crate::lang::en::{ENGLISH, ORD_SCALE, ORD_SUFFIX, ORD_TENS, ORD_WORD, TENS};
use crate::time::TimeValue;
use crate::time::duration::{Duration, Unit};
use crate::time::spec::{Clock, DateSpec, HolidayOrRel, Part, Point, Shown, TimeOfDay, YearRef};
use crate::value::Value;

use super::clock::{is_meal, part};
use super::duration::duration_of;
use super::lexicon::rel;
use super::{
    BARE, CLOCK, DATE, DAYWORD, DPOINT, DT, DTP, DUR, ENGLISH_TIMES, HOL, MODED, MONTH, PART, PARTD, RELW,
    SHIFT_LENGTH, TONIGHT, WEEKDAY, clock_of, date_of, emit, emit_point, plain, r, term, tval,
};

/// A child's date when it names one day: `tomorrow`, `May 5`, `Friday`.
pub(crate) fn day_of(c: &Ctx<'_>, v: &Value) -> Option<DateSpec> {
    date_of(c, v).filter(|d| d.is_day())
}

/// A part of the day and its modifier: `in the morning`, `late evening`.
pub(crate) fn part_of(c: &Ctx<'_>, v: &Value) -> Option<(Part, Modifier)> {
    match tval(c, v)? {
        TimeValue::Point {
            point: Point { date: DateSpec::None, time: TimeOfDay::Part(p), shift }, modifier, ..
        } if shift.is_zero() && !is_meal(p) => Some((p, modifier)),
        _ => None,
    }
}

/// A day with a part of the day: `tomorrow night`, `tonight`.
pub(crate) fn day_part_of(c: &Ctx<'_>, v: &Value) -> Option<(DateSpec, Part)> {
    match plain(c, v)? {
        Point { date, time: TimeOfDay::Part(p), shift } if shift.is_zero() && date.is_day() => Some((date, p)),
        _ => None,
    }
}

pub(crate) fn at(c: &Ctx<'_>, date: DateSpec, k: Clock) -> Option<Value> {
    emit_point(c, Point { date, time: TimeOfDay::Clock(k), shift: Duration::ZERO })
}

pub(crate) fn b_date_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    at(c, day_of(c, &v[0])?, clock_of(c, v.last()?)?)
}

/// `July 14 around 3pm` in a query: the clock sits on that day, and
/// `around` stays approx, as `circa` does. See [`query_rule`].
fn at_approx(c: &Ctx<'_>, date: DateSpec, k: Clock) -> Option<Value> {
    emit(
        c,
        TimeValue::Point {
            point: Point { date, time: TimeOfDay::Clock(k), shift: Duration::ZERO },
            modifier: Modifier::relation(Relation::Approx),
            clip: false,
        },
    )
}

fn b_date_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    at_approx(c, day_of(c, &v[0])?, clock_of(c, v.last()?)?)
}

fn b_dtp_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (date, p) = day_part_of(c, &v[0])?;
    let k = clock_of(c, v.last()?)?;
    at_approx(c, date, k.with(p.meridiem(k.hour)))
}

pub(crate) fn b_clock_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    at(c, day_of(c, v.last()?)?, clock_of(c, &v[0])?)
}

/// A date and an hour with minutes, which stands as a time with no `at`:
/// `march eighteenth nine thirty`.
pub(crate) fn b_date_bare_minutes(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let k = clock_of(c, &v[1])?;
    (k.shown != Shown::Hour).then(|| at(c, day_of(c, &v[0])?, k))?
}

/// A clock in a day's part: `tonight at 1am`, `five-thirty tomorrow
/// evening`, `10, tonight`.
pub(crate) fn clock_in_day_part(c: &Ctx<'_>, dp: &Value, clock: &Value) -> Option<Value> {
    let (date, p) = day_part_of(c, dp)?;
    let k = clock_of(c, clock)?;
    at(c, date, k.with(p.meridiem(k.hour)))
}

pub(crate) fn b_dtp_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    clock_in_day_part(c, &v[0], v.last()?)
}

pub(crate) fn b_clock_dtp(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    clock_in_day_part(c, v.last()?, &v[0])
}

/// An hour before a day's part needs a comma (`10, tonight`); a time
/// with minutes does not (`five-thirty tomorrow evening`).
pub(crate) fn b_bare_dtp(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let comma = c.word(c.start + 1) == ",";
    (comma || clock_of(c, &v[0])?.shown != Shown::Hour).then(|| b_clock_dtp(v, c))?
}

pub(crate) fn day_part(c: &Ctx<'_>, date: DateSpec, p: Part, modifier: Modifier) -> Option<Value> {
    let point = Point { date, time: TimeOfDay::Part(p), shift: Duration::ZERO };
    emit(c, TimeValue::Point { point, modifier, clip: false })
}

pub(crate) fn b_date_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (p, m) = part_of(c, v.last()?)?;
    day_part(c, day_of(c, &v[0])?, p, m)
}

pub(crate) fn b_part_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (p, m) = part_of(c, &v[0])?;
    day_part(c, day_of(c, v.last()?)?, p, m)
}

pub(crate) fn rel_day(rel_v: &Value) -> Option<DateSpec> {
    let (n, kind) = term(rel_v);
    matches!(kind, rel::THIS | rel::NEXT | rel::LAST).then_some(DateSpec::Rel { grain: TimeGrain::Day, n: n as i16 })
}

/// A part of the day that a date or `this` can take: not a plural, not
/// a meal.
pub(crate) fn single_part(v: &Value) -> Option<Part> {
    (term(v).1 & super::PLURAL == 0).then(|| part(v).filter(|&p| !is_meal(p)))?
}

/// `this evening`, `last night`, `next morning`.
pub(crate) fn b_rel_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    day_part(c, rel_day(&v[0])?, single_part(&v[1])?, Modifier::NONE)
}

pub(crate) fn portion(c: &Ctx<'_>, v: &[Value], p: Portion) -> Option<Value> {
    let part = single_part(&v[1])?;
    if !matches!(part, Part::Dawn | Part::Morning | Part::Afternoon | Part::Evening | Part::Night) {
        return None;
    }
    day_part(c, rel_day(&v[0])?, part, Modifier::portion(p))
}

/// `early this evening`, `late this morning`.
pub(crate) fn b_early_rel_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    portion(c, v, Portion::Start)
}

pub(crate) fn b_late_rel_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    portion(c, v, Portion::End)
}

pub(crate) fn b_tonight(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).1 & TONIGHT != 0)
        .then(|| day_part(c, DateSpec::Rel { grain: TimeGrain::Day, n: 0 }, Part::Night, Modifier::NONE))?
}

/// `today pm`, `tomorrow am`: the afternoon or the morning.
pub(crate) fn b_day_ampm(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !matches!(day_of(c, &v[0])?, DateSpec::Rel { .. }) {
        return None;
    }
    let p = match c.word(c.end - 1) {
        "am" => Part::Morning,
        "pm" => Part::Afternoon,
        _ => return None,
    };
    day_part(c, day_of(c, &v[0])?, p, Modifier::NONE)
}

/// `Wednesday evening next week`.
pub(crate) fn b_weekday_part_week(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (wd, flags) = term(&v[0]);
    if flags & super::PLURAL != 0 {
        return None;
    }
    let weeks = match term(&v[2]).1 {
        rel::THIS => 0,
        rel::NEXT | rel::LAST => term(&v[2]).0 as i8,
        _ => return None,
    };
    day_part(c, DateSpec::WeekdayRel { weekday: wd as u8, weeks }, single_part(&v[1])?, Modifier::NONE)
}

pub(crate) fn b_now(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit_point(c, Point::time(TimeOfDay::Now))
}

// Shifts.

pub(crate) fn today() -> DateSpec {
    DateSpec::Rel { grain: TimeGrain::Day, n: 0 }
}

/// The point `length` away into the past or the future. A clock
/// measures from now, a calendar duration from today.
pub(crate) fn moved_from_now(length: Duration, past: bool) -> Point {
    let length = length.for_shift();
    let shift = if past { length.negated() } else { length };
    if shift.parts().iter().any(|(u, _)| u.is_clock()) {
        Point { time: TimeOfDay::Now, shift, ..Point::default() }
    } else {
        Point { date: today(), shift, ..Point::default() }
    }
}

/// A comparison on elapsed time reverses direction for a past shift.
/// A clock measures from now, a calendar duration from today. The day or
/// instant the move lands on is never in a strict head's bound: `more
/// than 3 days ago` is before it and `less than 3 days ago` after it.
/// `less than` is the window between that bound and now, clipped at the
/// reference: up to the end of today for a past calendar move, from
/// today or from now for a future one.
fn from_now(c: &Ctx<'_>, value: &Value, past: bool) -> Option<Value> {
    let TimeValue::Duration { length, modifier } = tval(c, value)? else { return None };
    let point = moved_from_now(length, past);
    if modifier.is_none() {
        return emit_point(c, point);
    }
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let relation = match (modifier.relation, past) {
        (Relation::More, true) | (Relation::Less, false) => Relation::Before,
        (Relation::Less, true) | (Relation::More, false) => Relation::After,
        _ => return None,
    };
    let clip = modifier.relation == Relation::Less;
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip })
}

pub(crate) fn b_in(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    from_now(c, v.last()?, false)
}

pub(crate) fn b_later(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    from_now(c, &v[0], false)
}

pub(crate) fn b_ago(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    from_now(c, &v[0], true)
}

/// Whether a comparator heads the duration this match starts with.
/// The words just before the match, oldest first, go through the one
/// cue table the query filter step uses, so every head it would carry
/// as an inequality on the duration is seen here too: a one word head
/// (`over`), a multi word head (`at least`, `no more than`, also with
/// a hyphen or an invisible separator between its words), and a head
/// that ends in the comparator link `than` or Spanish `de`, which the
/// duration rules also accept (`longer than`, `mas de` with its
/// accent). `within` with its optional `the next` is a range head of
/// its own. Sign lexemes are not words, so a sign before the duration
/// never reads as a word cue here: the signed bound rules state that
/// bound on the moved point itself.
fn compared_duration(c: &Ctx<'_>) -> bool {
    let mut words: Vec<&str> = Vec::new();
    let mut i = c.start;
    while i > 0 && words.len() < 3 {
        i -= 1;
        if c.lexeme(i).is_alnum() {
            let w = c.word(i);
            if w.chars().next().is_some_and(char::is_alphabetic) {
                words.push(w);
                continue;
            }
            break;
        }
        // A hyphen or an invisible separator can join the words of a
        // head. Any other punctuation ends the head.
        if !matches!(c.punct(i), Some('-' | '\u{200b}' | '\u{2060}' | '\u{feff}')) {
            break;
        }
    }
    words.reverse();
    if crate::time::comparison_cue(&words).is_some() {
        return true;
    }
    if matches!(
        words.as_slice(),
        [.., "than"]
            | [.., "within"]
            | [.., "within", "next"]
            | [.., "within", "the", "next"]
            | [.., "más" | "mas" | "menos", "de"]
    ) {
        return true;
    }
    // An unrecognized negated comparative (`no fewer`, `not higher`,
    // spaced or joined) heads the duration without a comparison the
    // table knows. It stays two readings, like the spaced forms the
    // query layer keeps apart, and its words are not dropped into a
    // moved end.
    unrecognized_negated_comparative(&words)
}

/// A comparative word an unrecognized `no`/`not` head can carry.
/// Recognized heads refuse the move before this list is asked, and
/// ordinary `no`/`not` prose (`no meetings`) is no comparative.
fn unrecognized_negated_comparative(words: &[&str]) -> bool {
    let Some(first) = words.first() else { return false };
    let joined = first.to_ascii_lowercase();
    let Some((_, rest)) = joined
        .strip_prefix("not")
        .map(|rest| ("not", rest))
        .or_else(|| joined.strip_prefix("no").map(|rest| ("no", rest)))
    else {
        return false;
    };
    let trimmed = rest.trim_start_matches(['\u{200b}', '\u{2060}', '\u{feff}', '-']);
    let comparative = if trimmed.is_empty() { words.get(1).copied().unwrap_or_default() } else { trimmed };
    comparative.bytes().all(|b| b.is_ascii_alphabetic())
        && matches!(
            comparative.to_ascii_lowercase().as_str(),
            "above"
                | "below"
                | "earlier"
                | "exceeding"
                | "fewer"
                | "greater"
                | "higher"
                | "larger"
                | "later"
                | "less"
                | "longer"
                | "more"
                | "over"
                | "shorter"
                | "smaller"
                | "under"
        )
}

/// A point moved from another: `3 days after January 12th`, `two weeks
/// before Christmas`.
pub(crate) fn shifted(c: &Ctx<'_>, d: Duration, base: &Value) -> Option<Value> {
    let TimeValue::Point { point: p, modifier, clip } = tval(c, base)? else { return None };
    let d = d.for_shift();
    // A day moves by days or longer: `3 minutes from today` is two
    // mentions.
    let clock = d.parts().iter().any(|(u, _)| u.is_clock());
    if !p.shift.is_zero() || p.date == DateSpec::None || (clock && p.time == TimeOfDay::None) {
        return None;
    }
    if modifier.is_none() && !clip {
        return emit_point(c, Point { shift: d, ..p });
    }
    // Moving the end of a day keeps that end on the day it lands on:
    // `3 days from the end of the day`. A clipped end portion is the
    // second half of a day (`late tomorrow`), not its last second, so
    // it does not move this way.
    let keep_end = !clip
        && modifier.relation == Relation::None
        && modifier.portion == Portion::End
        && p.date.is_day()
        && p.time == TimeOfDay::None
        && !clock;
    // A comparator heading the duration (`more than 3 days after`,
    // `over 3 days after`, `at least 3 days after`, `within 3 days
    // from`) bounds elapsed time. It is not a plain moved end, so
    // this rule leaves those words to their own mentions.
    let compared = compared_duration(c);
    if !keep_end || compared {
        return None;
    }
    emit(c, TimeValue::Point { point: Point { shift: d, ..p }, modifier, clip: false })
}

/// Words before a bare `day` that count it or pick one of many: `every
/// day before christmas` is each day until then, and `the last day before
/// christmas` or `3 day before` is no day right next to the date. The query
/// window takes them before `day before` and `day after` for that reason.
pub const PICKS_DAY: &[&str] = &[
    "every", "each", "all", "per", "a", "an", "one", "that", "this", "same", "any", "full", "whole", "entire", "more",
    "last", "first", "next", "previous", "final", "other", "another", "business", "work", "working", "school",
    "single", "no", "some", "which", "what",
];

/// Whether `word` before a bare `day` counts or picks it: a word of
/// [`PICKS_DAY`], `alternate` (`every alternate day`, as `every other
/// day`) or a spelled ordinal (`second day`, `twenty-first day`).
pub fn picks_day(word: &str) -> bool {
    PICKS_DAY.contains(&word)
        || word == "alternate"
        || ENGLISH.lexicon().lookup(word).iter().any(|e| matches!(e.dim, ORD_WORD | ORD_TENS | ORD_SCALE))
}

/// Whether the lexeme before the match counts or picks its `day`: a word
/// of [`picks_day`], a numeral (`3 day before`) or a glued ordinal suffix
/// (`2nd day before`). A hyphen or an invisible separator between the word
/// and `day` joins them (`any-day before christmas`), as in a compared
/// head. A hyphen after a day of the month is a range's instead (`december
/// 10 - day before christmas`, `december tenth-day before christmas`):
/// past one a numeral picks nothing, and an ordinal picks only when the
/// hyphen is closed on both sides and no month stands before the ordinal
/// (`december twenty-first-day before christmas` is a range too).
pub(super) fn day_is_picked(c: &Ctx<'_>) -> bool {
    let Some(mut p) = c.before() else { return false };
    let (mut dashed, mut closed) = (false, true);
    while let Some(sep) = c.punct(p).filter(|s| matches!(s, '-' | '\u{200b}' | '\u{2060}' | '\u{feff}')) {
        if sep == '-' {
            dashed = true;
            closed &= c.lexeme(p).glued && c.lexeme(p + 1).glued;
        }
        let Some(q) = p.checked_sub(1) else { return false };
        p = q;
    }
    let (lexeme, known) =
        (c.lexeme(p), |i: usize, dim| ENGLISH.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == dim));
    let suffix = lexeme.glued && known(p, ORD_SUFFIX);
    let ordinal = suffix || [ORD_WORD, ORD_TENS, ORD_SCALE].into_iter().any(|dim| known(p, dim));
    if lexeme.kind == Kind::Numeral || ordinal {
        let mut m = p.checked_sub(1 + usize::from(suffix));
        while let Some(i) = m.filter(|&i| c.is_punct(i, '-') || known(i, TENS)) {
            m = i.checked_sub(1);
        }
        let of_month = m.is_some_and(|i| ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH));
        return !dashed || (ordinal && closed && !of_month);
    }
    picks_day(c.word(p))
}

/// `day before christmas`, `day after labor day`: the day next to a day,
/// as with `the`, unless a word before `day` counts or picks it. Next to a
/// longer period (`day after next week`) the bare form is left to the
/// readings of `after` and `before`.
fn bare_adjacent_day(c: &Ctx<'_>, base: &Value, after: bool) -> Option<Value> {
    (!day_is_picked(c) && plain(c, base)?.date.is_day()).then(|| adjacent_day(c, base, after))?
}

/// Shifts count from the start of a period. Its preceding day is one
/// day back, and its following day starts one full calendar period ahead.
fn adjacent_day(c: &Ctx<'_>, base: &Value, after: bool) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let point = plain(c, base)?;
    let date = point.date;
    if date == DateSpec::None || !matches!(point.time, TimeOfDay::None | TimeOfDay::Clock(_)) {
        return None;
    }
    let (unit, count) = match date {
        _ if !after => (Unit::Day, -1),
        _ if date.is_day() => (Unit::Day, 1),
        DateSpec::Fortnight { .. } => (Unit::Week, 2),
        DateSpec::WorkWeek { .. } => (Unit::Day, 5),
        DateSpec::Rel { .. }
        | DateSpec::Cal { .. }
        | DateSpec::Week { .. }
        | DateSpec::Quarter { .. }
        | DateSpec::Half { .. }
        | DateSpec::Decade { .. }
        | DateSpec::Century { .. } => match date.grain()? {
            TimeGrain::Week => (Unit::Week, 1),
            TimeGrain::Weekend => (Unit::Day, 2),
            TimeGrain::Month => (Unit::Month, 1),
            TimeGrain::Quarter => (Unit::Month, 3),
            TimeGrain::Half => (Unit::Month, 6),
            TimeGrain::Year => (Unit::Year, 1),
            TimeGrain::Decade => (Unit::Year, 10),
            TimeGrain::Century => (Unit::Year, 100),
            _ => return None,
        },
        _ => return None,
    };
    shifted(c, Duration::units(unit, count)?, base)
}

pub(crate) fn b_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, duration_of(c, &v[0])?, v.last()?)
}

pub(crate) fn b_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, duration_of(c, &v[0])?.negated(), v.last()?)
}

fn with_shifted_weekday(c: &Ctx<'_>, wd_v: &Value, dt_v: &Value) -> Option<Value> {
    let (wd, flags) = term(wd_v);
    if flags & super::PLURAL != 0 {
        return None;
    }
    let p = plain(c, dt_v)?;
    if p.shift.is_zero() || p.time != TimeOfDay::None || p.shift.parts().iter().any(|(u, _)| u.is_clock()) {
        return None;
    }
    let base = match p.date {
        DateSpec::Rel { grain: TimeGrain::Day, n: 0 } => HolidayOrRel::Today,
        DateSpec::Cal { year: YearRef::Any, month: m @ 1.., day: d @ 1.., weekday: 0 } => {
            HolidayOrRel::MonthDay { month: m, day: d }
        }
        DateSpec::Holiday { holiday, year: YearRef::Any } => HolidayOrRel::Holiday(holiday),
        _ => return None,
    };
    emit_point(c, Point { date: DateSpec::ShiftedWeekday { base, weekday: wd as u8 }, ..p })
}

pub(crate) fn b_weekday_dt(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    with_shifted_weekday(c, &v[0], v.last()?)
}

pub(crate) fn b_dt_weekday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    with_shifted_weekday(c, v.last()?, &v[0])
}

/// A document rule as the query grammar reads it. Recognizers-Text reads
/// `tonight around 7` as a plain datetime, so the document rules build a
/// plain point; a query keeps `around` approx on the named grain.
pub(super) fn query_rule(rule: &Rule) -> Rule {
    let build: crate::engine::Build = match rule.name {
        "dt_date_around_clock" | "dt_date_around_bare" => b_date_around,
        "dt_dtp_around_clock" | "dt_dtp_around_bare" => b_dtp_around,
        "moded_until" | "moded_till" => super::range::b_until_period,
        "moded_by" => super::range::b_by_day,
        _ => return *rule,
    };
    Rule { build, ..*rule }
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    // A date and a clock time.
    rr("dt_date_clock", DT, &[node(DATE), opt_word(","), node(CLOCK)], b_date_clock),
    rr("dt_date_at_clock", DT, &[node(DATE), opt_word(","), word("at"), node(CLOCK)], b_date_clock),
    rr("dt_date_at_bare", DT, &[node(DATE), opt_word(","), word("at"), node(BARE)], b_date_clock),
    rr("dt_date_around_clock", DT, &[node(DATE), opt_word(","), word("around"), node(CLOCK)], b_date_clock),
    rr("dt_date_around_bare", DT, &[node(DATE), opt_word(","), word("around"), node(BARE)], b_date_clock),
    rr("dt_date_for_clock", DT, &[node(DATE), word("for"), node(CLOCK)], b_date_clock),
    rr("dt_date_sign_clock", DT, &[node(DATE), word("@"), node(CLOCK)], b_date_clock),
    rr("dt_date_dash_clock", DT, &[node(DATE), word("-"), node(CLOCK)], b_date_clock),
    rr("dt_date_bare", DT, &[node(DATE), node(BARE)], b_date_bare_minutes),
    rr("dt_clock_date", DT, &[node(CLOCK), opt_word(","), node(DATE)], b_clock_date),
    rr("dt_clock_on_date", DT, &[node(CLOCK), word("on"), node(DATE)], b_clock_date),
    // A clock in a day's part.
    rr("dt_dtp_clock", DT, &[node(DTP), opt_word("at"), node(CLOCK)], b_dtp_clock),
    rr("dt_dtp_at_bare", DT, &[node(DTP), word("at"), node(BARE)], b_dtp_clock),
    rr("dt_dtp_around_clock", DT, &[node(DTP), word("around"), node(CLOCK)], b_dtp_clock),
    rr("dt_dtp_around_bare", DT, &[node(DTP), word("around"), node(BARE)], b_dtp_clock),
    rr("dt_clock_dtp", DT, &[node(CLOCK), opt_word(","), node(DTP)], b_clock_dtp),
    rr("dt_bare_dtp", DT, &[node(BARE), opt_word(","), node(DTP)], b_bare_dtp),
    // A day and a part of it.
    rr("dtp_date_part", DTP, &[node(DATE), node(PARTD)], b_date_part),
    rr("dtp_part_date", DTP, &[node(PARTD), opt_word("of"), opt_word("on"), node(DATE)], b_part_date),
    rr("dtp_rel_part", DTP, &[node(RELW), node(PART)], b_rel_part),
    rr("dtp_early_rel_part", DTP, &[word("early"), node(RELW), node(PART)], b_early_rel_part),
    rr("dtp_late_rel_part", DTP, &[word("late"), node(RELW), node(PART)], b_late_rel_part),
    rr("dtp_later_rel_part", DTP, &[word("later"), node(RELW), node(PART)], b_late_rel_part),
    rr("dtp_tonight", DTP, &[node(DAYWORD)], b_tonight),
    rr("dtp_day_am", DTP, &[node(DATE), word("am")], b_day_ampm),
    rr("dtp_day_pm", DTP, &[node(DATE), word("pm")], b_day_ampm),
    rr("dtp_weekday_part_week", DTP, &[node(WEEKDAY), node(PART), node(RELW), word("week")], b_weekday_part_week),
    // The present.
    rr("dt_now", DT, &[word("now")], b_now),
    rr("dt_right_now", DT, &[word("right"), word("now")], b_now),
    rr("dt_at_the_moment", DT, &[word("at"), word("the"), word("moment")], b_now),
    rr("dt_at_the_minute", DT, &[word("at"), word("the"), word("minute")], b_now),
    rr("dt_at_present", DT, &[word("at"), word("present")], b_now),
    rr("dt_at_the_present_time", DT, &[word("at"), word("the"), word("present"), word("time")], b_now),
    rr("dt_at_this_time", DT, &[word("at"), word("this"), word("time")], b_now),
    // Shifts.
    rr("dt_in", DT, &[word("in"), node(SHIFT_LENGTH)], b_in),
    rr("dt_later", DT, &[node(SHIFT_LENGTH), word("later")], b_later),
    rr("dt_from_now", DT, &[node(SHIFT_LENGTH), word("from"), word("now")], b_later),
    rr("dt_ago", DT, &[node(SHIFT_LENGTH), word("ago")], b_ago),
    rr("dt_day_after_date", DT, &[word("the"), word("day"), word("after"), node(DPOINT)], |v, c| {
        adjacent_day(c, &v[0], true)
    }),
    rr("dt_day_before_date", DT, &[word("the"), word("day"), word("before"), node(DPOINT)], |v, c| {
        adjacent_day(c, &v[0], false)
    }),
    rr("dt_bare_day_after_date", DT, &[word("day"), word("after"), node(DPOINT)], |v, c| {
        bare_adjacent_day(c, &v[0], true)
    }),
    rr("dt_bare_day_before_date", DT, &[word("day"), word("before"), node(DPOINT)], |v, c| {
        bare_adjacent_day(c, &v[0], false)
    }),
    rr("dt_after", DT, &[node(SHIFT_LENGTH), word("after"), node(DATE)], b_after),
    rr("dt_from", DT, &[node(SHIFT_LENGTH), word("from"), node(DATE)], b_after),
    rr("dt_from_end", DT, &[node(SHIFT_LENGTH), word("from"), node(MODED)], b_after),
    rr("dt_after_end", DT, &[node(SHIFT_LENGTH), word("after"), node(MODED)], b_after),
    rr("dt_before", DT, &[node(SHIFT_LENGTH), word("before"), node(DATE)], b_before),
    rr("dt_after_hol", DT, &[node(SHIFT_LENGTH), word("after"), node(HOL)], b_after),
    rr("dt_before_hol", DT, &[node(SHIFT_LENGTH), word("before"), node(HOL)], b_before),
    rr("dt_weekday_shift", DT, &[node(WEEKDAY), opt_word(","), node(DT)], b_weekday_dt),
    rr("dt_shift_on_weekday", DT, &[node(DT), word("on"), node(WEEKDAY)], b_dt_weekday),
    // `from` moves a holiday forward as `after` does: `3 days from christmas`.
    rr("dt_from_hol", DT, &[node(DUR), word("from"), node(HOL)], b_after),
];
