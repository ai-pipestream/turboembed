//! Dates with times of day: `tomorrow 8:00am`, `9am on Tuesday`, `this
//! evening`, `tuesday in the morning`, `five-thirty tomorrow evening`;
//! the present (`now`); and points moved by a duration: `in 5 minutes`,
//! `2 days ago`, `3 days after January 12th`.

use turbo_analysis_layers::{Modifier, Portion, Relation, TimeGrain};

use crate::engine::{Ctx, Item, Rule, node, opt_word, word};
use crate::time::TimeValue;
use crate::time::duration::{Duration, Unit};
use crate::time::spec::{Clock, DateSpec, HolidayOrRel, Part, Point, Shown, TimeOfDay, YearRef};
use crate::value::Value;

use super::clock::{is_meal, part};
use super::duration::duration_of;
use super::lexicon::rel;
use super::{
    BARE, CLOCK, DATE, DAYWORD, DPOINT, DT, DTP, DUR, HOL, PART, PARTD, RELW, TONIGHT, WEEKDAY, clock_of, date_of,
    emit, emit_point, plain, r, term, tval,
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

/// A comparison on elapsed time reverses direction for a past shift.
/// A clock measures from now, a calendar duration from today.
fn from_now(c: &Ctx<'_>, value: &Value, past: bool) -> Option<Value> {
    let TimeValue::Duration { length, modifier } = tval(c, value)? else { return None };
    let d = if past { length.negated() } else { length };
    let clock = d.parts().iter().any(|(u, _)| u.is_clock());
    let point = if clock {
        Point { time: TimeOfDay::Now, shift: d, ..Point::default() }
    } else {
        Point { date: today(), shift: d, ..Point::default() }
    };
    if modifier.is_none() {
        return emit_point(c, point);
    }
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let relation = match (modifier.relation, past) {
        (Relation::More, true) | (Relation::Less, false) => Relation::Before,
        (Relation::Less, true) if !clock => Relation::Since,
        (Relation::Less, true) | (Relation::More, false) => Relation::After,
        _ => return None,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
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

/// A plain point moved by `d`: `the day after christmas` is christmas
/// moved by a day.
fn shifted(c: &Ctx<'_>, d: Duration, base: &Value) -> Option<Value> {
    let p = plain(c, base)?;
    // A day moves by days or longer.
    let clock = d.parts().iter().any(|(u, _)| u.is_clock());
    if !p.shift.is_zero() || p.date == DateSpec::None || (clock && p.time == TimeOfDay::None) {
        return None;
    }
    emit_point(c, Point { shift: d, ..p })
}

/// A point moved after or before another, which may be a day already
/// moved, a clock or a part of a day, as `moved_point` moves it: `3 hours
/// after today` is 03:00 today, `3 days after 2 days ago` is tomorrow, `3
/// hours after 5pm` is 20:00 and `3 hours after tomorrow morning` is
/// 11:00 tomorrow. Hours from a day followed by a part of it do not move
/// from the day's 00:00: the day and the part are one point, which the
/// rules for a part of a day move.
fn moved(c: &Ctx<'_>, d: Duration, base: &Value) -> Option<Value> {
    if d.parts().iter().any(|(unit, _)| unit.is_clock()) && super::range::part_of_day_follows(c) {
        return None;
    }
    emit_point(c, super::range::moved_point(plain(c, base)?, &d)?)
}

/// Whether `v` is a point at a part of a day (`tomorrow morning`,
/// `tonight`), which the rules for a day, a holiday or a clock do not take.
pub(crate) fn part_of_day(c: &Ctx<'_>, v: &Value) -> bool {
    plain(c, v).is_some_and(|p| matches!(p.time, TimeOfDay::Part(_)))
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

pub(crate) fn b_moved_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?, v.last()?)
}

pub(crate) fn b_moved_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    moved(c, duration_of(c, &v[0])?.negated(), v.last()?)
}

/// `N from <point>`, moved as `after` moves it, unless one of the range
/// connectors `to` follows: `3 hours from 5pm to 7pm` is a length and a
/// range.
pub(crate) fn moved_from(v: &[Value], c: &Ctx<'_>, to: &[&str]) -> Option<Value> {
    if c.after().is_some_and(|i| to.contains(&c.word(i))) {
        return None;
    }
    b_moved_after(v, c)
}

const TO_WORDS: &[&str] = &["to", "-", "\u{2013}", "~", "till", "til", "until", "through", "thru"];

fn b_moved_from(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    moved_from(v, c, TO_WORDS)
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
    rr("dt_in", DT, &[word("in"), node(DUR)], b_in),
    rr("dt_later", DT, &[node(DUR), word("later")], b_later),
    rr("dt_from_now", DT, &[node(DUR), word("from"), word("now")], b_later),
    rr("dt_ago", DT, &[node(DUR), word("ago")], b_ago),
    rr("dt_day_after_date", DT, &[word("the"), word("day"), word("after"), node(DPOINT)], |v, c| {
        adjacent_day(c, &v[0], true)
    }),
    rr("dt_day_before_date", DT, &[word("the"), word("day"), word("before"), node(DPOINT)], |v, c| {
        adjacent_day(c, &v[0], false)
    }),
    rr("dt_after", DT, &[node(DUR), word("after"), node(DATE)], b_moved_after),
    rr("dt_from", DT, &[node(DUR), word("from"), node(DATE)], b_moved_from),
    rr("dt_before", DT, &[node(DUR), word("before"), node(DATE)], b_moved_before),
    rr("dt_after_hol", DT, &[node(DUR), word("after"), node(HOL)], b_moved_after),
    rr("dt_before_hol", DT, &[node(DUR), word("before"), node(HOL)], b_moved_before),
    rr("dt_from_hol", DT, &[node(DUR), word("from"), node(HOL)], b_moved_from),
    rr("dt_after_dt", DT, &[node(DUR), word("after"), node(DT)], b_moved_after),
    rr("dt_before_dt", DT, &[node(DUR), word("before"), node(DT)], b_moved_before),
    rr("dt_from_dt", DT, &[node(DUR), word("from"), node(DT)], b_moved_from),
    rr("dt_after_clock", DT, &[node(DUR), word("after"), node(CLOCK)], b_moved_after),
    rr("dt_before_clock", DT, &[node(DUR), word("before"), node(CLOCK)], b_moved_before),
    rr("dt_from_clock", DT, &[node(DUR), word("from"), node(CLOCK)], b_moved_from),
    rr("dt_after_part", DT, &[node(DUR), word("after"), node(DPOINT)], |v, c| {
        part_of_day(c, v.last()?).then(|| b_moved_after(v, c))?
    }),
    rr("dt_before_part", DT, &[node(DUR), word("before"), node(DPOINT)], |v, c| {
        part_of_day(c, v.last()?).then(|| b_moved_before(v, c))?
    }),
    rr("dt_from_part", DT, &[node(DUR), word("from"), node(DPOINT)], |v, c| {
        part_of_day(c, v.last()?).then(|| b_moved_from(v, c))?
    }),
    rr("dt_weekday_shift", DT, &[node(WEEKDAY), opt_word(","), node(DT)], b_weekday_dt),
    rr("dt_shift_on_weekday", DT, &[node(DT), word("on"), node(WEEKDAY)], b_dt_weekday),
];
