//! Recurrences: `weekly`, `every two days`, `once a week`, `every
//! Monday at 4pm`, `3pm each day`, `mornings`, `Tuesday afternoons`,
//! `19th of every month`.

use crate::engine::{Ctx, Grammar, Item, Rule, node, opt_word, word};
use crate::time::TimeValue;
use crate::time::duration::{Duration, MILLI, Unit};
use crate::time::spec::{DateSpec, Part, Point, Recurrence, TimeOfDay, YearRef};
use crate::value::Value;

use super::clock::part;
use super::duration::{length, unit_of};
use super::lexicon::NIGHT;
use super::{AMOUNT, CLOCK, MDAY, PART, PLURAL, SET, SETWORD, UNIT, WEEKDAY, clock_of, emit, r, term, tval};

pub(crate) fn set_of(c: &Ctx<'_>, v: &Value) -> Option<Recurrence> {
    match tval(c, v)? {
        TimeValue::Set(r) => Some(r),
        _ => None,
    }
}

pub(crate) fn emit_set(c: &Ctx<'_>, r: Recurrence) -> Option<Value> {
    emit(c, TimeValue::Set(r))
}

pub(crate) fn every(c: &Ctx<'_>, d: Duration) -> Option<Value> {
    emit_set(c, Recurrence::Every(d))
}

pub(crate) fn at(c: &Ctx<'_>, p: Point) -> Option<Value> {
    emit_set(c, Recurrence::At(p))
}

pub(crate) fn weekday_point(wd: u8) -> Point {
    Point::date(DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday: wd })
}

pub(crate) fn is_daily(r: Recurrence) -> bool {
    matches!(r, Recurrence::Every(d) if d.parts() == [(Unit::Day, MILLI)])
}

pub(crate) const UNITS: [Unit; 10] = [
    Unit::Year,
    Unit::Month,
    Unit::Week,
    Unit::Weekend,
    Unit::BusinessDay,
    Unit::Weekday,
    Unit::Day,
    Unit::Hour,
    Unit::Minute,
    Unit::Second,
];

/// A set word: its unit index and amount, `amount << 8 | unit`.
pub(crate) fn set_word(v: &Value) -> Option<(Unit, i32)> {
    let x = term(v).0;
    Some((*UNITS.get(usize::try_from(x & 255).ok()?)?, i32::try_from(x >> 8).ok()?))
}

pub(crate) fn b_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (u, milli) = set_word(&v[0])?;
    every(c, Duration::of(u, milli))
}

pub(crate) fn b_semi(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (u, milli) = set_word(&v[0])?;
    every(c, Duration::of(u, milli / 2))
}

pub(crate) fn b_bi(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (u, milli) = set_word(&v[0])?;
    (milli == MILLI).then(|| every(c, Duration::of(u, milli * 2)))?
}

/// `every day`, `each week`, `any weekend`; `every night` is the night.
pub(crate) fn b_every_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (_, flags) = term(&v[0]);
    if flags & NIGHT != 0 {
        return at(c, Point::time(TimeOfDay::Part(Part::Night)));
    }
    if flags & PLURAL != 0 {
        return None;
    }
    every(c, length(i64::from(MILLI), &v[0])?)
}

pub(crate) fn b_every_n_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    every(c, length(term(&v[0]).0, &v[1])?)
}

/// `every other day`, `every second week`: twice the unit.
pub(crate) fn b_every_other_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    every(c, length(i64::from(2 * MILLI), &v[0])?)
}

/// `weekends`: every weekend.
pub(crate) fn b_weekends(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (flags, (unit, _)) = (term(&v[0]).1, unit_of(&v[0])?);
    (flags & PLURAL != 0 && unit == Unit::Weekend).then(|| every(c, Duration::of(Unit::Weekend, MILLI)))?
}

/// `every Friday`; `every other Friday` has the same TIMEX3 value in
/// Recognizers-Text, which writes no interval for a weekday.
pub(crate) fn b_every_weekday(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    at(c, weekday_point(term(&v[0]).0 as u8))
}

/// A written calendar date takes its weekday with it, even when the
/// recurrence prefix is longer than the date.
fn weekday_has_date(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    let i = next + usize::from(c.is_punct(next, ','));
    if i + 1 >= c.lexed.len() || !crate::time::comparison::horizontal_gaps(&Ctx { end: i + 2, ..*c }, c.end - 1) {
        return false;
    }
    let month = |j| super::ENGLISH_TIMES.lexicon().lookup(c.word(j)).iter().find(|e| e.dim == super::MONTH);
    let (month, day) = if let Some(m) = month(i) {
        (m.value, i + 1)
    } else if let Some(m) = month(i + 1) {
        (m.value, i)
    } else {
        return false;
    };
    c.raw(day).parse::<i64>().is_ok_and(|d| d > 0 && super::date::cal(YearRef::Any, month, d, 0).is_some())
}

/// A weekday after "and" shares the preceding weekly schedule. An
/// intervening clause or a non-weekly interval starts a separate date.
fn b_coordinated(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let and = c.before()?;
    if c.word(and) != "and" {
        return None;
    }
    let is = |i, dim| super::ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == dim);
    let mut cue = and;
    // A week has at most seven distinct weekdays. Bound the lookback
    // even for a long list of unrelated dates joined by "and".
    for _ in 1..7 {
        let mut day = cue.checked_sub(1)?;
        if is(day, PART) {
            day = day.checked_sub(1)?;
        }
        if !is(day, WEEKDAY) {
            return None;
        }
        cue = day.checked_sub(1)?;
        if c.word(cue) != "and" {
            break;
        }
    }
    let start = match c.word(cue) {
        "every" | "each" => cue,
        "on" if cue >= 1 && c.word(cue - 1) == "weekly" => cue - 1,
        "on" if cue >= 2 && c.word(cue - 1) == "week" && matches!(c.word(cue - 2), "every" | "each") => cue - 2,
        "on" if cue >= 3
            && c.word(cue - 1) == "week"
            && c.word(cue - 2) == "a"
            && matches!(c.word(cue - 3), "once" | "one") =>
        {
            cue - 3
        }
        _ => return None,
    };
    crate::time::comparison::horizontal_gaps(c, start).then_some(())?;
    b_every_weekday(v, c)
}

fn b_set_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let Recurrence::At(p) = set_of(c, &v[0])? else { return None };
    if p.time != TimeOfDay::None || !matches!(p.date, DateSpec::Cal { weekday: 1..=7, day: 0, month: 0, .. }) {
        return None;
    }
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    at(c, Point { time: TimeOfDay::Part(super::compose::single_part(&v[1])?), ..p })
}

/// A single weekly interval can be expressed by the weekday pattern.
/// A longer interval would lose its count.
fn b_weekly_on(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let Recurrence::Every(interval) = set_of(c, &v[0])? else { return None };
    if interval.parts() != [(Unit::Week, MILLI)] || weekday_has_date(c) {
        return None;
    }
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    b_every_weekday(&v[1..], c)
}

pub(crate) fn b_weekdays(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (wd, flags) = term(&v[0]);
    (flags & PLURAL != 0).then(|| at(c, weekday_point(wd as u8)))?
}

/// A point of a set at a clock time: `every Monday at 4pm`, `every day
/// at 7:13 p.m.`, `every evening at 7:13 p.m.`.
pub(crate) fn with_clock(c: &Ctx<'_>, set: &Value, clock: &Value) -> Option<Value> {
    let k = clock_of(c, clock)?;
    let r = set_of(c, set)?;
    let p = match r {
        _ if is_daily(r) => Point::default(),
        Recurrence::At(p) => p,
        Recurrence::Every(_) => return None,
    };
    let k = match p.time {
        TimeOfDay::None => k,
        TimeOfDay::Part(part) => k.with(part.meridiem(k.hour)),
        _ => return None,
    };
    at(c, Point { time: TimeOfDay::Clock(k), ..p })
}

pub(crate) fn b_set_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    with_clock(c, &v[0], &v[1])
}

pub(crate) fn b_clock_set(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let r = set_of(c, &v[1])?;
    is_daily(r).then(|| with_clock(c, &v[1], &v[0]))?
}

/// A clock belongs to its own weekday. In `every Monday at 3pm and
/// Thursday`, only the recurrence carries over to Thursday. Use the
/// selected readings so all clock spellings and day parts behave alike.
pub(super) fn link_clocked_weekdays(
    text: &str,
    parser: &crate::engine::Parser,
    mentions: &mut [crate::engine::Mention],
) {
    use crate::time::comparison::{horizontal_gaps, horizontal_space};
    let weekday = |p: Point| {
        matches!(p.date, DateSpec::Cal { year: YearRef::Any, month: 0, day: 0, weekday: 1..=7 }) && p.shift.is_zero()
    };
    let mut previous_end = None;
    for m in mentions {
        let from = previous_end.take();
        let value = parser.times().get(&m.value);
        if let Some(TimeValue::Set(Recurrence::At(p))) = value
            && weekday(p)
            && matches!(p.time, TimeOfDay::Clock(_))
        {
            previous_end = Some(m.end as usize);
            continue;
        }
        let Some(end) = from else { continue };
        let Some(TimeValue::Point { point, modifier, clip: false }) = value else { continue };
        if !weekday(point)
            || !modifier.is_none()
            || !text[end..m.start as usize].trim_matches(horizontal_space).eq_ignore_ascii_case("and")
        {
            continue;
        }
        let node = &parser.chart().nodes[m.node as usize];
        let c = Ctx {
            text,
            lexed: parser.lexed(),
            times: parser.times(),
            chart: parser.chart(),
            start: node.start as usize,
            end: node.end as usize,
        };
        if horizontal_gaps(&c, c.start) {
            m.value = parser.times().intern(TimeValue::Set(Recurrence::At(point)));
            previous_end = Some(m.end as usize);
        }
    }
}

pub(crate) fn b_weekdays_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let (wd, flags) = term(&v[0]);
    if flags & PLURAL == 0 {
        return None;
    }
    let k = clock_of(c, &v[1])?;
    at(c, Point { time: TimeOfDay::Clock(k), ..weekday_point(wd as u8) })
}

pub(crate) fn b_every_part(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    at(c, Point::time(TimeOfDay::Part(part(&v[0])?)))
}

pub(crate) fn b_parts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (term(&v[0]).1 & PLURAL != 0).then(|| b_every_part(v, c))?
}

/// `Tuesday afternoons`.
pub(crate) fn b_weekday_parts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (wd, flags) = term(&v[0]);
    if flags & PLURAL != 0 || term(&v[1]).1 & PLURAL == 0 {
        return None;
    }
    at(c, Point { time: TimeOfDay::Part(part(&v[1])?), ..weekday_point(wd as u8) })
}

pub(crate) fn b_day_of_every_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let d = term(&v[0]).0 as u8;
    at(c, Point::date(DateSpec::Cal { year: YearRef::Any, month: 0, day: d, weekday: 0 }))
}

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    rr("set_word", SET, &[node(SETWORD)], b_word),
    rr("set_semi", SET, &[word("semi"), opt_word("-"), node(SETWORD)], b_semi),
    rr("set_bi", SET, &[word("bi"), opt_word("-"), node(SETWORD)], b_bi),
    rr("set_every_unit", SET, &[word("every"), node(UNIT)], b_every_unit),
    rr("set_each_unit", SET, &[word("each"), node(UNIT)], b_every_unit),
    rr("set_any_unit", SET, &[word("any"), node(UNIT)], b_every_unit),
    rr("set_every_n_unit", SET, &[word("every"), node(AMOUNT), node(UNIT)], b_every_n_unit),
    rr("set_each_n_unit", SET, &[word("each"), node(AMOUNT), node(UNIT)], b_every_n_unit),
    rr("set_every_other_unit", SET, &[word("every"), word("other"), node(UNIT)], b_every_other_unit),
    rr("set_every_alternate_unit", SET, &[word("every"), word("alternate"), node(UNIT)], b_every_other_unit),
    rr("set_every_second_unit", SET, &[word("every"), word("second"), node(UNIT)], b_every_other_unit),
    rr("set_once_a", SET, &[word("once"), word("a"), node(UNIT)], b_every_unit),
    rr("set_one_a", SET, &[word("one"), word("a"), node(UNIT)], b_every_unit),
    rr("set_weekends", SET, &[node(UNIT)], b_weekends),
    rr("set_every_weekday", SET, &[word("every"), node(WEEKDAY)], b_every_weekday),
    rr("set_every_other_weekday", SET, &[word("every"), word("other"), node(WEEKDAY)], b_every_weekday),
    rr("set_every_alternate_weekday", SET, &[word("every"), word("alternate"), node(WEEKDAY)], b_every_weekday),
    rr("set_every_second_weekday", SET, &[word("every"), word("second"), node(WEEKDAY)], b_every_weekday),
    rr("set_each_weekday", SET, &[word("each"), node(WEEKDAY)], b_every_weekday),
    rr("set_weekly_on", SET, &[node(SET), word("on"), node(WEEKDAY)], b_weekly_on),
    r("set_coordinated", SET, 1, &[node(WEEKDAY)], b_coordinated),
    rr("set_weekday_part", SET, &[node(SET), node(PART)], b_set_part),
    rr("set_weekdays", SET, &[node(WEEKDAY)], b_weekdays),
    rr("set_weekdays_clock", SET, &[node(WEEKDAY), opt_word("at"), node(CLOCK)], b_weekdays_clock),
    rr("set_clock", SET, &[node(SET), opt_word("at"), node(CLOCK)], b_set_clock),
    rr("set_clock_first", SET, &[node(CLOCK), node(SET)], b_clock_set),
    rr("set_every_part", SET, &[word("every"), node(PART)], b_every_part),
    rr("set_each_part", SET, &[word("each"), node(PART)], b_every_part),
    rr("set_parts", SET, &[node(PART)], b_parts),
    rr("set_weekday_parts", SET, &[node(WEEKDAY), node(PART)], b_weekday_parts),
    rr("set_day_of_every_month", SET, &[node(MDAY), word("of"), word("every"), word("month")], b_day_of_every_month),
    rr(
        "set_the_day_of_every_month",
        SET,
        &[word("the"), node(MDAY), word("of"), word("every"), word("month")],
        b_day_of_every_month,
    ),
];
