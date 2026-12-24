use crate::engine::Grammar;
use crate::time::duration::Unit;

use super::suffix::{bound_takes_earlier, bound_takes_later, is_possessive_after};
use super::*;

// Stretches from the reference.

pub(in crate::lang) fn direction(rel_v: &Value) -> Option<bool> {
    match term(rel_v).1 {
        rel::NEXT | rel::COMING | rel::UPCOMING => Some(true),
        rel::LAST | rel::PAST => Some(false),
        _ => None,
    }
}

pub(in crate::lang) fn next(c: &Ctx<'_>, forward: bool, d: Duration, align: TimeGrain) -> Option<Value> {
    let length = if forward { d } else { d.negated() };
    emit(c, TimeValue::range(Range::Next { length, align }))
}

pub(in crate::lang) fn align_of(unit: &Value, d: &Duration) -> Option<TimeGrain> {
    match unit_grain(unit) {
        Some(g @ (TimeGrain::Quarter | TimeGrain::Decade)) => Some(g),
        _ => d.finest().map(crate::time::resolve::unit_grain),
    }
}

/// `next 3 days`, `last 2 quarters`, `past two quarters`.
pub(in crate::lang) fn b_next_n(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let d = length(term(&v[1]).0, &v[2])?;
    next(c, direction(&v[0])?, d, align_of(&v[2], &d)?)
}

/// `5 coming minutes`, `10 previous weeks`.
pub(in crate::lang) fn b_n_next(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if term(&v[2]).1 & crate::lang::en::time::PLURAL == 0 {
        return None;
    }
    let d = length(term(&v[0]).0, &v[2])?;
    next(c, direction(&v[1])?, d, align_of(&v[2], &d)?)
}

pub(in crate::lang) fn b_next_dur(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let d = duration_of(c, &v[1])?;
    next(c, direction(&v[0])?, d, crate::time::resolve::unit_grain(d.finest()?))
}

/// `next hour`, `last minute`.
pub(in crate::lang) fn b_next_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let d = length(i64::from(MILLI), &v[1])?;
    if term(&v[1]).1 & crate::lang::en::time::PLURAL != 0 || !d.parts().iter().all(|(u, _)| u.is_clock()) {
        return None;
    }
    next(c, direction(&v[0])?, d, crate::time::resolve::unit_grain(d.finest()?))
}

pub(in crate::lang) fn b_within(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    emit(c, TimeValue::range(Range::Within { length: duration_of(c, v.last()?)? }))
}

/// Keep the explicit conjunction in one range so resolution can reject the mixed units.
/// A paragraph break leaves the two durations as separate mentions. A clock
/// length that already holds three parts cannot grow, so one clock unit stands
/// in for it: the match still covers the whole conjunction and still fails.
pub(in crate::lang) fn b_within_clock_working_days(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.has_paragraph_break() {
        return None;
    }
    let [.., clock, days] = v else { return None };
    let clock = duration_of(c, clock)?;
    let days = duration_of(c, days)?;
    if !clock.parts().iter().all(|(unit, _)| unit.is_clock())
        || !matches!(days.parts(), [(Unit::BusinessDay | Unit::Weekday, _)])
    {
        return None;
    }
    let length = clock.plus(&days).or_else(|| {
        let (unit, n) = *clock.parts().iter().find(|(unit, _)| unit.is_clock())?;
        Duration::of(unit, n).plus(&days)
    })?;
    emit(c, TimeValue::range(Range::Within { length }))
}

/// `within the next hour and 2 days`: the bare unit is one of itself.
pub(in crate::lang) fn b_within_unit_dur(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if c.has_paragraph_break() {
        return None;
    }
    let d = length(i64::from(MILLI), &v[0])?.plus(&duration_of(c, &v[1])?)?;
    emit(c, TimeValue::range(Range::Within { length: d }))
}

/// `point` moved by `d`, or `None` when the move has no start. A day,
/// one already moved by whole days (`2 days ago`) included, moves from its
/// 00:00 when `d` counts hours, minutes or seconds, and a part of a day
/// moves by a length with those units from the start of the part
/// (`length_start`), days before them included: `3 days and 2 hours after
/// tomorrow morning` is one move, not `3 days` and a move by the hours.
/// A clock or `now` moves from itself. A calendar length moves `now` from
/// today, as `1 month from now` does, so `1 month after now` is the day it
/// lands on and not a month from then. A clock with no date moves only
/// by clock units: `3 days after 5pm` names no day.
pub(super) fn moved_point(point: Point, d: &Duration) -> Option<Point> {
    if super::moved_day::moves_from_now(point, d) {
        return Some(Point { shift: *d, ..Point::time(TimeOfDay::Now) });
    }
    let point = super::moved_day::landed(point);
    let clock_length = d.parts().iter().any(|(unit, _)| unit.is_clock());
    let clock_only = d.parts().iter().all(|(unit, _)| unit.is_clock());
    let whole_days = point.shift.parts().iter().all(|(unit, _)| !unit.is_clock());
    // A part with no date starts a length of under a day, whichever way it runs.
    let size = if d.millis() < 0 { d.negated() } else { *d };
    let start = match point.time {
        TimeOfDay::None if point.date.is_day() && whole_days => super::for_length::length_start(point, d)?,
        TimeOfDay::Part(_) if whole_days && clock_length => super::for_length::length_start(point, &size)?,
        TimeOfDay::None if point.date != DateSpec::None && point.shift.is_zero() && !clock_length => point,
        TimeOfDay::Clock(_) if point.date == DateSpec::None => {
            if !point.shift.is_zero() || !clock_only {
                return None;
            }
            point
        }
        TimeOfDay::Now if point.date == DateSpec::None && point.shift.is_zero() && !clock_length => {
            Point { date: crate::lang::en::time::compose::today(), time: TimeOfDay::None, ..point }
        }
        TimeOfDay::Clock(_) | TimeOfDay::Now => point,
        TimeOfDay::None | TimeOfDay::Part(_) => return None,
    };
    // A move from a point not yet moved keeps its written units, zero
    // ones too: `0 days before christmas` still says which way it moves.
    let shift = if point.shift.is_zero() { *d } else { point.shift.then(d)? };
    Some(Point { shift, ..start })
}

// Modifiers.

pub(super) fn relate(c: &Ctx<'_>, v: &Value, relation: Relation) -> Option<Value> {
    let value = tval(c, v)?;
    if let TimeValue::Range { range, modifier } = value {
        // A counted stretch from the reference (`next 3 days`, `within 2
        // hours`) takes the bound, as a point does; a range with a bound
        // or any other range keeps its own reading.
        let counted = matches!(range, Range::Next { .. } | Range::Within { .. });
        if !(counted && modifier.is_none()) {
            return None;
        }
        return emit(c, TimeValue::Range { range, modifier: Modifier::relation(relation) });
    }
    let TimeValue::Point { point, modifier, clip } = value else { return None };
    if bare_unit_goes_on(point.date, c) {
        return None;
    }
    // A clipped day is still a whole part of it (`after late tomorrow`);
    // a clipped week, month or year stops at the reference.
    let clip = clip && !point.date.is_day();
    if modifier.relation != Relation::None || clip || modifier.portion == Portion::Undefined || open_day(point.date) {
        return None;
    }
    let portion = if relation == Relation::Approx { Portion::Whole } else { modifier.portion };
    if relation == Relation::Approx && modifier.portion != Portion::Whole {
        return None;
    }
    emit(c, TimeValue::Point { point, modifier: Modifier { relation, portion }, clip: false })
}

pub(in crate::lang) fn b_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Before)
}

pub(in crate::lang) fn b_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::After)
}

/// `no later than 3pm`, `no-later-than 3pm`, `no later-than 3pm`.
pub(super) fn b_no_later_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, past_cue_hyphen(c, c.start)?)?;
    b_before(v, c)
}

/// `earlier than 3pm`, `earlier-than 3pm`.
pub(super) fn b_earlier_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    if bound_takes_earlier(c) {
        return None;
    }
    b_before(v, c)
}

/// `later than 3pm`, `later-than 3pm`.
pub(super) fn b_later_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    if bound_takes_later(c) {
        return None;
    }
    b_after(v, c)
}

/// A bound after a comparison sign (`> 3pm`, `>= las 15:00`), built only
/// when [`crate::time::comparison::is_time_comparison`] accepts the sign, so
/// a parent rule (`moded_date`: `monday >\n3pm`, `lunes\n> las 15:00`)
/// cannot wrap a sign that compares nothing, and not before a point
/// that [`article_declines`].
pub(in crate::lang) fn signed_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    (crate::time::comparison::is_time_comparison(c) && !article_declines(v, c)).then(|| bound(v, c))?
}

pub(in crate::lang) fn b_since(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Since)
}

pub(in crate::lang) fn b_until(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Until)
}

/// The query builder for `until`, `till`, `hasta` and `tot`: a whole
/// period is taken in up to its end, as a range ending
/// there is (`until july 20`, `hasta julio`, `tot morgen`, `until 2 days
/// from now`). A clock, a move with a clock part or an edge (`until 3 hours
/// from now`, `until the start of next week`) stays a bound at its start.
pub(in crate::lang) fn b_until_period(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let value = v.last()?;
    let weekday_after = tval(c, value).is_some_and(|time| {
        let TimeValue::Point { point, .. } = time else { return false };
        matches!(point.date, DateSpec::WeekdayRel { .. } | DateSpec::Cal { weekday: 1..=7, .. })
            && c.after().is_some_and(|a| c.word(a) == "after" && c.joins_previous(a))
    });
    if weekday_after {
        return relate(c, value, Relation::Before);
    }
    relate(c, value, bounds::DateCue::Until.relation(c, value)?)
}

/// The query builder for `by`: a day, named, relative or moved (`by friday`,
/// `by tomorrow`, `by 2 days from now`), is taken in up to its end; a longer
/// period (`by next week`, `by july`) or a clock stays a deadline before it.
pub(in crate::lang) fn b_by_day(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let value = v.last()?;
    relate(c, value, bounds::DateCue::By.relation(c, value)?)
}

/// Whether a point names a whole calendar period: a date with no clock, no
/// clock part in its move, no portion and no clip (`None` inside if not).
/// Inside, whether that period is one day: a day named or counted (`friday`,
/// `tomorrow`), or any date moved by whole days or longer (`2 weeks from
/// today`), which lands on one day.
pub(super) fn whole_date(c: &Ctx<'_>, v: &Value) -> Option<Option<bool>> {
    let TimeValue::Point { point, modifier, clip } = tval(c, v)? else { return None };
    let whole = point.date != DateSpec::None
        && point.time == TimeOfDay::None
        && !point.shift.parts().iter().any(|(unit, _)| unit.is_clock())
        && modifier.portion == Portion::Whole
        && !clip;
    Some(whole.then(|| point.date.is_day() || !point.shift.is_zero()))
}

pub(in crate::lang) fn b_since_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, &v[0], Relation::Since)
}

pub(in crate::lang) fn b_approx(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Approx)
}

/// `before around 2pm`: a bound said loosely.
pub(super) fn approx_bound(c: &Ctx<'_>, v: &Value, relation: Relation) -> Option<Value> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if !modifier.is_none() {
        return None;
    }
    emit(c, TimeValue::Point { point, modifier: Modifier { relation, portion: Portion::Approx }, clip: false })
}

pub(in crate::lang) fn b_before_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    approx_bound(c, v.last()?, Relation::Before)
}

pub(in crate::lang) fn b_after_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    approx_bound(c, v.last()?, Relation::After)
}

/// A date with a bounded clock time: `today before 4pm`, `1/1/2015
/// after 2:00`.
pub(in crate::lang) fn b_date_moded(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (date, part) = day_and_part(c, &v[0])?;
    if part.is_some() {
        return None;
    }
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if point.date != DateSpec::None || !matches!(point.time, TimeOfDay::Clock(_)) || modifier.relation == Relation::None
    {
        return None;
    }
    emit(c, TimeValue::Point { point: Point { date, ..point }, modifier, clip: false })
}

/// A part of a period: `the end of 2008`, `mid-November`; `later this
/// week`, said of the reference's own period, stops at the reference.
pub(super) fn portion(c: &Ctx<'_>, v: &Value, portion: Portion, clip: bool) -> Option<Value> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if !modifier.is_none() || point.date == DateSpec::None || point.time != TimeOfDay::None {
        return None;
    }
    // A shifted day still has an end: `the end of 3 days from today`.
    // A clipped end (`later`) and a shifted week, month or year are
    // not that end, and no other portion takes a shifted point.
    if !point.shift.is_zero() && !(portion == Portion::End && !clip && point.date.is_day()) {
        return None;
    }
    // `later in today` is the day's second half.
    let clip = clip
        && (point.date.is_day()
            || matches!(
                point.date,
                DateSpec::Rel { n: 0, grain: TimeGrain::Week | TimeGrain::Month | TimeGrain::Year }
            ));
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(portion), clip })
}

pub(in crate::lang) fn b_start(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    portion(c, v.last()?, Portion::Start, false)
}

pub(in crate::lang) fn b_mid(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    portion(c, v.last()?, Portion::Mid, false)
}

pub(in crate::lang) fn b_end(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    portion(c, v.last()?, Portion::End, false)
}

pub(in crate::lang) fn b_earlier(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // `3pm or earlier tomorrow` keeps the upper bound and the day.
    // `earlier tomorrow` and `6 or earlier tomorrow` stay the day's start.
    if is_possessive_after(c, c.end - 1) || bound_takes_earlier(c) {
        return None;
    }
    portion(c, v.last()?, Portion::Start, true)
}

pub(in crate::lang) fn b_later(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // `3pm or later tomorrow` keeps the lower bound and the day.
    if bound_takes_later(c) {
        return None;
    }
    portion(c, v.last()?, Portion::End, true)
}

/// `later in the week`, `earlier in the year`, `end of month`: the
/// reference's period.
pub(in crate::lang) fn this_period(c: &Ctx<'_>, unit: &Value, p: Portion, clip: bool) -> Option<Value> {
    if term(unit).1 & crate::lang::en::time::PLURAL != 0 {
        return None;
    }
    let grain = unit_grain(unit)?;
    let point = Point::date(DateSpec::Rel { grain, n: 0 });
    let clip = clip && matches!(grain, TimeGrain::Week | TimeGrain::Month | TimeGrain::Year);
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(p), clip })
}

pub(in crate::lang) fn b_earlier_in_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    this_period(c, &v[0], Portion::Start, true)
}

pub(in crate::lang) fn b_later_in_the(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    this_period(c, &v[0], Portion::End, true)
}

pub(in crate::lang) fn b_end_of_unit(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if unit_grain(&v[0]) == Some(TimeGrain::Day) {
        return None;
    }
    this_period(c, &v[0], Portion::End, false)
}

pub(super) fn today_portion(c: &Ctx<'_>, p: Portion) -> Option<Value> {
    let point = Point::date(DateSpec::Rel { grain: TimeGrain::Day, n: 0 });
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(p), clip: false })
}

pub(in crate::lang) fn b_end_of_day(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    today_portion(c, Portion::End)
}

fn is_part_word(word: &str) -> bool {
    crate::lang::en::time::ENGLISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim == crate::lang::en::time::PART)
}

/// Where a part of the day would start right after the match: past
/// `early`, `late` or `later` when `graded`, then past `in`, `in the` or
/// `at`.
fn part_word_after(c: &Ctx<'_>, graded: bool) -> Option<usize> {
    let mut i = c.after()?;
    if graded && matches!(c.word(i), "early" | "late" | "later") {
        i += 1;
        if i >= c.lexed.len() {
            return None;
        }
    }
    if matches!(c.word(i), "in" | "at") {
        i += 1;
        if i < c.lexed.len() && c.word(i) == "the" {
            i += 1;
        }
        if i >= c.lexed.len() {
            return None;
        }
    }
    Some(i)
}

/// Whether a part of the day starts right after the match (`morning`,
/// `at night`, `in the evening`, `early morning`, `late in the afternoon`).
pub(super) fn part_of_day_follows(c: &Ctx<'_>) -> bool {
    part_word_after(c, true).is_some_and(|i| is_part_word(c.word(i)))
}

/// Whether a part of the day that a date takes, and that a length can
/// start from, starts right after the match: `morning`, `in the evening`,
/// `at night`. It takes the forms a date pairs with (`dtp_date_part`):
/// a plural only after `in the` (`tomorrow in the mornings`), so
/// `tomorrow mornings` and `tomorrow at nights` are a day and a part
/// that recurs, and `at the` takes no part. A meal is no such part
/// (`tomorrow lunch` is a day and a meal), and neither is a part graded
/// by `early`, `late` or `later`: no length starts from `tomorrow early
/// morning`.
pub(super) fn day_part_follows(c: &Ctx<'_>) -> bool {
    use crate::lang::en::time::clock::{PARTS, is_meal};
    use crate::lang::en::time::{ENGLISH_TIMES, PART, PLURAL};
    let Some(mut i) = c.after() else { return false };
    let in_the = c.word(i) == "in" && i + 1 < c.lexed.len() && c.word(i + 1) == "the";
    if in_the {
        i += 2;
    } else if matches!(c.word(i), "in" | "at") {
        i += 1;
    }
    i < c.lexed.len()
        && ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| {
            e.dim == PART
                && (in_the || e.flags & PLURAL == 0)
                && usize::try_from(e.value).ok().and_then(|n| PARTS.get(n)).is_some_and(|&p| !is_meal(p))
        })
}

/// `end of the day tomorrow`, `eod on monday`, `end of the day 3 days
/// from today`: the end of the day named after it, as `end of tomorrow`
/// is. A week or a month after it stays a mention of its own, and a day
/// followed by a part of the day (`monday morning`) stays paired with
/// that part.
pub(in crate::lang) fn b_end_of_day_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if part_of_day_follows(c) {
        return None;
    }
    let (point, modifier) = any_point(c, v.last()?)?;
    if !modifier.is_none() || point.time != TimeOfDay::None || !point.date.is_day() {
        return None;
    }
    b_end(v, c)
}

/// `late tomorrow`: the second half of a day, as `later tomorrow` is. The
/// end of a day alone is its last second (`end of tomorrow`), which is no
/// late part. A longer period keeps its end portion: `late july`.
pub(in crate::lang) fn b_late(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A shifted day is still a day here. Sending it to `b_end` would
    // read `late 3 days from today` as that day's last second.
    let day = any_point(c, v.last()?).is_some_and(|(p, m)| m.is_none() && p.time == TimeOfDay::None && p.date.is_day());
    if day { b_later(v, c) } else { b_end(v, c) }
}

pub(in crate::lang) fn b_eoy(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let point = Point::date(DateSpec::Rel { grain: TimeGrain::Year, n: 0 });
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(Portion::End), clip: false })
}
