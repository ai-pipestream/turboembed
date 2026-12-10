use crate::engine::Grammar;
use crate::time::duration::Unit;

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

/// `2 weeks starting May 20th`, `for 3 days from today`.
pub(in crate::lang) fn b_for(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() {
        return None;
    }
    emit(c, TimeValue::range(Range::For { start: point, length }))
}

// Modifiers.

fn relate(c: &Ctx<'_>, v: &Value, relation: Relation) -> Option<Value> {
    let TimeValue::Point { point, modifier, clip } = tval(c, v)? else { return None };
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

/// The lexeme after the cue word at `at`, past a hyphen when one follows
/// it. The rule's item takes only a hyphen glued to the cue word; the word
/// after the hyphen must be glued to it too, so `later- than` is no cue.
fn past_cue_hyphen(c: &Ctx<'_>, at: usize) -> Option<usize> {
    if !c.is_punct(at + 1, '-') {
        return Some(at + 1);
    }
    c.lexeme(at + 2).glued.then_some(at + 2)
}

/// `no later than 3pm`, `no-later-than 3pm`, `no later-than 3pm`.
pub(super) fn b_no_later_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, past_cue_hyphen(c, c.start)?)?;
    b_before(v, c)
}

/// `earlier than 3pm`, `earlier-than 3pm`.
pub(super) fn b_earlier_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    b_before(v, c)
}

/// `later than 3pm`, `later-than 3pm`.
pub(super) fn b_later_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    b_after(v, c)
}

/// A bound after a comparison sign (`> 3pm`, `>= las 15:00`), built only
/// when [`crate::time::comparison::is_time_comparison`] accepts the sign, so
/// a parent rule (`moded_date`: `monday >\n3pm`, `lunes\n> las 15:00`)
/// cannot wrap a sign that compares nothing.
pub(in crate::lang) fn signed_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    crate::time::comparison::is_time_comparison(c).then(|| bound(v, c))?
}

pub(in crate::lang) fn b_since(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Since)
}

pub(in crate::lang) fn b_until(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    relate(c, v.last()?, Relation::Until)
}

fn b_or_bound(v: &[Value], c: &Ctx<'_>, relation: Relation) -> Option<Value> {
    // Check before building the node so a parent cannot consume the suffix
    // when it starts its own expression, as in `earlier today` or `later
    // today`. A coordinating `and` or `or` ends this bound just as
    // punctuation does.
    if c.after().is_some_and(|a| c.lexeme(a).kind != Kind::Punct && !matches!(c.word(a), "and" | "or")) {
        return None;
    }
    // Keep a leading `before` so `before 3pm or earlier` stays `< 15:00`
    // instead of letting the longer suffix replace it with `<= 15:00`.
    if relation == Relation::Until && c.before().is_some_and(|p| c.word(p) == "before") {
        return None;
    }
    let point = plain(c, &v[0])?;
    // An instant only: a clock or `now`, as `now or later` is one.
    matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now).then(|| relate(c, &v[0], relation))?
}

pub(super) fn b_or_earlier(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    b_or_bound(v, c, Relation::Until)
}

pub(super) fn b_or_later(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    b_or_bound(v, c, Relation::Since)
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
    if !modifier.is_none() || !point.shift.is_zero() || point.date == DateSpec::None || point.time != TimeOfDay::None {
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
    portion(c, v.last()?, Portion::Start, true)
}

pub(in crate::lang) fn b_later(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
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

/// Whether a part of the day starts right after the match (`morning`,
/// `at night`, `in the evening`, `early morning`, `late in the afternoon`).
fn part_of_day_follows(c: &Ctx<'_>) -> bool {
    let Some(mut i) = c.after() else { return false };
    if matches!(c.word(i), "early" | "late" | "later") {
        i += 1;
        if i >= c.lexed.len() {
            return false;
        }
    }
    if matches!(c.word(i), "in" | "at") {
        i += 1;
        if i < c.lexed.len() && c.word(i) == "the" {
            i += 1;
        }
        if i >= c.lexed.len() {
            return false;
        }
    }
    is_part_word(c.word(i))
}

/// `end of the day tomorrow`, `eod on monday`: the end of the day named
/// after it, as `end of tomorrow` is. A week or a month after it stays a
/// mention of its own, and a day followed by a part of the day (`monday
/// morning`) stays paired with that part.
pub(in crate::lang) fn b_end_of_day_date(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if part_of_day_follows(c) {
        return None;
    }
    date_of(c, v.last()?).filter(|d| d.is_day())?;
    b_end(v, c)
}

/// `late tomorrow`: the second half of a day, as `later tomorrow` is. The
/// end of a day alone is its last second (`end of tomorrow`), which is no
/// late part. A longer period keeps its end portion: `late july`.
pub(in crate::lang) fn b_late(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let day = date_of(c, v.last()?).is_some_and(|d| d.is_day());
    if day { b_later(v, c) } else { b_end(v, c) }
}

pub(in crate::lang) fn b_eoy(_: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let point = Point::date(DateSpec::Rel { grain: TimeGrain::Year, n: 0 });
    emit(c, TimeValue::Point { point, modifier: Modifier::portion(Portion::End), clip: false })
}

/// `more than 2 weeks before today`: before the shifted day; `less than
/// 3 days after tomorrow`: the days between.
pub(super) fn shifted(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let d = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || !point.date.is_day() || point.time != TimeOfDay::None {
        return None;
    }
    let shift = if after { d } else { d.negated() };
    let moved = Point { shift, ..point };
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    if !after {
        return None;
    }
    emit(c, TimeValue::range(Range::For { start: point, length: d }))
}

pub(in crate::lang) fn b_more_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, false)
}

pub(in crate::lang) fn b_more_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, true)
}

pub(in crate::lang) fn b_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, false, true)
}
