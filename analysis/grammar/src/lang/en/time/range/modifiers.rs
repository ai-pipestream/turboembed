use crate::engine::{Dim, Grammar};
use crate::lang::en::time::compose::compared_length;
use crate::lang::en::time::{DAYWORD, HOLIDAY, SEASON, WEEKDAY};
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

/// `2 weeks starting May 20th`, `for 3 days from today`, and `for 2
/// hours starting tomorrow`, which runs from tomorrow's 00:00.
pub(in crate::lang) fn b_for(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    for_range(v, c, false)
}

pub(super) fn b_for_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    for_range(v, c, true)
}

fn for_range(v: &[Value], c: &Ctx<'_>, clock_only: bool) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || (clock_only && !matches!(point.time, TimeOfDay::Clock(_))) {
        return None;
    }
    let start = length_start(point, &length)?;
    // A comparison before a clock length compares the length (`less than
    // 3 hours starting tomorrow`, `< 3 hours starting tomorrow`): no span
    // from the day's 00:00 is built, so the length keeps its comparison.
    if start != point && compared_length(c) {
        return None;
    }
    emit(c, TimeValue::range(Range::For { start, length }))
}

/// Where a length from `point` starts. A length in hours, minutes or
/// seconds from a whole day runs from that day's 00:00; any other start
/// is the point itself. The midnight the span runs from is shown to
/// the finest unit of the length, so a length in minutes or seconds
/// reports that grain, as the moved point of `more than` does from
/// its shift.
fn length_start(point: Point, length: &Duration) -> Option<Point> {
    if point.time != TimeOfDay::None || !point.date.is_day() || !length.parts().iter().any(|(unit, _)| unit.is_clock())
    {
        return Some(point);
    }
    let shown = match length.finest() {
        Some(Unit::Minute) => Shown::Minute,
        Some(Unit::Second) => Shown::Second,
        _ => Shown::Hour,
    };
    Some(Point { time: TimeOfDay::Clock(Clock::new(0, 0, 0, shown, Meridiem::Day)?), ..point })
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
/// it and past any invisible separator lexemes (U+200B, U+2060, U+FEFF),
/// which join a negation to its relation word like the hyphen does. The
/// rule's item takes only a hyphen glued to the cue word or a separator;
/// the word after a hyphen must be glued to it too, so `later- than` is
/// no cue.
fn past_cue_hyphen(c: &Ctx<'_>, at: usize) -> Option<usize> {
    let mut i = at + 1;
    while c
        .lexed
        .lexemes
        .get(i)
        .is_some_and(|l| crate::engine::lexer::invisible_separator(c.text, l.start, l.end, l.kind))
    {
        i += 1;
    }
    if !c.is_punct(i, '-') {
        return Some(i);
    }
    c.lexeme(i + 1).glued.then_some(i + 1)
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

/// The query builder for `until`, `till`, `hasta` and `tot`: a whole period
/// named from the reference (`until next week`, `hasta mañana`) is taken in
/// up to its end, as a range ending there is. Any other point stays a bound
/// at its start (`until july 20`, `until the start of next week`), as the
/// document grammar reads every one of them.
pub(in crate::lang) fn b_until_period(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let TimeValue::Point { point, modifier, clip } = tval(c, v.last()?)? else { return None };
    let period = matches!(point.date, DateSpec::Rel { .. } | DateSpec::Fortnight { .. })
        && point.time == TimeOfDay::None
        && point.shift.is_zero()
        && modifier.portion == Portion::Whole
        && !clip;
    relate(c, v.last()?, if period { Relation::Until } else { Relation::Before })
}

fn is_possessive_mark(c: char) -> bool {
    matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{FF07}')
}

/// `s` alone, or `s` with combining marks (`'s`, `'\u{0301}s`, `'s\u{0301}`).
fn is_possessive_s(word: &str) -> bool {
    let mut saw_s = false;
    for c in word.chars() {
        if ('\u{300}'..='\u{36f}').contains(&c) {
            continue;
        }
        if c == 's' && !saw_s {
            saw_s = true;
            continue;
        }
        return false;
    }
    saw_s
}

fn is_possessive_after(c: &Ctx<'_>, at: usize) -> bool {
    let n = c.lexed.len();
    at + 2 < n
        && c.lexeme(at + 1).glued
        && c.punct(at + 1).is_some_and(is_possessive_mark)
        && c.lexeme(at + 2).glued
        && is_possessive_s(c.word(at + 2))
}

/// A clock, `now`, or `at` plus a bare hour sits just before this `or`,
/// so `or earlier` is the upper bound and not the start of `earlier tomorrow`.
fn bound_clock_before_or(c: &Ctx<'_>, or_at: usize) -> bool {
    if or_at == 0 {
        return false;
    }
    let prev = or_at - 1;
    match c.word(prev) {
        "pm" | "am" | "noon" | "midnight" | "now" | "oclock" | "clock" | "ish" => true,
        "m" if prev >= 2 && c.lexeme(prev).glued && c.is_punct(prev - 1, '.') && c.lexeme(prev - 1).glued => {
            matches!(c.word(prev - 2), "p" | "a")
        }
        "." if prev >= 3 && c.lexeme(prev).glued && c.word(prev - 1) == "m" && c.lexeme(prev - 1).glued => {
            c.is_punct(prev - 2, '.') && c.lexeme(prev - 2).glued && matches!(c.word(prev - 3), "p" | "a")
        }
        _ => {
            c.lexeme(prev).kind == Kind::Numeral
                && prev > 0
                && (c.word(prev - 1) == "at" || (c.lexeme(prev).glued && c.is_punct(prev - 1, ':')))
        }
    }
}

/// Whether lexeme `at` is in the time vocabulary as one of `dims`; a
/// unit counts only in the singular (`week`, not `weeks`).
fn is_time_word(c: &Ctx<'_>, at: usize, dims: &[Dim]) -> bool {
    at < c.lexed.len()
        && crate::lang::en::time::ENGLISH_TIMES
            .lexicon()
            .lookup(c.word(at))
            .iter()
            .any(|e| dims.contains(&e.dim) && (e.dim != UNIT || e.flags & crate::lang::en::time::PLURAL == 0))
}

/// Whether lexeme `at` can start the point of `earlier than`: a numeral,
/// `now`, `noon`, `midnight`, or a day, month, season or holiday word.
fn starts_point(c: &Ctx<'_>, at: usize) -> bool {
    at < c.lexed.len()
        && (c.lexeme(at).kind == Kind::Numeral
            || matches!(c.word(at), "now" | "noon" | "midnight")
            || is_time_word(c, at, &[WEEKDAY, MONTH, DAYWORD, RELW, SEASON, HOLIDAY]))
}

/// Whether the lexemes from `at`, just after `or earlier`, make a phrase
/// with `earlier` that the bound yields to: `earlier today`, `earlier
/// yesterday`, `earlier this week`, `earlier next Friday`, `earlier in the
/// week`, `earlier than 5pm`. A head word alone is not enough: `earlier
/// than expected`, `earlier this morning` and `earlier next time` are no
/// such phrase, so the bound stays. Neither is a possessive
/// (`today's notes`).
fn starts_earlier_phrase(c: &Ctx<'_>, at: usize) -> bool {
    if is_possessive_after(c, at) {
        return false;
    }
    match c.word(at) {
        "today" | "yesterday" => true,
        "this" | "next" | "last" => is_time_word(c, at + 1, &[UNIT, WEEKDAY]),
        "than" => starts_point(c, at + 1),
        "-" => at + 1 < c.lexed.len() && c.lexeme(at + 1).glued && c.word(at + 1) == "than" && starts_point(c, at + 2),
        "in" => at + 2 < c.lexed.len() && c.word(at + 1) == "the" && is_time_word(c, at + 2, &[UNIT]),
        _ => false,
    }
}

/// Whether a match starting at `earlier` must leave that word to a bound
/// before it (`3pm or earlier Tuesday`): the bound and this match are
/// decided by the same [`starts_earlier_phrase`], so a longer match does
/// not take `earlier` from a bound that keeps it.
fn bound_takes_earlier(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|or_at| c.word(or_at) == "or" && bound_clock_before_or(c, or_at))
        && !starts_earlier_phrase(c, c.start + 1)
}

fn b_or_bound(v: &[Value], c: &Ctx<'_>, relation: Relation) -> Option<Value> {
    // Check before building the node so a parent cannot consume the suffix
    // when it starts its own expression, as in `earlier today` or `later
    // today`. For `or earlier`, refuse the bound when `earlier` starts a
    // temporal phrase; for `or later` on a bare hour (`at 3 or later`), only
    // punctuation or a coordinating `and`/`or` ends the bound.
    let blocked = match relation {
        Relation::Until => c.after().is_some_and(|a| starts_earlier_phrase(c, a)),
        _ => c.after().is_some_and(|a| c.lexeme(a).kind != Kind::Punct && !matches!(c.word(a), "and" | "or")),
    };
    if blocked {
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

fn day_move(c: &Ctx<'_>, v: &[Value]) -> Option<(Point, Duration)> {
    let d = duration_of(c, &v[0])?.for_shift();
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || !point.date.is_day() || point.time != TimeOfDay::None {
        return None;
    }
    Some((point, d))
}

/// `no less than 3 hours after today`, `no-less-than 3 days after today`,
/// `no menos de 3 horas después de hoy`, in every joining the rules admit.
pub(in crate::lang) fn b_no_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, past_cue_hyphen(c, c.start)?)?;
    let (point, shift) = day_move(c, v)?;
    let point = Point { shift, ..point };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(Relation::Since), clip: false })
}

/// `more than 2 weeks before today`: before the shifted day; `less than
/// 3 days after tomorrow` and `less than 3 days before christmas` are
/// the days between the point and the shifted day, neither included. A
/// length in hours, minutes or seconds runs from the start of the day:
/// `less than 3 hours after today` is today from 00:00 to 03:00.
pub(super) fn shifted(c: &Ctx<'_>, v: &[Value], more: bool, after: bool) -> Option<Value> {
    let (point, d) = day_move(c, v)?;
    let shift = if after { d } else { d.negated() };
    let moved = Point { shift, ..point };
    if more {
        let relation = if after { Relation::After } else { Relation::Before };
        return emit(c, TimeValue::Point { point: moved, modifier: Modifier::relation(relation), clip: false });
    }
    // A clock after a named day counts from that day's midnight, shown in the length's
    // finest unit. Keep mixed calendar and clock lengths separate from whole-day windows.
    if after && d.parts().iter().all(|(u, _)| u.is_clock()) && d.millis() > 0 && d.millis() % 1000 == 0 {
        let shown = match d.finest() {
            Some(Unit::Minute) => Shown::Minute,
            Some(Unit::Second) => Shown::Second,
            _ => Shown::Hour,
        };
        let midnight = Clock::new(0, 0, 0, shown, Meridiem::Day)?;
        let start = Point { time: TimeOfDay::Clock(midnight), ..point };
        return emit(
            c,
            TimeValue::Range { range: Range::For { start, length: d }, modifier: Modifier::relation(Relation::Before) },
        );
    }
    // Into the past the length runs the other way, so the moved day the
    // window stops short of lands before the point, as `more than` puts it.
    if d.parts().iter().any(|(u, _)| u.is_clock()) && d.millis() != 0 {
        return None;
    }
    // A window counts the whole days between the point and the moved day, neither included.
    let length = if after { d } else { d.negated() };
    emit(c, TimeValue::range(Range::Toward { point, length }))
}

pub(in crate::lang) fn b_more_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, false)
}

pub(in crate::lang) fn b_more_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, true, true)
}

pub(in crate::lang) fn b_less_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    shifted(c, v, false, false)
}

/// `less than 3 hours after today`, `less-than 3 hours after today`; the
/// word after a hyphen must touch it, as `past_cue_hyphen` enforces, so
/// `less- than` is no cue.
pub(in crate::lang) fn b_less_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    past_cue_hyphen(c, c.start)?;
    shifted(c, v, false, true)
}
