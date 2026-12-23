//! A length from a point: `2 weeks starting May 20th`, `for 3 days from
//! today`, `2 hours starting tomorrow`.

use crate::engine::{Dim, Grammar};
use crate::lang::en::time::ENGLISH_TIMES;
use crate::lang::en::time::compose::compared_length;
use crate::lang::en::{ARTICLE, DOZEN, HUNDRED, SCALE, TEEN, TENS, UNIT as DIGIT, VULGAR};
use crate::time::duration::{MILLI, Unit};

use super::*;

/// Lexicon classes of the number words that end an amount: `one`, `thirty`,
/// `hundred`, `thousand`, `dozen`, `a`, `an`, `½`.
const NUMBER_CLASSES: [Dim; 8] = [DIGIT, TEEN, TENS, HUNDRED, SCALE, DOZEN, ARTICLE, VULGAR];

/// Other words that stand right before a unit in a length: `a few hours`,
/// `half an hour`, `all day`.
const AMOUNT_WORDS: &[&str] = &["few", "some", "several", "couple", "half", "all", "another"];

/// Unit letters glued to their number: `3h`, `10d`, `2w`, `3y`.
const UNIT_LETTERS: &[&str] = &["h", "d", "w", "y"];

/// `2 weeks starting May 20th`, `for 3 days from today`, and `for 2
/// hours starting tomorrow`, which runs from tomorrow's 00:00. A span of
/// a fraction of a second has no end inside a second, so none is built
/// and `0.5 seconds starting tomorrow` reads its length and its day apart.
pub(in crate::lang) fn b_for(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    for_range(v, c, false)
}

pub(super) fn b_for_clock(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    for_range(v, c, true)
}

fn for_range(v: &[Value], c: &Ctx<'_>, clock_only: bool) -> Option<Value> {
    let length = duration_of(c, &v[0]).filter(|d| d.millis() % i64::from(MILLI) == 0)?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || (clock_only && !matches!(point.time, TimeOfDay::Clock(_))) {
        return None;
    }
    let start = length_start(point, &length)?;
    if compares_the_length(c, point, &length) {
        return None;
    }
    // A head declines a length from a day that a part of the day goes on
    // from (`less than 12 days starting tomorrow morning`), so the bare
    // span does not take that day either: it would leave the head behind
    // and cut `tomorrow` from `tomorrow morning`.
    if compared(c) && super::starting::cuts_a_part_of_day(v, c) {
        return None;
    }
    emit(c, TimeValue::range(Range::For { start, length }))
}

/// Whether the length `length` from `point` is compared, so that no span
/// is built: a clock length from a whole day or period, a length from a
/// part of a day, or one from `now` (`< 2 hours starting now`). A comparison
/// before it compares the length (`less than 3 hours starting tomorrow`,
/// `< 3 hours starting tomorrow`), and the tail of a longer length builds
/// none either, so `at most 2 hours and 30 minutes starting tomorrow` is
/// not cut into two.
pub(super) fn compares_the_length(c: &Ctx<'_>, point: Point, length: &Duration) -> bool {
    let from_a_start = length_start(point, length) != Some(point) || point.time == TimeOfDay::Now;
    from_a_start && (compared(c) || continues_a_length(c))
}

/// Whether a comparison stands before the length. `a few` and `a couple of`
/// open the length at the word after the article, and `half`-family amounts
/// open it after the amount words (`half an hour`, `one half hour`, `2 and
/// a half hours`), so walk left past the amount words to the head of the
/// length before asking (`at most half an hour`).
fn compared(c: &Ctx<'_>) -> bool {
    let mut start = c.start;
    while let Some(before) = start.checked_sub(1) {
        let word = c.word(before);
        let amount_word = matches!(word, "a" | "an" | "half" | "and")
            || c.is_punct(before, ',')
            || c.lexeme(before).kind == Kind::Numeral
            || ENGLISH_TIMES.lexicon().lookup(word).iter().any(|e| NUMBER_CLASSES.contains(&e.dim));
        if !amount_word {
            break;
        }
        start = before;
    }
    compared_length(&Ctx { start, ..*c })
}

/// Whether the match starts inside a longer length (`2 hours and 30
/// minutes`, `1 hour 30 minutes`, `2h, and 30 minutes`): the lexeme before
/// it, or before the `and`, the comma or the `, and` that joins the two,
/// ends a duration. A `for` match opens a length of its own.
fn continues_a_length(c: &Ctx<'_>) -> bool {
    if c.word(c.start) == "for" {
        return false;
    }
    let Some(mut i) = c.before() else { return false };
    if c.word(i) == "and" {
        let Some(before_and) = i.checked_sub(1) else { return false };
        i = before_and;
    }
    if c.is_punct(i, ',') {
        let Some(before_comma) = i.checked_sub(1) else { return false };
        i = before_comma;
    }
    ends_a_length(c, i)
}

/// Whether the match opens inside a longer length, so the length it
/// starts with is only that length's tail: `an hour` in `half an hour`,
/// `half hour` in `a half hour`, `one half hour` and `one and a half
/// hours`, `3 hours` in `1 day and 3 hours` ([`continues_a_length`]).
/// Moving a point by the tail would leave the rest of the length, and
/// any head before it, behind. `the half hour after today` is no such
/// tail: `the` is no amount.
pub(in crate::lang) fn opens_inside_a_length(c: &Ctx<'_>) -> bool {
    let Some(i) = c.before() else { return false };
    let amount = |i: usize| {
        c.word(i) == "half"
            || c.lexeme(i).kind == Kind::Numeral
            || ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| NUMBER_CLASSES.contains(&e.dim))
    };
    if c.word(c.start) == "half" && (matches!(c.word(i), "a" | "an") || amount(i)) {
        return true;
    }
    c.word(i) == "half" || (c.word(i) == "and" && i.checked_sub(1).is_some_and(amount)) || continues_a_length(c)
}

/// In `between 7/14 and 3 months from today`, the month and day
/// open the range. The number before `and` belongs to the date, so
/// the full duration can move the other end. Keep `1/2` as a fraction
/// when both fields could be months. A `before` move can put the end
/// before the date, so it keeps its independent readings.
fn follows_slash_date(v: &[Value], c: &Ctx<'_>) -> bool {
    let Some(start) = c.start.checked_sub(5) else { return false };
    if c.word(start) != "between" || !c.is_punct(start + 2, '/') || c.word(start + 4) != "and" {
        return false;
    }
    let (a, b) = (c.raw(start + 1), c.raw(start + 3));
    if a.len() > 2 || b.len() > 2 || !(start + 1..=c.start).all(|i| c.joins_previous(i)) {
        return false;
    }
    let (Ok(a), Ok(b)) = (a.parse::<i64>(), b.parse::<i64>()) else { return false };
    let (m, d) = (a.min(b), a.max(b));
    (1..=12).contains(&m)
        && d > 12
        && super::super::date::cal(YearRef::Any, m, d, 0).is_some()
        && v.last().and_then(|v| plain(c, v)).is_some_and(|p| p.time == TimeOfDay::None && p.date.is_day())
        && !cuts_a_time(c)
        && duration_of(c, &v[0])
            .and_then(|length| length.exact_move())
            .is_some_and(|d| d.parts().iter().all(|(u, _)| !u.is_clock()))
}

/// A day alone can close the calendar range. If the chart already
/// reads a longer time at that day, keep its clock or part of day
/// attached (`January 3 at 4pm`, `January 3 by 4pm`, `tomorrow evening`).
/// A range connector can also carry the day on to a later bound
/// (`from today until next Friday`) before that range is in the chart.
fn cuts_a_time(c: &Ctx<'_>) -> bool {
    if c.after().is_some_and(|i| c.joins_previous(i) && TO_WORDS.contains(&c.word(i))) {
        return true;
    }
    // A further time following a short link (`by Friday`, `and
    // before July 15`) also keeps the two readings independent.
    // Non-temporal phrases such as `and 30 dollars` can follow a range.
    if (c.end..c.lexed.len()).take(4).take_while(|&i| c.joins_previous(i)).any(|i| {
        [DATE, DPOINT, DT, DTP, MODED, CLOCK, RANGE].into_iter().any(|dim| c.nodes_at(i, dim).next().is_some())
    }) {
        return true;
    }
    (c.start + 1..c.end).any(|i| {
        matches!(c.word(i - 1), "from" | "after")
            && [DT, DTP, MODED].into_iter().any(|dim| c.nodes_at(i, dim).any(|n| n.end as usize > c.end))
    })
}

/// Whether the move matched at `c` by the length `v[0]` is only a tail
/// that moves nothing ([`opens_inside_a_length`]). The last part of a
/// joined length with no exact length is no such tail (`1.5 years` in `1
/// month and 1.5 years after today`): no move reads it, so its refused
/// move keeps the whole phrase in free text as it does alone, where
/// declining it would read the parts and the day apart.
pub(in crate::lang) fn moves_only_a_tail(v: &[Value], c: &Ctx<'_>, forward: bool) -> bool {
    opens_inside_a_length(c)
        && !(forward && follows_slash_date(v, c))
        && !(continues_a_length(c) && has_no_exact_length(v, c))
}

/// Whether the length `v[0]` has a fraction with no fixed length: of a
/// month, a year, a weekend or a working day (`1.5 years`). A fraction
/// of a second has one (`0.5 - 1.5 secs after 5pm` moves no tail, as `1
/// - 2 secs after 5pm` does not).
pub(in crate::lang) fn has_no_exact_length(v: &[Value], c: &Ctx<'_>) -> bool {
    duration_of(c, &v[0]).is_some_and(|d| d.exact_to_the_milli().is_none())
}

/// Whether lexeme `i` ends a duration: a unit that follows an amount, or
/// a unit letter glued to its number. A unit with no amount before it
/// (`this week`, `every day`, `last week`) is a period of the calendar.
fn ends_a_length(c: &Ctx<'_>, i: usize) -> bool {
    let word = c.word(i);
    let numeral_before = |at: usize| at.checked_sub(1).is_some_and(|p| c.lexeme(p).kind == Kind::Numeral);
    if c.lexeme(i).glued && UNIT_LETTERS.contains(&word) && numeral_before(i) {
        return true;
    }
    ENGLISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim == UNIT) && follows_amount(c, i)
}

/// Whether the unit at `i` has an amount in front of it, past `business`
/// or `working` and a hyphen: `2 hours`, `thirty minutes`, `2-hour`, `a
/// couple of hours`, `all day`, `the hour`.
fn follows_amount(c: &Ctx<'_>, i: usize) -> bool {
    let unit = c.word(i);
    let Some(mut p) = i.checked_sub(1) else { return false };
    if matches!(c.word(p), "business" | "working") {
        let Some(before) = p.checked_sub(1) else { return false };
        p = before;
    }
    if c.is_punct(p, '-') {
        let Some(before) = p.checked_sub(1) else { return false };
        p = before;
    }
    let word = c.word(p);
    c.lexeme(p).kind == Kind::Numeral
        || ENGLISH_TIMES.lexicon().lookup(word).iter().any(|e| NUMBER_CLASSES.contains(&e.dim))
        || AMOUNT_WORDS.contains(&word)
        || (word == "of" && p > 0 && c.word(p - 1) == "couple")
        || (word == "the" && unit.starts_with("hour"))
}

/// Where a length from `point` starts. A start with no time of day begins
/// at its first instant: a week, month, quarter, year or any other period
/// on its first day, and a length in hours, minutes or seconds at that
/// day's 00:00. A length never starts on a season or a fiscal year, so
/// that start is refused and its words read on their own. Any length from
/// a part of
/// a day runs from the start of that part (`tomorrow morning` at 08:00,
/// `tonight` at 20:00); a part of anything but a day is refused. A part
/// with no date has no day to count from, so only a length that ends
/// within 24 hours starts there (`2 hours starting in the morning`, not
/// `2 days starting in the morning`). The start is shown to the finest
/// unit of the length, so a length in minutes or seconds reports that
/// grain, as the moved point of `more than` does from its shift. A length
/// from `now` runs from the reference instant, so a length in working
/// days, which counts whole days, or a length that is no whole number of
/// seconds is refused there. A start at a clock time is the point itself.
/// A day or a part of one starts on a whole second whatever the length:
/// a move by a fraction of a second from it reads the second it lands
/// in, and a window of one has no end to read.
pub(super) fn length_start(point: Point, length: &Duration) -> Option<Point> {
    let within_a_day = (1..86_400_000).contains(&length.millis());
    let hour = match point.time {
        TimeOfDay::Now => {
            if point.date != DateSpec::None
                || length.parts().iter().any(|(unit, _)| matches!(unit, Unit::BusinessDay | Unit::Weekday))
                || length.millis() % i64::from(MILLI) != 0
            {
                return None;
            }
            return Some(point);
        }
        TimeOfDay::Part(part) if point.date.is_day() || (point.date == DateSpec::None && within_a_day) => {
            part.seconds().0 / 3600
        }
        TimeOfDay::Part(_) => return None,
        TimeOfDay::None
            if matches!(point.date, DateSpec::None | DateSpec::Season { .. } | DateSpec::OtherYear { .. }) =>
        {
            return None;
        }
        TimeOfDay::None if length.parts().iter().any(|(unit, _)| unit.is_clock()) => 0,
        _ => return Some(point),
    };
    let shown = match length.finest() {
        Some(Unit::Minute) => Shown::Minute,
        Some(Unit::Second) => Shown::Second,
        _ => Shown::Hour,
    };
    let clock = Clock::new(u8::try_from(hour).ok()?, 0, 0, shown, Meridiem::Day)?;
    Some(Point { time: TimeOfDay::Clock(clock), ..point })
}
