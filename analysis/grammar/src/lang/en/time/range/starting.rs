//! A comparison head before `<length> starting|beginning <point>`:
//! `more than 3 days starting tomorrow`, `at least 2 weeks beginning
//! next month`. The bare span leaves the head in free text and the range
//! ignores it, so the head binds here the way it binds before `<length>
//! after <point>`: a lower head (`more than`, `at least`) is on or after
//! the end of the span, an upper head (`less than`, `at most`) is the
//! span itself with no stranded words.
//!
//! The end of the span is the start moved by the length, which a shift
//! states everywhere the span resolves except for a whole count of
//! working days, whose span counts its start day when it is a weekday,
//! so a lower head declines that count and the bare span keeps it. A
//! clock with no day (`more than 30 minutes starting 5pm`) has no end
//! that resolves, so a lower head declines it too. A month day without
//! a year opens its span in the reference's year, so the end pins it
//! there, as the span does. A clock length from a whole day or period
//! runs from the 00:00 its span opens on, as a move in hours from a day
//! does (#3955), so a lower head is on or after that 00:00 moved by the
//! length: `more than 3 hours starting tomorrow` is on or after 03:00
//! tomorrow. An upper head before such a length (`less than 3 hours
//! starting tomorrow`) compares the length, as it does before the bare
//! span, and binds no span. Nor does a head bind a day that a part of the
//! day goes on (`less than 3 days starting tomorrow morning`): the point
//! is `tomorrow morning`, not `tomorrow`. The same holds for a day a
//! longer point refines (`less than 3 days starting july 20 2026
//! morning`, `less than 3 days starting the 20th of july morning`): the
//! point is the whole headed span, not the loose day.

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Rule, node, opt_word, word};
use crate::time::comparison::horizontal_gaps;
use crate::time::duration::{MILLI, Unit};
use crate::time::spec::{DateSpec, Point, Range, TimeOfDay, YearRef};
use crate::time::{ComparisonCue, TimeValue};
use crate::value::Value;

use super::super::compared::{cue_at, lower_heads, upper_heads};
use super::super::duration::duration_of;
use super::super::{DATE, DPOINT, DT, DTP, DUR, MODED, RANGE, emit, r, tval};
use super::b_for;
use super::for_length::length_start;
use super::modifiers::day_part_follows;

/// On or after the end of the span the plain length `v[0]` opens on the
/// plain point `v[last]`, as `more than 3 days after today` is past the
/// moved day. A whole count of working days ends its span by counting
/// the start day, which no shift of the start states, so the bound
/// declines it and the bare span keeps the words, as it does for a
/// clock with no day. A month day without a year opens its span in the
/// reference's year, so the end pins it there, as the span does (`more
/// than 2 weeks starting May 20th` is on or after the June of this year
/// the bare span ends in).
fn lower_value(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() || cuts_a_part_of_day(v, c) {
        return None;
    }
    if matches!(length.parts(), [(Unit::BusinessDay | Unit::Weekday, n)] if n % MILLI == 0) {
        return None;
    }
    // A clock with no day (`5pm`, `noon`) opens its span on no day, so
    // a start moved by the length is no point that resolves. The bound
    // declines it and the bare span keeps the words. `now` names no
    // day either, but it is the reference instant, which the length
    // moves.
    if matches!(point.date, DateSpec::None) && point.time != TimeOfDay::Now {
        return None;
    }
    // A length never starts on a season or a fiscal year, as in
    // [`length_start`]: the head stays on the length and the start reads
    // on its own.
    if matches!(point.date, DateSpec::Season { .. } | DateSpec::OtherYear { .. }) {
        return None;
    }
    let date = match point.date {
        DateSpec::Cal { year: YearRef::Any, month, day, weekday } if month > 0 && point.time == TimeOfDay::None => {
            DateSpec::Cal { year: YearRef::Rel(0), month, day, weekday }
        }
        date => date,
    };
    let end = Point { date, shift: length, ..point };
    emit(c, TimeValue::Point { point: end, modifier: Modifier::relation(Relation::Since), clip: false })
}

/// Whether the plain length `v[0]` runs from the 00:00 of the plain day
/// or period `v[last]` rather than from the point: a clock length from a
/// whole day or period. An upper head compares such a length and
/// declines the span.
fn clock_length_from_a_day(v: &[Value], c: &Ctx<'_>) -> bool {
    let Some(length) = v.first().and_then(|l| duration_of(c, l)) else { return false };
    let Some(TimeValue::Point { point, .. }) = v.last().and_then(|p| tval(c, p)) else { return false };
    length_start(point, &length) != Some(point)
}

/// Whether a part of the day goes on from the point `v[last]` in the
/// same paragraph and joins it, so binding the match would cut `tomorrow`
/// from `tomorrow morning` (`at most 3 days starting tomorrow in the
/// evening`). Only a day takes a part: a meal joins no day (`tomorrow
/// lunch`), and a holiday or a longer period takes no part (`christmas
/// morning` is christmas and a morning, `next week morning` a week and a
/// morning), and no length starts from a part graded by `early` or
/// `late` (`tomorrow early morning`), so there the head binds the point
/// and the words after it stay apart. A day a longer point refines is
/// cut the same way (`july 20` inside `july 20 2026 morning`, `the 20th`
/// inside `the 20th of july morning`): the point is the longer one, and
/// binding the match would strand the year or the month and the part.
pub(super) fn cuts_a_part_of_day(v: &[Value], c: &Ctx<'_>) -> bool {
    let Some(TimeValue::Point { point, .. }) = v.last().and_then(|p| tval(c, p)) else { return false };
    let holiday = matches!(point.date, DateSpec::Holiday { .. } | DateSpec::HolidayNear { .. });
    (point.date.is_day() && !holiday && c.joins_previous(c.end) && day_part_follows(c))
        || (!point.date.is_day() && cuts_a_longer_point(v, c))
        || (point.date.is_day() && !holiday && cuts_a_refined_day(v, c, point))
}

/// Whether a longer point goes on from where the point `v[last]` starts,
/// so binding the match would cut that point apart: the month `july`
/// inside `july 20 morning`, where the span would run from July 1 and
/// strand the day and its part. The longer point need not end in a
/// part of the day (`july 20` goes on from `july` too); a point no
/// longer reading extends, a holiday among them, binds as it did. A
/// day is never cut this way: its parts are the clause above, which
/// leaves graded parts out, so `tomorrow` still binds before `early
/// morning`. A longer point the chart holds only across a paragraph
/// break or a skipped address, through a token after the month
/// (`july,`, `jul.`, `july the`, `july of`), is no reading `keep`
/// would stand, so it cuts nothing. A day is cut only where a longer
/// point refines it, which is [`cuts_a_refined_day`].
fn cuts_a_longer_point(v: &[Value], c: &Ctx<'_>) -> bool {
    if !c.joins_previous(c.end) {
        return false;
    }
    let Some(last) = v.last() else { return false };
    (c.start..c.end).any(|pos| {
        c.nodes_at(pos, DPOINT).any(|n| n.end as usize == c.end && n.value == *last)
            && [DPOINT, DT, DTP, DATE].into_iter().any(|dim| {
                c.nodes_at(pos, dim).any(|n| {
                    let longer = Ctx { start: pos, end: n.end as usize, ..*c };
                    n.end as usize > c.end && !longer.has_paragraph_break() && !longer.has_skipped_address()
                })
            })
    })
}

/// Whether the day `point` opens a longer point that names the same day
/// more precisely, so binding the match would cut that point apart: the
/// year on `july 20` inside `july 20 2026 morning` and the month on
/// `the 20th` inside `the 20th of july morning`. The longer point runs
/// on from the day in the same paragraph with no skipped address, as
/// [`cuts_a_longer_point`] asks. A longer point with the same date
/// (`july 20 early morning`, graded, which no length starts from, or
/// `tomorrow at 3pm`, a clock) refines nothing and cuts nothing.
fn cuts_a_refined_day(v: &[Value], c: &Ctx<'_>, point: Point) -> bool {
    let DateSpec::Cal { year, month, day, weekday } = point.date else { return false };
    if !c.joins_previous(c.end) {
        return false;
    }
    let Some(last) = v.last() else { return false };
    (c.start..c.end).any(|pos| {
        c.nodes_at(pos, DPOINT).any(|n| n.end as usize == c.end && n.value == *last)
            && [DPOINT, DT, DTP, DATE].into_iter().any(|dim| {
                c.nodes_at(pos, dim).any(|n| {
                    let longer = Ctx { start: pos, end: n.end as usize, ..*c };
                    if n.end as usize <= c.end || longer.has_paragraph_break() || longer.has_skipped_address() {
                        return false;
                    }
                    matches!(c.time_of(&n.value), Some(TimeValue::Point { point: longer_point, .. })
                        if refines_the_day(longer_point.date, year, month, day, weekday))
                })
            })
    })
}

/// Whether the day `base` that ends the match goes on past it, on the
/// same line or below a line break, as a longer date or as that day with
/// its time: `december 25,` over `2027`, `labor day` before `weekend`,
/// `viernes` before `por la mañana`, `vrijdag` before `om 10 uur`,
/// `friday` before `from 9 to 5`. A head would bind the day alone and
/// leave the rest a filter of its own. Words that no longer date takes in
/// (`christmas on sale`) and a new paragraph cut nothing. Every language
/// keeps its own node classes, so the longer date is known by its value.
pub(super) fn cuts_a_longer_date(base: &Value, c: &Ctx<'_>) -> bool {
    let is_dated = |value: &Value| match c.time_of(value) {
        Some(TimeValue::Point { point, .. }) => point.date != DateSpec::None,
        Some(TimeValue::Range { range: Range::Between { start, .. } | Range::For { start, .. }, .. }) => {
            start.date.is_day() && start.time != TimeOfDay::None
        }
        _ => false,
    };
    c.joins_previous(c.end)
        && (c.start..c.end).any(|pos| {
            let nodes = || c.chart.starting_at(pos).map(|(_, n)| (n.end as usize, &n.value));
            nodes().any(|(end, value)| end == c.end && value == base)
                && nodes().any(|(end, value)| {
                    let longer = Ctx { start: pos, end, ..*c };
                    end > c.end && is_dated(value) && !longer.has_paragraph_break() && !longer.has_skipped_address()
                })
        })
}

/// Whether `date` names the day `year`/`month`/`day`/`weekday` more
/// precisely: it keeps each field the day sets and sets one the day
/// leaves open. That is a year on a month day whose year is open
/// (`july 20` before `2026`), a month on a bare day of the month (`the
/// 20th` before `of july`), or a day of the month on a weekday
/// (`monday` before `july 27`), where the longer date may leave the
/// weekday out. The same day unchanged (`july 20 2026` before `early
/// morning`) refines nothing.
fn refines_the_day(date: DateSpec, year: YearRef, month: u8, day: u8, weekday: u8) -> bool {
    let DateSpec::Cal { year: y2, month: m2, day: d2, weekday: w2 } = date else { return false };
    let keeps = (day == 0 || d2 == day)
        && (month == 0 || m2 == month)
        && (weekday == 0 || w2 == weekday || w2 == 0)
        && (year == YearRef::Any || y2 == year);
    let opens = (day == 0 && d2 != 0) || (month == 0 && m2 != 0) || (year == YearRef::Any && y2 != YearRef::Any);
    keeps && opens
}

/// Whether the head of `n` words that opens the match is the tail of a
/// longer cue-table head: `less than` in `no less than`, `more than` in
/// `no more than`. The longer head is the one written, and it has the
/// other polarity, so where it declines the span (a whole count of
/// working days, a clock with no day, a clock length from a whole day)
/// its tail does not bind in its place.
fn tail_of_longer_head(c: &Ctx<'_>, n: usize) -> bool {
    n < 3 && c.start > 0 && cue_at(c, c.start - 1, n + 1).is_some()
}

/// `more than 3 days starting tomorrow`: on or after the end of the span.
pub(in crate::lang) fn b_more_starting(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!tail_of_longer_head(c, 2)).then_some(())?;
    lower_value(v, c)
}

/// `less than 3 days starting tomorrow`: the span itself.
pub(in crate::lang) fn b_less_starting(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!tail_of_longer_head(c, 2) && !clock_length_from_a_day(v, c) && !cuts_a_part_of_day(v, c)).then_some(())?;
    b_for(v, c)
}

/// A lower cue-table head of `n` words before the span: `at least 3 days
/// starting tomorrow` is on or after the end of the span. A line break
/// inside the match keeps the head apart, as before a moved point.
pub(in crate::lang) fn b_lower_starting(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    matches!(cue, ComparisonCue::Gt | ComparisonCue::Gte).then_some(())?;
    (!tail_of_longer_head(c, n)).then_some(())?;
    lower_value(v, c)
}

/// An upper cue-table head of `n` words before the span: `at most 3 days
/// starting tomorrow` is the span itself, as `less than` is.
pub(in crate::lang) fn b_upper_starting(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    matches!(cue, ComparisonCue::Lt | ComparisonCue::Lte).then_some(())?;
    (!tail_of_longer_head(c, n) && !clock_length_from_a_day(v, c) && !cuts_a_part_of_day(v, c)).then_some(())?;
    b_for(v, c)
}

/// The rules for a list of heads before `<length> starting|beginning
/// <point>`, one rule per head and connector. The builder checks the
/// words against the cue table, so a list only says which word sequences
/// may start such a match.
macro_rules! headed {
    ($dim:ident, $build:path, $([$($w:literal),+]),+ $(,)?) => {
        &[$(r(concat!("headed" $(, "_", $w)+, "_starting"), $dim, 0,
            &[$(word($w),)+ node(DUR), word("starting"), opt_word("from"), opt_word("on"), node(DPOINT)],
            |v, c| $build(v, c, [$($w),+].len())),
        r(concat!("headed" $(, "_", $w)+, "_beginning"), $dim, 0,
            &[$(word($w),)+ node(DUR), word("beginning"), opt_word("on"), node(DPOINT)],
            |v, c| $build(v, c, [$($w),+].len())),)+]
    };
}

/// A lower head before the span: on or after the end of the span.
pub(in crate::lang::en::time) static HEAD_LOWER: &[Rule] = lower_heads!(headed, MODED, b_lower_starting);

/// An upper head before the span: the span itself.
pub(in crate::lang::en::time) static HEAD_UPPER: &[Rule] = upper_heads!(headed, RANGE, b_upper_starting);
