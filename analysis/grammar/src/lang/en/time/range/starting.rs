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
//! month day without a year opens its span in the reference's year, so
//! the end pins it there, as the span does.

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Rule, node, opt_word, word};
use crate::time::comparison::horizontal_gaps;
use crate::time::duration::{MILLI, Unit};
use crate::time::spec::{DateSpec, Point, TimeOfDay, YearRef};
use crate::time::{ComparisonCue, TimeValue};
use crate::value::Value;

use super::super::compared::{cue_at, lower_heads, upper_heads};
use super::super::duration::duration_of;
use super::super::{DPOINT, DUR, MODED, RANGE, emit, r, tval};
use super::b_for;

/// On or after the end of the span the plain length `v[0]` opens on the
/// plain point `v[last]`, as `more than 3 days after today` is past the
/// moved day. A whole count of working days ends its span by counting
/// the start day, which no shift of the start states, so the bound
/// declines it and the bare span keeps the words. A month day without a
/// year opens its span in the reference's year, so the end pins it
/// there, as the span does (`more than 2 weeks starting May 20th` is on
/// or after the June of this year the bare span ends in).
fn lower_value(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let length = duration_of(c, &v[0])?;
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || !point.shift.is_zero() {
        return None;
    }
    if matches!(length.parts(), [(Unit::BusinessDay | Unit::Weekday, n)] if n % MILLI == 0) {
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

/// `more than 3 days starting tomorrow`: on or after the end of the span.
pub(in crate::lang) fn b_more_starting(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    lower_value(v, c)
}

/// A lower cue-table head of `n` words before the span: `at least 3 days
/// starting tomorrow` is on or after the end of the span. A line break
/// inside the match keeps the head apart, as before a moved point.
pub(in crate::lang) fn b_lower_starting(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    matches!(cue, ComparisonCue::Gt | ComparisonCue::Gte).then_some(())?;
    lower_value(v, c)
}

/// An upper cue-table head of `n` words before the span: `at most 3 days
/// starting tomorrow` is the span itself, as `less than` is.
pub(in crate::lang) fn b_upper_starting(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    matches!(cue, ComparisonCue::Lt | ComparisonCue::Lte).then_some(())?;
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
