//! A comparator head before a point moved by a duration: `at most 3 days
//! ago`, `over 3 days after christmas`, `at least 2 weeks from today`,
//! or after the move word: `in at most 3 days`, `hace al menos 3 días`.
//! The head bounds the distance moved, as `more than 3 days ago` does,
//! and the bound on the moved point follows from the direction of the
//! move. The heads are read through the shared cue table
//! [`crate::time::comparison_cue`], so a head here states the same
//! inequality it states on a bare duration (`at most 3 days` is at most
//! three days long).

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Rule, node, word};
use crate::time::spec::{DateSpec, Point};
use crate::time::{ComparisonCue, TimeValue, comparison_cue};
use crate::value::Value;

use super::compose::moved_from_now;
use super::duration::duration_of;
use super::{DT, MODED, SHIFT_LENGTH, emit, r, tval};

/// The cue said by the `n` words at `at`, when the table reads all of
/// them as one head. The negated Spanish link `no más de` (`no menos
/// de`) reads as the table reads `no more than` (`no less than`), as the
/// duration rules read `más de` as `more than`.
fn cue_at(c: &Ctx<'_>, at: usize, n: usize) -> Option<ComparisonCue> {
    let mut words = [""; 3];
    for (k, w) in words.iter_mut().enumerate().take(n) {
        *w = c.word(at + k);
    }
    match words {
        ["no", "mas", "de"] => words = ["no", "more", "than"],
        ["no", "menos", "de"] => words = ["no", "less", "than"],
        _ => {}
    }
    match comparison_cue(&words[..n])? {
        (taken, cue) if taken == n => Some(cue),
        _ => None,
    }
}

/// The bound `cue` puts on `point`, a point moved by a duration.
///
/// Into the past, a longer move is earlier: `over 3 days ago` is before
/// the day three days back, `at most 3 days ago` is that day or later,
/// `at least 3 days ago` is that day or earlier. Into the future, a
/// longer move is later: `over 3 days after christmas` is after the day
/// it lands on, `at most 2 weeks from today` is that day or earlier. A
/// strict upper bound on a move into the past reads as `less than 3 days
/// ago` does: from that day for a calendar move, after that hour for a
/// clock move.
fn bound(c: &Ctx<'_>, cue: ComparisonCue, point: Point, past: bool) -> Option<Value> {
    let clock = point.shift.parts().iter().any(|(u, _)| u.is_clock());
    let relation = match (cue, past) {
        (ComparisonCue::Gt, true) | (ComparisonCue::Lt, false) => Relation::Before,
        (ComparisonCue::Gt, false) => Relation::After,
        (ComparisonCue::Lt, true) if clock => Relation::After,
        (ComparisonCue::Lt | ComparisonCue::Lte, true) | (ComparisonCue::Gte, false) => Relation::Since,
        (ComparisonCue::Gte, true) | (ComparisonCue::Lte, false) => Relation::Until,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
}

/// The plain point of `v` and whether it was moved into the past, when
/// a duration moved it one way. A point no duration moved, or one moved
/// both ways, has no distance for a head to bound.
fn moved(c: &Ctx<'_>, v: &Value, first: usize) -> Option<(Point, bool)> {
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if !modifier.is_none() || matches!(point.date, DateSpec::ShiftedWeekday { .. }) {
        return None;
    }
    let parts = point.shift.parts();
    // `the day before Christmas` names a date. Its internal one-day
    // shift computes the date, so compare the date directly.
    let adjacent = first + 2 < c.end
        && c.word(first) == "the"
        && c.word(first + 1) == "day"
        && matches!(c.word(first + 2), "before" | "after");
    let past = if parts.is_empty() {
        return None;
    } else if adjacent {
        false
    } else if parts.iter().all(|&(_, k)| k == 0) {
        // Zero has no sign. Its direction comes from the move word.
        (first..c.end).any(|i| matches!(c.word(i), "ago" | "before" | "hace" | "antes"))
    } else if parts.iter().all(|&(_, k)| k <= 0) {
        true
    } else if parts.iter().all(|&(_, k)| k >= 0) {
        false
    } else {
        return None;
    };
    Some((point, past))
}

/// `greater than 2016`, `greater than 3pm`: after the point. A point
/// moved by a duration is left to the heads here, so `greater than 3
/// days ago` bounds the distance as `more than 3 days ago` does.
pub(crate) fn b_greater_than(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let head_words = if c.word(c.start) == "year" { 3 } else { 2 };
    if moved(c, v.last()?, c.start + head_words).is_some() {
        return None;
    }
    super::range::b_after(v, c)
}

/// A head of `n` words before the moved point that ends the match:
/// `at most 3 days ago`.
pub(crate) fn head_before(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    let (point, past) = moved(c, v.last()?, c.start + n)?;
    bound(c, cue, point, past)
}

/// A head of `n` words after the move word that starts the match, and
/// the duration moved: `in at most 3 days`, `hace al menos 3 días`. The
/// head bounds the move as it does before the moved point.
pub(crate) fn head_after(v: &[Value], c: &Ctx<'_>, n: usize, past: bool) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    // An `ago` tail moves the point into the past, so the future
    // move after `in` does not hold when `ago` follows the duration.
    if !past && c.word(c.start) == "in" && c.after().is_some_and(|a| c.word(a) == "ago") {
        return None;
    }
    let cue = cue_at(c, c.start + 1, n)?;
    bound(c, cue, moved_from_now(duration_of(c, v.last()?)?, past), past)
}

/// The rules for a list of heads before a moved point. The builder
/// checks the words against the cue table, so a list only says which
/// word sequences may start such a match.
macro_rules! before {
    ($([$($w:literal),+]),+ $(,)?) => {
        &[$(r(concat!("moded" $(, "_", $w)+, "_dt"), MODED, 0, &[$(word($w),)+ node(DT)], |v, c| {
            $crate::lang::en::time::compared::head_before(v, c, [$($w),+].len())
        }),)+]
    };
}
pub(crate) use before;

/// The rules for a list of heads after the move word `$move`, which
/// moves into the past when `$past` is true.
macro_rules! after {
    ($move:literal, $past:literal, $([$($w:literal),+]),+ $(,)?) => {
        &[$(r(concat!("moded_", $move $(, "_", $w)+, "_dur"), MODED, 0, &[word($move), $(word($w),)+ node(SHIFT_LENGTH)], |v, c| {
            $crate::lang::en::time::compared::head_after(v, c, [$($w),+].len(), $past)
        }),)+]
    };
}
pub(crate) use after;

/// The English heads. `more than` and `less than` bound the duration
/// itself and reach a moved point through it. `greater than` and
/// `higher than` state the same inequality as `more than`, so they bound
/// the distance moved too (`greater than 3 days ago` is before that
/// day). With an unmoved point, `greater than` compares the point
/// ([`b_greater_than`]). `later than` and `earlier than` compare the
/// point even when it was moved. `min` also reads as a minute (`a min`),
/// so use `minimum` or `minimum of` for the head.
macro_rules! english_heads {
    ($rules:ident $(, $arg:literal)*) => {
        $rules!(
            $($arg,)*
            ["over"],
            ["above"],
            ["exceeding"],
            ["under"],
            ["below"],
            ["max"],
            ["maximum"],
            ["minimum"],
            ["at", "least"],
            ["at", "most"],
            ["up", "to"],
            ["no", "less"],
            ["no", "more"],
            ["fewer", "than"],
            ["greater", "than"],
            ["higher", "than"],
            ["lower", "than"],
            ["no", "over"],
            ["not", "over"],
            ["no", "above"],
            ["not", "above"],
            ["no", "exceeding"],
            ["not", "exceeding"],
            ["no", "under"],
            ["not", "under"],
            ["no", "below"],
            ["not", "below"],
            ["max", "of"],
            ["maximum", "of"],
            ["minimum", "of"],
            ["no", "more", "than"],
            ["not", "more", "than"],
            ["no", "less", "than"],
            ["not", "less", "than"],
            ["no", "fewer", "than"],
            ["not", "fewer", "than"],
            ["no", "greater", "than"],
            ["no", "higher", "than"],
            ["no", "lower", "than"],
            ["not", "greater", "than"],
            ["not", "higher", "than"],
            ["not", "lower", "than"],
            ["a", "max", "of"],
            ["a", "maximum", "of"],
            ["a", "minimum", "of"],
        )
    };
}

pub(super) static RULES: &[Rule] = english_heads!(before);

/// `in at most 3 days`: a head after `in`.
pub(super) static IN: &[Rule] = english_heads!(after, "in", false);
