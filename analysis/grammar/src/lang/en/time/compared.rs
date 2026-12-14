//! A comparator head before a point moved by a duration: `at most 3 days
//! ago`, `over 3 days after christmas`, `at least 2 weeks from today`.
//! The head bounds the distance moved, as `more than 3 days ago` does,
//! and the bound on the moved point follows from the direction of the
//! move. The heads are read through the shared cue table
//! [`crate::time::comparison_cue`], so a head here states the same
//! inequality it states on a bare duration (`at most 3 days` is at most
//! three days long).

use turbo_analysis_layers::{Modifier, Relation};

use crate::engine::{Ctx, Rule, node, word};
use crate::time::spec::{DateSpec, Point, Range, TimeOfDay};
use crate::time::{ComparisonCue, Duration, TimeValue, comparison_cue};
use crate::value::Value;

use super::compose::today;
use super::{DT, MODED, emit, r, tval};

/// The bound a head of the match's first `n` words puts on the moved
/// point after it.
///
/// Into the past, a longer move is earlier: `over 3 days ago` is before
/// the day three days back, `at most 3 days ago` is that day or later,
/// `at least 3 days ago` is that day or earlier. Into the future, a
/// longer move is later: `over 3 days after christmas` is after the day
/// it lands on, `at most 2 weeks from today` is that day or earlier. A
/// strict upper bound on a move into the past reads as `less than 3 days
/// ago` does: from that day for a calendar move, after that hour for a
/// clock move.
fn compared(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let mut words = [""; 3];
    for (k, w) in words.iter_mut().enumerate().take(n) {
        *w = c.word(c.start + k);
    }
    let (taken, cue) = comparison_cue(&words[..n])?;
    if taken != n {
        return None;
    }
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v.last()?)? else { return None };
    if !modifier.is_none() || matches!(point.date, DateSpec::ShiftedWeekday { .. }) {
        return None;
    }
    let parts = point.shift.parts();
    let first = c.start + n;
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
    let clock = parts.iter().any(|(u, _)| u.is_clock());
    if cue == ComparisonCue::Lt
        && !adjacent
        && let Some(window) = strict_window(c, first, point, past, clock)
    {
        return emit(c, window);
    }
    let relation = match (cue, past) {
        (ComparisonCue::Gt, true) | (ComparisonCue::Lt, false) => Relation::Before,
        (ComparisonCue::Gt, false) | (ComparisonCue::Lt, true) => Relation::After,
        (ComparisonCue::Lte, true) | (ComparisonCue::Gte, false) => Relation::Since,
        (ComparisonCue::Gte, true) | (ComparisonCue::Lte, false) => Relation::Until,
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
}

/// The window a strict upper head reads, as `less than` does. A move from
/// now (`under 3 days ago`, `under 3 hours from now`) is the window
/// between the moved day or instant and now, the moved one left out. A
/// calendar move from a named day (`under 3 days after christmas`, `under
/// 2 weeks from today`) is the days strictly between the two. A clock move
/// from a named point, or a move from a point that is no day, makes no
/// day window, so the head keeps its strict bound on the moved point,
/// which its negation meets.
fn strict_window(c: &Ctx<'_>, first: usize, point: Point, past: bool, clock: bool) -> Option<TimeValue> {
    let from_now = if clock {
        point.time == TimeOfDay::Now && point.date == DateSpec::default()
    } else {
        point.time == TimeOfDay::None && point.date == today() && !(first..c.end).any(|i| c.word(i) == "today")
    };
    if from_now {
        let relation = if past { Relation::After } else { Relation::Before };
        return Some(TimeValue::Point { point, modifier: Modifier::relation(relation), clip: true });
    }
    if clock || point.time != TimeOfDay::None || !point.date.is_day() {
        return None;
    }
    let length = point.shift;
    Some(TimeValue::range(Range::Toward { point: Point { shift: Duration::ZERO, ..point }, length }))
}

/// A one word head: `over`, `max`.
pub(crate) fn head1(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    compared(v, c, 1)
}

/// A two word head: `at most`, `al menos`.
pub(crate) fn head2(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    compared(v, c, 2)
}

/// A three word head: `no fewer than`, `por lo menos`.
pub(crate) fn head3(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    compared(v, c, 3)
}

/// A rule for one head before a moved point. The builder checks the
/// words against the cue table, so a rule here only says which word
/// sequences may start such a match.
macro_rules! head {
    ($name:literal, $build:expr, $($w:literal),+) => {
        r($name, MODED, 0, &[$(word($w),)+ node(DT)], $build)
    };
}
pub(crate) use head;

/// The English heads. `more than` and `less than` bound the duration
/// itself and reach a moved point through it. `greater than`, `later
/// than` and `earlier than` before a point compare the point (`greater
/// than 3 days ago` is after that day), so they are not heads here, nor
/// is `higher than` beside them. `min` alone also reads as a minute
/// (`a min`), so use `minimum` or `minimum of` for the head.
pub(super) static RULES: &[Rule] = &[
    head!("moded_over_dt", head1, "over"),
    head!("moded_above_dt", head1, "above"),
    head!("moded_exceeding_dt", head1, "exceeding"),
    head!("moded_under_dt", head1, "under"),
    head!("moded_below_dt", head1, "below"),
    head!("moded_max_dt", head1, "max"),
    head!("moded_maximum_dt", head1, "maximum"),
    head!("moded_minimum_dt", head1, "minimum"),
    head!("moded_at_least_dt", head2, "at", "least"),
    head!("moded_at_most_dt", head2, "at", "most"),
    head!("moded_up_to_dt", head2, "up", "to"),
    head!("moded_no_less_dt", head2, "no", "less"),
    head!("moded_no_more_dt", head2, "no", "more"),
    head!("moded_no_less_than_dt", head3, "no", "less", "than"),
    head!("moded_not_less_than_dt", head3, "not", "less", "than"),
    head!("moded_fewer_than_dt", head2, "fewer", "than"),
    head!("moded_lower_than_dt", head2, "lower", "than"),
    head!("moded_no_over_dt", head2, "no", "over"),
    head!("moded_not_over_dt", head2, "not", "over"),
    head!("moded_no_above_dt", head2, "no", "above"),
    head!("moded_not_above_dt", head2, "not", "above"),
    head!("moded_no_exceeding_dt", head2, "no", "exceeding"),
    head!("moded_not_exceeding_dt", head2, "not", "exceeding"),
    head!("moded_no_under_dt", head2, "no", "under"),
    head!("moded_not_under_dt", head2, "not", "under"),
    head!("moded_no_below_dt", head2, "no", "below"),
    head!("moded_not_below_dt", head2, "not", "below"),
    head!("moded_max_of_dt", head2, "max", "of"),
    head!("moded_maximum_of_dt", head2, "maximum", "of"),
    head!("moded_minimum_of_dt", head2, "minimum", "of"),
    head!("moded_no_fewer_than_dt", head3, "no", "fewer", "than"),
    head!("moded_not_fewer_than_dt", head3, "not", "fewer", "than"),
    head!("moded_no_lower_than_dt", head3, "no", "lower", "than"),
    head!("moded_not_lower_than_dt", head3, "not", "lower", "than"),
    head!("moded_a_max_of_dt", head3, "a", "max", "of"),
    head!("moded_a_maximum_of_dt", head3, "a", "maximum", "of"),
    head!("moded_a_minimum_of_dt", head3, "a", "minimum", "of"),
];
