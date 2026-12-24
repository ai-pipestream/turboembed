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
use crate::time::spec::{Clock, DateSpec, Meridiem, Point, Range, Shown, TimeOfDay};
use crate::time::{ComparisonCue, Duration, TimeValue, comparison_cue};
use crate::value::Value;

pub(crate) mod length;

use super::compose::{moved_from_now, today};
use super::duration::duration_of;
use super::{DT, MODED, SHIFT_LENGTH, emit, r, tval};

/// The cue said by the `n` words at `at`, when the table reads all of
/// them as one head.
pub(crate) fn cue_at(c: &Ctx<'_>, at: usize, n: usize) -> Option<ComparisonCue> {
    let mut words = [""; 3];
    for (k, w) in words.iter_mut().enumerate().take(n) {
        *w = c.word(at + k);
    }
    head_cue(&words[..n])
}

/// The cue all of `words` say as one head. The negated Spanish link `no
/// más de` (`no menos de`) and the Dutch `niet meer dan` (`niet minder
/// dan`) read as the table reads `no more than` (`no less than`), as the
/// duration rules read `más de` as `more than`, and a negated `longer
/// than` or `shorter than` reads as the length it compares.
fn head_cue(words: &[&str]) -> Option<ComparisonCue> {
    let words = match words {
        ["no", "mas", "de"] | ["niet", "meer" | "langer", "dan"] | ["no" | "not", "longer", "than"] => {
            &["no", "more", "than"]
        }
        ["no", "menos", "de"] | ["niet", "minder" | "korter", "dan"] | ["no" | "not", "shorter", "than"] => {
            &["no", "less", "than"]
        }
        _ => words,
    };
    match comparison_cue(words)? {
        (taken, cue) if taken == words.len() => Some(cue),
        _ => None,
    }
}

/// `the day before Christmas` names a date. Its internal one-day shift
/// computes the date, so a head compares the date directly, and the
/// first word after the head is `the day before` or `the day after`.
fn adjacent_date(c: &Ctx<'_>, first: usize) -> bool {
    first + 2 < c.end
        && c.word(first) == "the"
        && c.word(first + 1) == "day"
        && matches!(c.word(first + 2), "before" | "after")
}

/// The bound `cue` puts on `point`, a point moved by a duration.
///
/// Into the past, a longer move is earlier: `over 3 days ago` is before
/// the day three days back, `at most 3 days ago` is that day or later,
/// `at least 3 days ago` is that day or earlier. Into the future, a
/// longer move is later: `over 3 days after christmas` is after the day
/// it lands on, `at most 2 weeks from today` is that day or earlier. A
/// strict upper bound reads the window `less than` reads, between the
/// moved day and the point the move starts from ([`strict_window`]).
fn bound(c: &Ctx<'_>, cue: ComparisonCue, point: Point, past: bool, first: usize) -> Option<Value> {
    let adjacent = adjacent_date(c, first);
    // A fraction of a day or a week bounds the exact clock length, as
    // the same span written in clock units does: `under 1.5 days after
    // christmas` and `under 36 hours after christmas` bound the same
    // moved instant. A length with no exact move keeps its words in a
    // node of its own, which reads nothing, so no part of the phrase
    // reads alone (`under a month and a half after 2026-07-01` bounds
    // nothing).
    // A strict upper head reads a window, and a window ends on a whole
    // second, so a move by a fraction of a second bounds nothing there
    // (`less than 1.5 seconds ago`, `menos de 1,5 segundos después`). Any
    // other head bounds the second the move lands in.
    if cue == ComparisonCue::Lt && !adjacent && point.shift.subsecond().is_none_or(|(_, rest)| rest != 0) {
        return None;
    }
    // An adjacent date keeps its shift as it is, so no exact move is
    // computed for it. A whole length is its own exact move.
    // From today a strict upper head keeps the fraction of a day as
    // it is, as before: its day window has no fraction to stop at, so
    // `under 1.5 days after today` still reads nothing, where a
    // fraction from any other day bounds its exact instant.
    let to_clock = |d: &Duration| d.parts().iter().any(|(u, _)| u.is_clock());
    let point = if adjacent {
        point
    } else {
        let exact = if point.shift.is_whole() { point.shift } else { point.shift.exact_move().unwrap_or(point.shift) };
        let keeps_days =
            cue == ComparisonCue::Lt && !to_clock(&point.shift) && to_clock(&exact) && point.date == today();
        if keeps_days { point } else { Point { shift: exact, ..point } }
    };
    let clock = point.shift.parts().iter().any(|(u, _)| u.is_clock());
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
    // The inclusive head on a move into the past from now is bounded
    // at the instant the move lands on, as a fractional length's move
    // is, not at the end of the day it lands on: `no less than 2 days
    // ago` meets the strict `less than 2 days ago` window at the
    // instant two days back. A move from a named day, `today` said in
    // any of the three languages included, keeps its day bound, and
    // so do the other heads, whose bounds already fall on the moved
    // day's first instant or, into the future, on its last one.
    let point = if past && cue == ComparisonCue::Gte && !clock && from_reference_day(c, first, &point) {
        at_moved_instant(point)?
    } else {
        point
    };
    emit(c, TimeValue::Point { point, modifier: Modifier::relation(relation), clip: false })
}

/// The moved point at its first instant, for an inclusive past head on
/// a calendar move from now. Clock moves already land on an instant. A
/// zero-length move never leaves the instant it starts from, the
/// reference one, so it reads as `now`, not as midnight of the
/// reference day.
pub(crate) fn at_moved_instant(point: Point) -> Option<Point> {
    let parts = point.shift.parts();
    if parts.iter().any(|(u, _)| u.is_clock()) {
        return Some(point);
    }
    if parts.iter().all(|&(_, k)| k == 0) {
        return Some(Point { date: DateSpec::None, time: TimeOfDay::Now, ..point });
    }
    Some(Point { time: TimeOfDay::Clock(Clock::new(0, 0, 0, Shown::Second, Meridiem::Day)?), ..point })
}

/// Whether a head before the length that moved `point` can bound that
/// move here: a move one way, the way the move word says (`forward` for
/// `after` and `from`), as [`moved`] takes it. A point moved back and
/// then forward (`30 minutes after 2 hours ago`) has no distance for a
/// head to bound, and neither has one whose two moves cancel into the
/// other way (`1 hour after 2 hours ago` lands an hour back), which a
/// head would bound the wrong way.
pub(crate) fn bounds_a_move(point: &Point, forward: bool) -> bool {
    let parts = point.shift.parts();
    !parts.is_empty()
        && !matches!(point.date, DateSpec::ShiftedWeekday { .. })
        && parts.iter().all(|&(_, k)| if forward { k >= 0 } else { k <= 0 })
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
    let adjacent = adjacent_date(c, first);
    let past = if parts.is_empty() {
        return None;
    } else if adjacent {
        false
    } else if parts.iter().all(|&(_, k)| k == 0) {
        // Zero has no sign. Its direction comes from the move word.
        (first..c.end).any(|i| matches!(c.word(i), "ago" | "before" | "hace" | "antes" | "geleden" | "voor"))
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

/// Whether the words name today, in any of the three languages.
fn said_today(c: &Ctx<'_>, first: usize) -> bool {
    (first..c.end).any(|i| matches!(c.word(i), "today" | "hoy" | "vandaag"))
}

/// Whether `point` is a calendar move from the reference day with no
/// `today` said, rather than a move from a named day.
fn from_reference_day(c: &Ctx<'_>, first: usize, point: &Point) -> bool {
    point.time == TimeOfDay::None && point.date == today() && !said_today(c, first)
}

/// The window a strict upper head reads, as `less than` does. A move from
/// now (`under 3 days ago`, `under 3 hours from now`, `in under 3 days`)
/// is the window between the moved day or instant and now, the moved one
/// left out. A calendar move from a named day (`under 3 days after
/// christmas`, `under 2 weeks from today`) is the days strictly between
/// the two. A clock move from a named point, or a move from a point that
/// is no day, makes no day window, so the head keeps its strict bound on
/// the moved point, which its negation meets.
fn strict_window(c: &Ctx<'_>, first: usize, point: Point, past: bool, clock: bool) -> Option<TimeValue> {
    // From now, said or not: a written clock length moves the instant
    // now, and a fraction of a day taken exact moves today at 00:00,
    // the same instant when the words do not name today.
    let from_now =
        (point.time == TimeOfDay::Now && point.date == DateSpec::default()) || from_reference_day(c, first, &point);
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

/// A head of `n` words before the moved point that ends the match:
/// `at most 3 days ago`.
pub(crate) fn head_before(v: &[Value], c: &Ctx<'_>, n: usize) -> Option<Value> {
    crate::time::comparison::horizontal_gaps(c, c.start).then_some(())?;
    let cue = cue_at(c, c.start, n)?;
    let (point, past) = moved(c, v.last()?, c.start + n)?;
    bound(c, cue, point, past, c.start + n)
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
    bound(c, cue, moved_from_now(duration_of(c, v.last()?)?, past), past, c.start + 1 + n)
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

macro_rules! words {
    ($([$($w:literal),+]),+ $(,)?) => {
        &[$(&[$($w),+]),+]
    };
}

/// The words of each English head, for a rule that asks whether a head
/// binds in English.
pub(super) static ENGLISH_HEADS: &[&[&str]] = english_heads!(words);

/// `in at most 3 days`: a head after `in`.
pub(super) static IN: &[Rule] = english_heads!(after, "in", false);

/// The English heads that state a lower bound (`Gt`, `Gte`), for rules
/// whose bound depends on the polarity: before a span a lower head reads
/// on or after the end of the span. The two lists split
/// `english_heads!`; the test below holds them to that split.
macro_rules! lower_heads {
    ($rules:ident $(, $arg:tt)*) => {
        $rules!(
            $($arg,)*
            ["over"],
            ["above"],
            ["exceeding"],
            ["minimum"],
            ["at", "least"],
            ["no", "less"],
            ["greater", "than"],
            ["higher", "than"],
            ["no", "under"],
            ["not", "under"],
            ["no", "below"],
            ["not", "below"],
            ["minimum", "of"],
            ["no", "less", "than"],
            ["not", "less", "than"],
            ["no", "fewer", "than"],
            ["not", "fewer", "than"],
            ["no", "lower", "than"],
            ["not", "lower", "than"],
            ["a", "minimum", "of"],
        )
    };
}
pub(crate) use lower_heads;

/// The English heads that state an upper bound (`Lt`, `Lte`): before a
/// span an upper head reads the span itself, as `less than` does.
macro_rules! upper_heads {
    ($rules:ident $(, $arg:tt)*) => {
        $rules!(
            $($arg,)*
            ["under"],
            ["below"],
            ["max"],
            ["maximum"],
            ["at", "most"],
            ["up", "to"],
            ["no", "more"],
            ["fewer", "than"],
            ["lower", "than"],
            ["no", "over"],
            ["not", "over"],
            ["no", "above"],
            ["not", "above"],
            ["no", "exceeding"],
            ["not", "exceeding"],
            ["max", "of"],
            ["maximum", "of"],
            ["no", "more", "than"],
            ["not", "more", "than"],
            ["no", "greater", "than"],
            ["no", "higher", "than"],
            ["not", "greater", "than"],
            ["not", "higher", "than"],
            ["a", "max", "of"],
            ["a", "maximum", "of"],
        )
    };
}
pub(crate) use upper_heads;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The words a `before!` rule name holds between its `moded_` prefix
    /// and its `_dt` suffix. No head word holds an underscore.
    fn head_words(name: &str) -> Vec<&str> {
        name.strip_prefix("moded_").and_then(|s| s.strip_suffix("_dt")).unwrap().split('_').collect()
    }

    /// The lower and upper lists split the English heads, each head on
    /// the side of the inequality the cue table states for it.
    #[test]
    fn the_polarity_lists_split_the_english_heads() {
        let named = |rules: &[Rule]| rules.iter().map(|r| r.name).collect::<BTreeSet<_>>();
        static LOWER_RULES: &[Rule] = lower_heads!(before);
        static UPPER_RULES: &[Rule] = upper_heads!(before);
        static ALL_RULES: &[Rule] = english_heads!(before);
        let (lower, upper, all) = (named(LOWER_RULES), named(UPPER_RULES), named(ALL_RULES));
        assert!(
            lower.is_disjoint(&upper),
            "a head is on both sides: {:?}",
            lower.intersection(&upper).collect::<Vec<_>>()
        );
        assert_eq!(lower.union(&upper).copied().collect::<BTreeSet<_>>(), all, "the split lost or added a head");
        for name in lower {
            let words = head_words(name);
            assert!(
                matches!(comparison_cue(&words), Some((n, ComparisonCue::Gt | ComparisonCue::Gte)) if n == words.len()),
                "{name}"
            );
        }
        for name in upper {
            let words = head_words(name);
            assert!(
                matches!(comparison_cue(&words), Some((n, ComparisonCue::Lt | ComparisonCue::Lte)) if n == words.len()),
                "{name}"
            );
        }
    }
}
