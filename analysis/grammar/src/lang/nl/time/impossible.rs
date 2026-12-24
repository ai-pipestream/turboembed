//! Named days a month cannot hold, guarded the way English and Spanish
//! guard theirs: an impossible endpoint stays unresolved ahead of a
//! range, and a range bound on such a day alone is not selected. Dutch
//! puts the day before the month (`31 april`), and its range joins are
//! `tot`, `tot en met`, `t/m` and `tussen .. en`.

use turbo_analysis_layers::Date;

use crate::engine::{Ctx, Grammar, Kind};
use crate::lang::impossible_month_day;
use crate::time::spec::{DateSpec, Range, TimeValue, YearRef};
use crate::value::Value;

use super::{DATE, DUTCH_TIMES, MONTH, MONTHD, TO};

/// The end of the span to reserve for an impossible named day, keeping
/// the unresolved endpoint, including its own year, ahead of a range
/// that would hide its valid neighbour. A bare February 29 can still
/// resolve in a leap year. Do not change numeric date selection.
pub(super) fn impossible_named_day(c: &Ctx<'_>, value: &Value) -> Option<u32> {
    let Some(DateSpec::Cal { year, month: 2, day: day @ 29..=30, .. }) = crate::lang::en::time::date_of(c, value)
    else {
        return None;
    };
    let year = if let YearRef::Abs(y) = year { i32::from(y) } else { 2000 };
    // `tot`, `tot en met` and `t/m` start a TO node; `tussen .. en` a
    // bare `en`. Away from a range leave the usual competition with
    // other dates and lengths alone.
    let join = |i| c.word(i) == "en" || c.chart.starting_at(i).any(|(_, n)| n.dim == TO);
    let other_date = |i| c.chart.starting_at(i).any(|(_, n)| matches!(n.dim, DATE | MONTHD));
    // `tot en met` puts two words between the join and the neighbour.
    let neighbour = |i| (1..=3).any(|step| i + step < c.lexed.len() && other_date(i + step));
    let joined = c.before().is_some_and(join) || c.after().is_some_and(|i| join(i) && neighbour(i));
    if !joined
        || Date::new(year, 2, day).is_some()
        || !(c.start..c.end).any(|i| DUTCH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH))
    {
        return None;
    }
    let Some(join_at) = c.after().filter(|&i| join(i)) else { return Some(c.lexeme(c.end - 1).end) };
    // The impossible day opens the range: its join would surface as an
    // `until` bound on the valid neighbour (`tot 3 maart`). Hold the
    // join's own words so the neighbour reads as its own day.
    let through = c.chart.starting_at(join_at).find(|(_, n)| n.dim == TO).map_or(join_at + 1, |(_, n)| n.end as usize);
    Some(c.lexeme(through - 1).end)
}

/// The day word before a month word, in the Dutch day-first order:
/// `31 april`, `31ste april` (the suffix is its own lexeme, glued to
/// the digits) and `31e april`. Returns the digits, suffix apart.
fn day_before<'a>(c: &'a Ctx<'a>, month: usize) -> Option<&'a str> {
    let mut day = month.checked_sub(1)?;
    if matches!(c.word(day), "ste" | "e") && day >= 1 && c.lexeme(day - 1).kind == Kind::Numeral {
        day -= 1;
    }
    Some(c.word(day))
}

/// Whether the day and the named month right at `month` cannot hold it.
fn impossible_at(c: &Ctx<'_>, month: usize) -> bool {
    month >= 1 && day_before(c, month).is_some_and(|day| impossible_month_day(c.word(month), day))
}

/// Whether the words right before `at` spell a day and a named month
/// the day cannot fit, in the Dutch day-first order: `31 april` or
/// `31 april 2026` before a `tot`.
fn impossible_pair_before(c: &Ctx<'_>, at: usize) -> bool {
    let month_word = |i: usize| DUTCH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH);
    (at.saturating_sub(3)..at).any(|month| month >= 1 && month_word(month) && impossible_at(c, month))
}

/// The `tot` bound that outlives a clipped range: `van 31 april 2026
/// tot 3 mei` keeps the neighbour as its own day, not an `until` bound
/// carrying the join, as the impossible February endpoint does.
pub(super) fn until_after_impossible_month(c: &Ctx<'_>) -> bool {
    matches!(c.word(c.start), "tot")
        && (c.start + 1 >= c.lexed.len() || !matches!(c.word(c.start + 1), "de" | "het"))
        && impossible_pair_before(c, c.start)
}

/// A day 30 or 31 a named month cannot hold never builds a DATE, so a
/// range can bound on the month or year alone and hide the valid
/// neighbour (`van 31 april 2026 tot 3 mei`). Don't select that range:
/// the chart returns the other endpoint and the query layer drops the
/// impossible month reading with its year.
pub(super) fn clipped_range(c: &Ctx<'_>, value: &Value) -> bool {
    let Some(TimeValue::Range { range: Range::Between { start, end, .. }, .. }) = c.time_of(value) else {
        return false;
    };
    let month_word = |i: usize| DUTCH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH);
    if matches!(end.date, DateSpec::Cal { day: 0, month: 1.., .. }) && c.joins_previous(c.end) {
        // The month is the last word or the one before a year, an
        // abbreviation's dot or the day itself.
        let mut month = c.end - 1;
        if !month_word(month) {
            month = month.saturating_sub(1);
            if c.is_punct(month, '.') {
                month = month.saturating_sub(1);
            }
        }
        if month > c.start && month_word(month) && c.joins_previous(month) {
            return impossible_at(c, month);
        }
    }
    // `van 5 mei tot 31ste april 2026`: the range ends on the day, and
    // the month that cannot hold it stands just after the node.
    if c.end < c.lexed.len() && c.joins_previous(c.end) && month_word(c.end) && impossible_at(c, c.end) {
        return true;
    }
    if matches!(start.date, DateSpec::Cal { day: 0, .. }) {
        // Dutch order puts the day before the month inside the first
        // bound: `van 31 april 2026 tot 3 mei`.
        let mut window = c.start..(c.start + 5).min(c.end);
        if window.any(|i| i > 0 && month_word(i) && c.joins_previous(i) && impossible_at(c, i)) {
            return true;
        }
        // With the month bound gone the range can bound on its year
        // alone (`2026 tot 3 mei`); the impossible pair then stands
        // right before the range.
        let mut month = c.start.saturating_sub(1);
        if c.is_punct(month, '.') {
            month = month.saturating_sub(1);
        }
        return month >= 1 && c.joins_previous(c.start) && impossible_at(c, month);
    }
    false
}
