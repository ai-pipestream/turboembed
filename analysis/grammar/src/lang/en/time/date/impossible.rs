//! Named days no month holds (`Feb 30`, `April 31`) and the ranges they end.

use super::*;

/// Keep the unresolved endpoint, including its own year, ahead of
/// shorter readings that would reuse its words. A bare February 29 can
/// still resolve in a leap year. Do not change numeric date selection.
/// A DATE reserves its whole span even with no range around it, so no
/// valid fragment can reuse the impossible day's words; an MD keeps the
/// historical competition (`May 30 Feb`) unless joined to a range.
pub(in crate::lang::en::time) fn impossible_named_day_with_join(c: &Ctx<'_>, value: &Value, need_join: bool) -> bool {
    let Some(DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. }) = date_of(c, value) else { return false };
    let year = if let YearRef::Abs(y) = year { i32::from(y) } else { 2000 };
    // A day whose number starts a unit or amount is no date at all.
    if c.lexed.lexemes.get(c.end).is_some_and(|_| {
        c.joins_previous(c.end)
            && (crate::lang::english_count_unit(c.word(c.end)) || matches!(c.word(c.end), "%" | "°"))
    }) {
        return false;
    }
    // Away from a range or a second date leave the competition alone
    // (`May 30 Feb`, `Feb 30 days`). A bare day after the connector is
    // a day pair, not a second date (`feb 30 to 28` stays one range).
    let join = |i| c.word(i) == "and" || c.chart.starting_at(i).any(|(_, n)| n.dim == super::super::TO);
    let month_in = |n: &crate::engine::Node| {
        (n.start..n.end).any(|l| ENGLISH_TIMES.lexicon().lookup(c.word(l as usize)).iter().any(|e| e.dim == MONTH))
    };
    let other_date = |i| c.chart.starting_at(i).any(|(_, n)| matches!(n.dim, DATE | MONTHD) && month_in(n));
    turbo_analysis_layers::Date::new(year, m, d).is_none()
        && (!need_join || c.before().is_some_and(join) || c.after().is_some_and(|i| join(i) && other_date(i + 1)))
        && (c.start..c.end).any(|i| ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH))
}

/// `Feb 30 kg`: a February 30 that starts a unit is no date at all, and
/// `April 31 May 2`: a day-first month-day whose digits complete an
/// impossible date with the month before it yields (a year makes it a
/// complete date of its own: `April 31 May 2026` keeps both readings).
pub(in crate::lang::en::time) fn impossible_md(c: &Ctx<'_>, value: &Value) -> bool {
    let Some(DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. }) = date_of(c, value) else { return false };
    if turbo_analysis_layers::Date::new(2000, m, d).is_none()
        && c.lexed.lexemes.get(c.end).is_some_and(|_| {
            c.joins_previous(c.end)
                && (crate::lang::english_count_unit(c.word(c.end)) || matches!(c.word(c.end), "%" | "°"))
        })
    {
        return true;
    }
    if !matches!(year, YearRef::Any) || ENGLISH_TIMES.lexicon().lookup(c.word(c.start)).iter().any(|e| e.dim == MONTH) {
        return false;
    }
    let Some(prev) = c.start.checked_sub(1) else { return false };
    c.joins_previous(c.start) && crate::lang::impossible_month_day(c.word(prev), c.word(c.start))
}

/// Day 31 of a short month never builds a DATE. Don't select a range
/// ending on that month or starting on just its month or year: let the
/// chart return the other endpoint independently.
pub(in crate::lang::en::time) fn clipped_range(c: &Ctx<'_>, value: &Value) -> bool {
    use crate::lang::{impossible_month_day, is_ordinal_suffix, is_thirty_first};
    use crate::time::spec::Range;
    let Some(TimeValue::Range { range: Range::Between { start, end, .. }, .. }) = c.time_of(value) else {
        return false;
    };
    // A month-range whose day endpoint no year can hold never resolves
    // (`between Jan and Feb 30`); refusing it frees the month-range end.
    // Day-to-day pairs stay the unresolved range they are (`feb 30 to 28`).
    let month_end = |date: DateSpec| matches!(date, DateSpec::Cal { day: 0, .. });
    let impossible = |date: DateSpec| match date {
        DateSpec::Cal { year, month: m @ 1..=12, day: d @ 29..=31, .. } => {
            let y = if let YearRef::Abs(v) = year { i32::from(v) } else { 2000 };
            turbo_analysis_layers::Date::new(y, m, d).is_none()
        }
        _ => false,
    };
    if impossible(start.date) && month_end(end.date) || impossible(end.date) && month_end(start.date) {
        return true;
    }
    if matches!(end.date, DateSpec::Cal { day: 0, month: 1.., .. }) && c.joins_previous(c.end) {
        let month = c.end - 1;
        // `June the 31st`, `June, 31st`: the day sits behind `the` or
        // a comma or dot; walk to the digits before asking the calendar.
        let mut day = c.end;
        while c.joins_previous(day) && (c.word(day) == "the" || c.is_punct(day, ',') || c.is_punct(day, '.')) {
            day += 1;
        }
        let next = day + 1;
        let spelled = c.joins_previous(next) && is_thirty_first(c.word(day), c.word(next));
        if c.lexed.lexemes.get(day).is_some()
            && c.joins_previous(day)
            && impossible_month_day(c.word(month), if spelled { "31" } else { c.word(day) })
        {
            // An ordinal ending names the day (`June 31st`, `June thirty
            // first`): it counts no unit, and its bare day is no other date.
            let suffixed = spelled || c.joins_previous(next) && c.lexeme(next).glued && is_ordinal_suffix(c.word(next));
            let past = next + usize::from(suffixed);
            // The number may instead start a duration, quantity or the
            // next date (`between March and April 31 May 2026`).
            return !c.joins_previous(next)
                || !(!suffixed
                    && (crate::lang::english_count_unit(c.word(next)) || matches!(c.word(next), "%" | "°"))
                    || c.chart
                        .starting_at(day)
                        .any(|(_, n)| (n.dim == DATE || n.dim == super::super::DUR) && n.end as usize > past));
        }
    }
    // `from 5 May to 31st June`: the end day resolved against the
    // start's month while a month right after the node cannot hold it.
    if let DateSpec::Cal { month: end_month, day: end_day @ 1.., .. } = end.date
        && month_cannot_hold(c, c.end, end_day, end_month)
    {
        return true;
    }
    if !matches!(start.date, DateSpec::Cal { day: 0, .. }) || !c.joins_previous(c.start) {
        return false;
    }
    let mut prev = c.start - 1;
    if c.lexeme(c.start).kind != Kind::Numeral {
        // `the 31st of June to July 5`: the day's digits sit behind
        // `of` and the glued ordinal ending.
        if c.word(prev) == "of" && c.joins_previous(prev) {
            prev -= 1;
        }
        if prev > 0 && c.lexeme(prev).glued && is_ordinal_suffix(c.word(prev)) {
            prev -= 1;
        }
        return impossible_month_day(c.word(c.start), c.word(prev));
    }
    if c.is_punct(prev, ',') && c.joins_previous(prev) {
        prev -= 1;
    }
    c.joins_previous(prev)
        && (impossible_month_day(c.word(prev - 1), c.word(prev))
            || impossible_month_day(c.word(prev), c.word(prev - 1)))
}
