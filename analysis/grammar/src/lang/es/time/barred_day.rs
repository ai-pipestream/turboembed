//! The day in figures of an hour that a negation bars: `15` in `nunca antes
//! de las 9 del 15`.

use super::compose::day_of_relative_month;
use super::day_period::{described_month, month_has, named_month, names_follow};
use super::*;
use crate::engine::{node, word};
use crate::lang::en::time::{date as en, emit_date, r, term};
use crate::time::spec::{DateSpec, MonthRef, YearRef};
use crate::value::Value;

/// Whether the match follows `del`, which names the day of what is before it.
fn after_del(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|i| c.word(i) == "del")
}

/// The day of a month that words describe after it, as the clock rules
/// read it: `3` in `del 3 del muy próximo mes` and in `del 3 del caluroso
/// mes de agosto`.
fn day_of_described_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (day, after) = (u8::try_from(term(&v[0]).0).ok()?, c.after()?);
    if let Some(months) = described_month(c, after) {
        return emit_date(c, DateSpec::RelMonthDayIfAny { months, day });
    }
    let (month, year) = named_month(c, after).filter(|&(m, y)| month_has(m, day, y))?;
    emit_date(c, DateSpec::Cal { year: year.map_or(YearRef::Any, YearRef::Abs), month, day, weekday: 0 })
}

/// `3 del mes de mayo`, `3 del mes de mayo de 2025`: the day of the month
/// that is named, where the month has it.
fn day_of_named_month(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let (year, MonthRef::Abs(month)) = en::month_of(c, &v[1])? else { return None };
    let day = u8::try_from(term(&v[0]).0).ok()?;
    let stated = if let YearRef::Abs(y) = year { Some(y) } else { None };
    (month_has(month, day, stated) && !names_follow(c, c.end)).then_some(())?;
    emit_date(c, DateSpec::Cal { year, month, day, weekday: 0 })
}

/// The day a barred hour leaves standing. A number after `del` is no
/// mention elsewhere, so these readings have a dimension of their own that
/// no other rule takes, and [`phrase_end::refuses`] keeps one only where the
/// barred bound ends with it. An amount is no day (`del 15 %`).
pub(super) static RULES: &[Rule] = &[
    r("barred_day", BARRED_DAY, 0, &[node(MDAY)], |v, c| {
        after_del(c).then_some(())?;
        day_of_described_month(v, c)
            .or_else(|| phrase_end::bare_day_stands(c, true, term(&v[0]).0).then(|| en::b_dom(v, c))?)
    }),
    r(
        "barred_day_named_month",
        BARRED_DAY,
        0,
        &[node(MDAY), word("del"), word("mes"), word("de"), node(MONTHD)],
        |v: &[Value], c| after_del(c).then(|| day_of_named_month(&[v[0], v[1]], c))?,
    ),
    r("barred_day_this_month", BARRED_DAY, 0, &[node(MDAY), node(DE), node(RELW), word("mes")], |v, c| {
        after_del(c).then(|| en::b_rel_month_day(&[v[0], v[2]], c))?
    }),
    r("barred_day_relative_month", BARRED_DAY, 0, &[node(MDAY), word("del"), node(PERIOD)], |v: &[Value], c| {
        after_del(c).then(|| day_of_relative_month(c, &v[0], &v[1]))?
    }),
];
