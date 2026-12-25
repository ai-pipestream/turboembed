//! The day in figures of an hour that a negation bars: `15` in `nunca antes
//! de las 9 del 15`.

use super::compose::day_of_relative_month;
use super::*;
use crate::engine::{node, word};
use crate::lang::en::time::{date as en, r, term};
use crate::value::Value;

/// Whether the match follows `del`, which names the day of what is before it.
fn after_del(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|i| c.word(i) == "del")
}

/// The day a barred hour leaves standing. A number after `del` is no
/// mention elsewhere, so these readings have a dimension of their own that
/// no other rule takes, and [`phrase_end::refuses`] keeps one only where the
/// barred bound ends with it. An amount is no day (`del 15 %`).
pub(super) static RULES: &[Rule] = &[
    r("barred_day", BARRED_DAY, 0, &[node(MDAY)], |v, c| {
        (after_del(c) && phrase_end::bare_day_stands(c, true, term(&v[0]).0)).then(|| en::b_dom(v, c))?
    }),
    r("barred_day_this_month", BARRED_DAY, 0, &[node(MDAY), node(DE), node(RELW), word("mes")], |v, c| {
        after_del(c).then(|| en::b_rel_month_day(&[v[0], v[2]], c))?
    }),
    r("barred_day_relative_month", BARRED_DAY, 0, &[node(MDAY), word("del"), node(PERIOD)], |v: &[Value], c| {
        after_del(c).then(|| day_of_relative_month(c, &v[0], &v[1]))?
    }),
];
