//! Day 31 spelled in two words after or before a month that has no such
//! day (`April thirty first`).

use crate::engine::Ctx;
use crate::lang::{impossible_month_day, is_thirty_first};

/// Whether the month in front of the day at `day`, past `the`, a comma
/// or a dot, has no day 31.
fn short_month_before(c: &Ctx<'_>, day: usize) -> bool {
    let mut at = day;
    while c.joins_previous(at) {
        at -= 1;
        if c.word(at) != "the" && !c.is_punct(at, ',') && !c.is_punct(at, '.') {
            return impossible_month_day(c.word(at), "31");
        }
    }
    false
}

/// Whether the match cuts the `thirty first` of a month without a day
/// 31: `April thirty` before `first`, or `first of April` after
/// `thirty`. No longer day fits the month, so the chart holds only the
/// shorter readings, and neither is the day the text names.
pub(in crate::lang::en::time) fn cuts_impossible_spelled_day(c: &Ctx<'_>) -> bool {
    let spells = |unit: usize| c.joins_previous(unit) && is_thirty_first(c.word(unit - 1), c.word(unit));
    if c.end > 1 && spells(c.end) && short_month_before(c, c.end - 1) {
        return true;
    }
    if !spells(c.start) {
        return false;
    }
    let mut month = c.start + 1;
    if c.joins_previous(month) && c.word(month) == "of" {
        month += 1;
    }
    c.joins_previous(month) && impossible_month_day(c.word(month), "31") || short_month_before(c, c.start - 1)
}
