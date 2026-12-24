//! A day that belongs to the month before it (`April 31 May 2`).

use crate::engine::{Ctx, Grammar, Node};
use crate::lang::es::time::{DATE, MD, MONTH, RANGE, SPANISH_TIMES};
use crate::lang::impossible_month_day;

/// Whether the number that opens this date or range completes an
/// impossible date with the month before it while its own month has
/// another day after it: `April 31 May 2` names May 2, not May 31. With
/// no such day (`abril 31 mayo`) or with a year (`April 31 May 2026`)
/// the day-first reading stays.
pub(in crate::lang::es::time) fn takes_day_of_month_before(c: &Ctx<'_>, node: &Node) -> bool {
    let month = |i: usize| SPANISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH);
    matches!(node.dim, MD | DATE | RANGE)
        && c.joins_previous(c.start)
        && impossible_month_day(c.word(c.start - 1), c.word(c.start))
        && (c.start + 1..c.end)
            .find(|&i| month(i))
            .is_some_and(|i| c.chart.starting_at(i).any(|(_, n)| matches!(n.dim, MD | DATE) && n.end as usize >= c.end))
}
