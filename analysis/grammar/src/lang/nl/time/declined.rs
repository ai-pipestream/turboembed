//! The tail of a declined `binnen` conjunction: `binnen een uur en twee
//! werkdagen vanaf nu` names no window, and `vanaf nu` is no bound of its
//! own.

use super::{DPOINT, DUR, DUTCH_TIMES, RANGE, UNIT};
use crate::engine::{Ctx, Grammar, Rule, node, opt_word, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range::declined_tail;
use crate::value::Value;

fn b_declined_tail(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    declined_tail(v, c, DUTCH_TIMES.lexicon(), UNIT)
}

pub(super) static RULES: &[Rule] = &[
    r(
        "range_within_declined_from",
        RANGE,
        0,
        &[node(RANGE), opt_word(","), word("vanaf"), node(DPOINT)],
        b_declined_tail,
    ),
    r("range_within_declined_and", RANGE, 0, &[node(RANGE), opt_word(","), word("en"), node(DUR)], b_declined_tail),
];
