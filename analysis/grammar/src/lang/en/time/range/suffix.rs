//! Trailing upper bounds on a calendar point: `2016 or earlier`,
//! `tomorrow or before`, `Friday and earlier`. A clock before `or earlier`
//! has rules of its own, which let a word follow the bound.

use turbo_analysis_layers::Relation;

use super::modifiers::relate;
use super::{Ctx, DPOINT, MODED, Rule, TimeOfDay, Value, node, plain, rr, word};

/// The point before the suffix, bounded from above. `or earlier` leaves a
/// clock and `now` to their own rules.
pub(in crate::lang) fn b_until_first(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // A bound already said in front keeps its own reading: `before 2016`.
    if c.before().is_some_and(|p| matches!(c.word(p), "before" | "after" | "since" | "until" | "till" | "by")) {
        return None;
    }
    let instant = matches!(plain(c, &v[0])?.time, TimeOfDay::Clock(_) | TimeOfDay::Now);
    if instant && c.word(c.end - 1) == "earlier" && c.word(c.end - 2) == "or" {
        return None;
    }
    relate(c, &v[0], Relation::Until)
}

pub(super) static RULES: &[Rule] = &[
    rr("moded_or_earlier", MODED, &[node(DPOINT), word("or"), word("earlier")], b_until_first),
    rr("moded_or_before", MODED, &[node(DPOINT), word("or"), word("before")], b_until_first),
    rr("moded_and_earlier", MODED, &[node(DPOINT), word("and"), word("earlier")], b_until_first),
    rr("moded_and_before", MODED, &[node(DPOINT), word("and"), word("before")], b_until_first),
];
