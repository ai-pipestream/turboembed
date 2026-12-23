//! A sign or relation word bounds a counted stretch from the reference
//! (`>= next 3 days`, `before the next 3 days`): the stretch takes the
//! relation and resolution opens the side the bound leaves open, as a
//! point's does. The counted moves and two-bound ranges keep their own
//! readings.

use super::*;
use crate::engine::{Item, Rule};

const fn rr(name: &'static str, dim: crate::engine::Dim, items: &'static [Item], build: crate::engine::Build) -> Rule {
    r(name, dim, 0, items, build)
}

pub(super) static RULES: &[Rule] = &[
    rr("range_moded", RANGE, &[node(MODED)], b_range_moded),
    rr("moded_before_counted", MODED, &[word("before"), opt_word("the"), node(RANGE)], b_before),
    rr("moded_after_counted", MODED, &[word("after"), opt_word("the"), node(RANGE)], b_after),
    rr("moded_since_counted", MODED, &[word("since"), opt_word("the"), node(RANGE)], b_since),
    rr("moded_until_counted", MODED, &[word("until"), opt_word("the"), node(RANGE)], b_until),
    rr("moded_till_counted", MODED, &[word("till"), opt_word("the"), node(RANGE)], b_until),
    rr("moded_ge_counted", MODED, &[word(">"), word("="), opt_word("the"), node(RANGE)], |v, c| {
        signed_bound(v, c, b_since)
    }),
    rr("moded_gt_counted", MODED, &[word(">"), opt_word("the"), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::en::unit::measure_unit_word, b_after)
    }),
    rr("moded_le_counted", MODED, &[word("<"), word("="), opt_word("the"), node(RANGE)], |v, c| {
        signed_bound(v, c, b_until)
    }),
    rr("moded_lt_counted", MODED, &[word("<"), opt_word("the"), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::en::unit::measure_unit_word, b_before)
    }),
];
