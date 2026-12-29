//! A sign or relation word bounds a counted stretch from the reference
//! (`>= next 3 days`, `before the next 3 days`): the stretch takes the
//! relation and resolution opens the side the bound leaves open, as a
//! point's does. A negated relation word bounds it as the query negates
//! the word (`not before the next 3 days` is from the stretch on). The
//! counted moves and two-bound ranges keep their own readings.

use super::*;
use crate::engine::{Item, Rule, opt_glued_word};

use super::negated::{b_negated_after, b_negated_before};

const NOT_BEFORE: &[Item] = &[word("not"), word("before"), opt_word("the"), node(RANGE)];
const NOT_AFTER: &[Item] = &[word("not"), word("after"), opt_word("the"), node(RANGE)];
const NO_EARLIER_THAN: &[Item] =
    &[word("no"), word("earlier"), opt_glued_word("-"), word("than"), opt_word("the"), node(RANGE)];
const NOT_EARLIER_THAN: &[Item] =
    &[word("not"), word("earlier"), opt_glued_word("-"), word("than"), opt_word("the"), node(RANGE)];
const NOT_LATER_THAN: &[Item] =
    &[word("not"), word("later"), opt_glued_word("-"), word("than"), opt_word("the"), node(RANGE)];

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
    rr("moded_til_counted", MODED, &[word("til"), opt_word("the"), node(RANGE)], b_until),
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
    rr("moded_not_before_counted", MODED, NOT_BEFORE, b_negated_before),
    rr("moded_no_earlier_than_counted", MODED, NO_EARLIER_THAN, b_negated_before),
    rr("moded_not_earlier_than_counted", MODED, NOT_EARLIER_THAN, b_negated_before),
    rr("moded_not_after_counted", MODED, NOT_AFTER, b_negated_after),
    rr("moded_not_later_than_counted", MODED, NOT_LATER_THAN, b_negated_after),
];
