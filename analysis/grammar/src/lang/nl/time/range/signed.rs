//! Signed bounds: `>= 2016`, `≥ maandag`, `<= morgen`, `> 15:00`, `< 14
//! juli`. A sign before a point bounds it as it does in English: `>=`
//! reads since, `<=` until, `>` after and `<` before. The sign takes no
//! article, as the query does not read one after it (`>= de zomer`).

use crate::engine::{Rule, node, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range::{self as en, signed_bound, signed_gt_lt};

use super::super::{DPOINT, MODED};

const fn rr(
    name: &'static str,
    dim: crate::engine::Dim,
    items: &'static [crate::engine::Item],
    build: crate::engine::Build,
) -> Rule {
    r(name, dim, 0, items, build)
}

pub(in crate::lang::nl::time) static RULES: &[Rule] = &[
    rr("moded_ge", MODED, &[word(">"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_sym", MODED, &[word("\u{2265}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_slant", MODED, &[word("\u{2a7e}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_le", MODED, &[word("<"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_sym", MODED, &[word("\u{2264}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_slant", MODED, &[word("\u{2a7d}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_gt", MODED, &[word(">"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::nl::unit::measure_unit_word, en::b_after)
    }),
    rr("moded_lt", MODED, &[word("<"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::nl::unit::measure_unit_word, en::b_before)
    }),
];
