//! Signed bounds: `>= las 3`, `≥ el lunes`, `⩽ mañana`, `> las 3`, `< el
//! 3 de mayo`. A sign before a point bounds it: `>=` reads since, `<=`
//! until, `>` after and `<` before. The rules come right after the
//! starting rules and before the other modified readings (see
//! [`super::rule_parts`]).

use crate::engine::{Ctx, Rule, node, word};
use crate::value::Value;

use super::super::{ART, BARE, DPOINT, HOUR_ART, MODED, RANGE};
use super::{en, rr, signed_bound, signed_gt_lt};

/// `> las 3`: after a sign, `la` or `las` and a bare hour are a clock
/// only where the clause ends (see [`super::super::symbolic_bare_allowed`]),
/// so `> las 3 en stock` and `> el 3%` compare nothing.
fn signed_bare(v: &[Value], c: &Ctx<'_>, article: usize, bound: crate::engine::Build) -> Option<Value> {
    super::super::symbolic_bare_allowed(c, c.start + article).then_some(())?;
    signed_bound(v, c, bound)
}

pub(super) static RULES: &[Rule] = &[
    rr("moded_ge", MODED, &[word(">"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_art", MODED, &[word(">"), word("="), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_sym", MODED, &[word("\u{2265}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_sym_art", MODED, &[word("\u{2265}"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_slant", MODED, &[word("\u{2a7e}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_slant_art", MODED, &[word("\u{2a7e}"), node(ART), node(DPOINT)], |v, c| {
        signed_bound(v, c, en::b_since)
    }),
    rr("moded_le", MODED, &[word("<"), word("="), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_art", MODED, &[word("<"), word("="), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_sym", MODED, &[word("\u{2264}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_sym_art", MODED, &[word("\u{2264}"), node(ART), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_slant", MODED, &[word("\u{2a7d}"), node(DPOINT)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_slant_art", MODED, &[word("\u{2a7d}"), node(ART), node(DPOINT)], |v, c| {
        signed_bound(v, c, en::b_until)
    }),
    rr("moded_gt", MODED, &[word(">"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_after)
    }),
    rr("moded_gt_art", MODED, &[word(">"), node(ART), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_after)
    }),
    rr("moded_lt", MODED, &[word("<"), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_before)
    }),
    rr("moded_lt_art", MODED, &[word("<"), node(ART), node(DPOINT)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_before)
    }),
    rr("moded_ge_art_bare", MODED, &[word(">"), word("="), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_since)
    }),
    rr("moded_ge_sym_art_bare", MODED, &[word("\u{2265}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_ge_slant_art_bare", MODED, &[word("\u{2a7e}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_since)
    }),
    rr("moded_le_art_bare", MODED, &[word("<"), word("="), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 2, en::b_until)
    }),
    rr("moded_le_sym_art_bare", MODED, &[word("\u{2264}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_le_slant_art_bare", MODED, &[word("\u{2a7d}"), node(HOUR_ART), node(BARE)], |v, c| {
        signed_bare(v, c, 1, en::b_until)
    }),
    rr("moded_gt_art_bare", MODED, &[word(">"), node(HOUR_ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_after)),
    rr("moded_lt_art_bare", MODED, &[word("<"), node(HOUR_ART), node(BARE)], |v, c| signed_bare(v, c, 1, en::b_before)),
    // A counted stretch from the reference takes the sign's bound, as a
    // point does (#4729).
    rr("moded_ge_counted", MODED, &[word(">"), word("="), node(RANGE)], |v, c| signed_bound(v, c, en::b_since)),
    rr("moded_ge_art_counted", MODED, &[word(">"), word("="), node(ART), node(RANGE)], |v, c| {
        signed_bound(v, c, en::b_since)
    }),
    rr("moded_le_counted", MODED, &[word("<"), word("="), node(RANGE)], |v, c| signed_bound(v, c, en::b_until)),
    rr("moded_le_art_counted", MODED, &[word("<"), word("="), node(ART), node(RANGE)], |v, c| {
        signed_bound(v, c, en::b_until)
    }),
    rr("moded_gt_counted", MODED, &[word(">"), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_after)
    }),
    rr("moded_gt_art_counted", MODED, &[word(">"), node(ART), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_after)
    }),
    rr("moded_lt_counted", MODED, &[word("<"), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_before)
    }),
    rr("moded_lt_art_counted", MODED, &[word("<"), node(ART), node(RANGE)], |v, c| {
        signed_gt_lt(v, c, crate::lang::es::unit::measure_unit_word, en::b_before)
    }),
];

#[cfg(test)]
mod tests {
    use crate::engine::Grammar;
    use crate::lang::es::time::{SPANISH_QUERY_TIMES, SPANISH_TIMES};

    /// The lower rule index wins a tie between two readings of one score,
    /// so the signed bounds keep their place in both grammars: right after
    /// the starting rules (`moded_empezando` last) and right before
    /// `moded_y_mas_tarde`, from `moded_ge` to `moded_lt_art_counted`.
    #[test]
    fn signed_bounds_keep_their_place_in_the_rule_order() {
        let own: Vec<&str> = super::RULES.iter().map(|r| r.name).collect();
        assert_eq!((own.len(), own[0], own[own.len() - 1]), (32, "moded_ge", "moded_lt_art_counted"));
        for grammar in [&SPANISH_TIMES, &SPANISH_QUERY_TIMES] {
            let names: Vec<&str> = grammar.rules().iter().map(|r| r.name).collect();
            let first = names.iter().position(|n| *n == "moded_empezando").expect("a starting rule") + 1;
            assert_eq!(names[first..first + own.len()], own[..], "{}", grammar.name());
            assert_eq!(names[first + own.len()], "moded_y_mas_tarde", "{}", grammar.name());
        }
    }
}
