//! A bound said loosely: `since around 4pm`, `until around noon`, `by
//! around July 20`. The direction word bounds the point and `around`
//! marks the bound as approximate, as in `before around 2pm`.

use turbo_analysis_layers::Relation;

use super::modifiers::approx_bound;
use super::{Ctx, DPOINT, MODED, Rule, Value, node, rr, word};

pub(in crate::lang) fn b_since_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_range(c)).then(|| approx_bound(c, v.last()?, Relation::Since))?
}

pub(in crate::lang) fn b_until_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_range(c)).then(|| approx_bound(c, v.last()?, Relation::Before))?
}

/// Whether a range end follows the point: `since around 4pm to 6pm` and
/// `vanaf omstreeks 1 juli tot 5 juli` are ranges, which the range rules
/// read without the loose bound. The day of a longer point may stand
/// between (`July` in `July 1 to July 5`).
fn opens_range(c: &Ctx<'_>) -> bool {
    let ends = |i: usize| {
        i < c.lexed.len() && (crate::lang::en::time::opens_range_end(c, i) || c.joins_previous(i) && c.word(i) == "tot")
    };
    c.after().is_some_and(|a| ends(a) || c.lexeme(a).kind == crate::engine::Kind::Numeral && ends(a + 1))
}

/// A document rule as the query grammar reads it: `from` names a source
/// as often as a start (`photos from around 2018`), so only a query
/// reads `from around` as a bound.
pub(in crate::lang::en::time) fn query_rule(rule: Rule) -> Rule {
    match rule.name {
        "moded_from_around" => Rule { build: b_since_around, ..rule },
        _ => rule,
    }
}

pub(super) static RULES: &[Rule] = &[
    rr("moded_since_around", MODED, &[word("since"), word("around"), node(DPOINT)], b_since_around),
    rr("moded_from_around", MODED, &[word("from"), word("around"), node(DPOINT)], super::b_query_only),
    rr("moded_until_around", MODED, &[word("until"), word("around"), node(DPOINT)], b_until_around),
    rr("moded_till_around", MODED, &[word("till"), word("around"), node(DPOINT)], b_until_around),
    rr("moded_by_around", MODED, &[word("by"), word("around"), node(DPOINT)], b_until_around),
];
