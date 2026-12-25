//! A bound said loosely: `sinds rond 11 uur`, `tot omstreeks 11 uur`,
//! `uiterlijk rond 1 juli`. The direction word bounds the point and
//! `rond` or `omstreeks` marks the bound as approximate. `vanaf` names
//! where something comes from as often as a start, so only the query
//! grammar reads it as a bound. `2016 of eerder` is the upper bound said
//! after its point.

use super::{ADPOINT, DPOINT, MODED, RANGE, TO};
use crate::engine::{Ctx, Rule, node, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range::{
    Heads, b_after_around, b_before_around, b_query_only, b_range, b_since_around, b_until_around,
    b_until_around_query, opens_range, until_first,
};
use crate::value::Value;

/// The query builder of the `vanaf` rules.
pub(super) const FROM: crate::engine::Build = b_since_around;

/// The query builder of the `tot` rules: `tot rond 2010` ends with 2010,
/// as `tot 2010` does in a query.
pub(super) const UNTIL: crate::engine::Build = b_until_around_query;

const HEADS: Heads = Heads {
    joins: &["tot", "met", "m", "-", "\u{2013}"],
    nouns: &["begin", "medio", "midden", "half", "halverwege", "eind", "einde"],
    links: &["van", "de", "het"],
    bounds: &["voor", "tot", "na", "sinds", "vanaf", "uiterlijk", "dan"],
};

/// `2016 of eerder`: the upper bound of the point, which leaves a range
/// or a portion whole (`van 1 juli tot 5 juli`, `begin juli`).
fn b_or_earlier(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    until_first(v, c, &HEADS)
}

/// `voor omstreeks 2010`. The bound gives way to a range or to a tail that
/// follows: `voor omstreeks maandag tot vrijdag` is the range of its two
/// days, as `voor maandag tot vrijdag` is, and `voor omstreeks 2010 of
/// later` has no upper bound.
fn b_before_about(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let later = |a: usize| a + 1 < c.lexed.len() && c.word(a) == "of" && c.word(a + 1) == "later";
    (!opens_range(c) && !c.after().is_some_and(later)).then(|| b_before_around(v, c))?
}

/// `na omstreeks 2010`, which gives way to a range as `voor omstreeks` does.
fn b_after_about(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_range(c)).then(|| b_after_around(v, c))?
}

/// `vanaf omstreeks 2010 tot 2016`: a range whose start is said loosely
/// is still one range.
const fn loose_range(from: &'static str, about: &'static str) -> [crate::engine::Item; 5] {
    [word(from), word(about), node(ADPOINT), node(TO), node(ADPOINT)]
}
static FROM_AROUND: [crate::engine::Item; 5] = loose_range("vanaf", "rond");
static FROM_ABOUT: [crate::engine::Item; 5] = loose_range("vanaf", "omstreeks");
static SINCE_AROUND: [crate::engine::Item; 5] = loose_range("sinds", "rond");
static SINCE_ABOUT: [crate::engine::Item; 5] = loose_range("sinds", "omstreeks");

pub(super) static RULES: &[Rule] = &[
    r("range_from_around", RANGE, 0, &FROM_AROUND, b_range),
    r("range_from_about", RANGE, 0, &FROM_ABOUT, b_range),
    r("range_since_around", RANGE, 0, &SINCE_AROUND, b_range),
    r("range_since_about", RANGE, 0, &SINCE_ABOUT, b_range),
    r("moded_or_earlier", MODED, 0, &[node(DPOINT), word("of"), word("eerder")], b_or_earlier),
    r("moded_since_around", MODED, 0, &[word("sinds"), word("rond"), node(ADPOINT)], b_since_around),
    r("moded_since_about", MODED, 0, &[word("sinds"), word("omstreeks"), node(ADPOINT)], b_since_around),
    r("moded_from_around", MODED, 0, &[word("vanaf"), word("rond"), node(ADPOINT)], b_query_only),
    r("moded_from_about", MODED, 0, &[word("vanaf"), word("omstreeks"), node(ADPOINT)], b_query_only),
    r("moded_until_around", MODED, 0, &[word("tot"), word("rond"), node(ADPOINT)], b_until_around),
    r("moded_until_about", MODED, 0, &[word("tot"), word("omstreeks"), node(ADPOINT)], b_until_around),
    r("moded_at_the_latest_around", MODED, 0, &[word("uiterlijk"), word("rond"), node(ADPOINT)], b_until_around),
    r("moded_at_the_latest_about", MODED, 0, &[word("uiterlijk"), word("omstreeks"), node(ADPOINT)], b_until_around),
    r("moded_before_about", MODED, 0, &[word("voor"), word("omstreeks"), node(ADPOINT)], b_before_about),
    r("moded_after_about", MODED, 0, &[word("na"), word("omstreeks"), node(ADPOINT)], b_after_about),
];
