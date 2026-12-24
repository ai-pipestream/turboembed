//! A bound said loosely: `sinds rond 11 uur`, `tot omstreeks 11 uur`,
//! `uiterlijk rond 1 juli`. The direction word bounds the point and
//! `rond` or `omstreeks` marks the bound as approximate. `vanaf` names
//! where something comes from as often as a start, so only the query
//! grammar reads it as a bound.

use super::{ADPOINT, MODED};
use crate::engine::{Rule, node, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range::{b_after_around, b_before_around, b_query_only, b_since_around, b_until_around};

/// The query builder of the `vanaf` rules.
pub(super) const FROM: crate::engine::Build = b_since_around;

pub(super) static RULES: &[Rule] = &[
    r("moded_since_around", MODED, 0, &[word("sinds"), word("rond"), node(ADPOINT)], b_since_around),
    r("moded_since_about", MODED, 0, &[word("sinds"), word("omstreeks"), node(ADPOINT)], b_since_around),
    r("moded_from_around", MODED, 0, &[word("vanaf"), word("rond"), node(ADPOINT)], b_query_only),
    r("moded_from_about", MODED, 0, &[word("vanaf"), word("omstreeks"), node(ADPOINT)], b_query_only),
    r("moded_until_around", MODED, 0, &[word("tot"), word("rond"), node(ADPOINT)], b_until_around),
    r("moded_until_about", MODED, 0, &[word("tot"), word("omstreeks"), node(ADPOINT)], b_until_around),
    r("moded_at_the_latest_around", MODED, 0, &[word("uiterlijk"), word("rond"), node(ADPOINT)], b_until_around),
    r("moded_at_the_latest_about", MODED, 0, &[word("uiterlijk"), word("omstreeks"), node(ADPOINT)], b_until_around),
    r("moded_before_about", MODED, 0, &[word("voor"), word("omstreeks"), node(ADPOINT)], b_before_around),
    r("moded_after_about", MODED, 0, &[word("na"), word("omstreeks"), node(ADPOINT)], b_after_around),
];
