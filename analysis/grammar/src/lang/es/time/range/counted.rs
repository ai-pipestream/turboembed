//! Counted moves: `de 3 a 5 días después de hoy`, `entre 3 y 5 días a
//! partir de hoy`. The range runs from the day the lower count moves to
//! to the day the upper count moves to.

use crate::engine::{Ctx, Item, node, word};
use crate::lang::en::time::range as en;
use crate::value::Value;

use super::super::{ADPOINT, AMOUNT, DE, TO, UNIT};

pub(super) const COUNTS_DESPUES: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
pub(super) const DE_COUNTS_DESPUES: &[Item] =
    &[word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
pub(super) const COUNTS_A_PARTIR: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("a"), word("partir"), node(DE), node(ADPOINT)];
pub(super) const DE_COUNTS_A_PARTIR: &[Item] =
    &[word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("a"), word("partir"), node(DE), node(ADPOINT)];
pub(super) const ENTRE_COUNTS_DESPUES: &[Item] =
    &[word("entre"), node(AMOUNT), word("y"), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
pub(super) const ENTRE_COUNTS_A_PARTIR: &[Item] = &[
    word("entre"),
    node(AMOUNT),
    word("y"),
    node(AMOUNT),
    node(UNIT),
    word("a"),
    word("partir"),
    node(DE),
    node(ADPOINT),
];

/// `de 3 a 5 días después de hoy`: the counts around the connector.
pub(super) fn counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[2], &v[3], v.last()?)
}

/// `entre 3 y 5 días después de hoy`: the counts around `y`.
pub(super) fn entre_counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[1], &v[2], v.last()?)
}
