//! Counted moves: `de 3 a 5 días después de hoy`, `desde 3 a 5 días
//! después de hoy`, `entre 3 y 5 días a partir de hoy`, `de 3 a 5 días antes
//! de hoy`, `hace de 3 a 5 días`. The range runs from where the nearer count
//! moves the point to the end of where the farther one does, or the mirror
//! window for a move back.

use crate::engine::{Ctx, Item, Rule, node, word};
use crate::lang::en::time::range as en;
use crate::value::Value;

use super::super::{ADPOINT, AMOUNT, DE, RANGE, TO, UNIT};
use super::rr;

const COUNTS_DESPUES: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
const DE_COUNTS_DESPUES: &[Item] =
    &[word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
const DESDE_COUNTS_DESPUES: &[Item] =
    &[word("desde"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
const COUNTS_A_PARTIR: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("a"), word("partir"), node(DE), node(ADPOINT)];
const DE_COUNTS_A_PARTIR: &[Item] =
    &[word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("a"), word("partir"), node(DE), node(ADPOINT)];
const DESDE_COUNTS_A_PARTIR: &[Item] = &[
    word("desde"),
    node(AMOUNT),
    node(TO),
    node(AMOUNT),
    node(UNIT),
    word("a"),
    word("partir"),
    node(DE),
    node(ADPOINT),
];
const ENTRE_COUNTS_DESPUES: &[Item] =
    &[word("entre"), node(AMOUNT), word("y"), node(AMOUNT), node(UNIT), word("despues"), node(DE), node(ADPOINT)];
const ENTRE_COUNTS_A_PARTIR: &[Item] = &[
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

const COUNTS_ANTES: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("antes"), node(DE), node(ADPOINT)];
const DE_COUNTS_ANTES: &[Item] =
    &[word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("antes"), node(DE), node(ADPOINT)];
const DESDE_COUNTS_ANTES: &[Item] =
    &[word("desde"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("antes"), node(DE), node(ADPOINT)];
const ENTRE_COUNTS_ANTES: &[Item] =
    &[word("entre"), node(AMOUNT), word("y"), node(AMOUNT), node(UNIT), word("antes"), node(DE), node(ADPOINT)];
const HACE_COUNTS: &[Item] = &[word("hace"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT)];
const HACE_DE_COUNTS: &[Item] = &[word("hace"), word("de"), node(AMOUNT), node(TO), node(AMOUNT), node(UNIT)];
const HACE_ENTRE_COUNTS: &[Item] = &[word("hace"), word("entre"), node(AMOUNT), word("y"), node(AMOUNT), node(UNIT)];

/// Spanish counted-move range rules, including `desde`-opened variants.
pub(super) static RULES: &[Rule] = &[
    rr("range_counts_despues", RANGE, COUNTS_DESPUES, counts),
    rr("range_de_counts_despues", RANGE, DE_COUNTS_DESPUES, counts),
    rr("range_desde_counts_despues", RANGE, DESDE_COUNTS_DESPUES, counts),
    rr("range_counts_a_partir", RANGE, COUNTS_A_PARTIR, counts),
    rr("range_de_counts_a_partir", RANGE, DE_COUNTS_A_PARTIR, counts),
    rr("range_desde_counts_a_partir", RANGE, DESDE_COUNTS_A_PARTIR, counts),
    rr("range_entre_counts_despues", RANGE, ENTRE_COUNTS_DESPUES, entre_counts),
    rr("range_entre_counts_a_partir", RANGE, ENTRE_COUNTS_A_PARTIR, entre_counts),
    rr("range_counts_antes", RANGE, COUNTS_ANTES, counts_back),
    rr("range_de_counts_antes", RANGE, DE_COUNTS_ANTES, counts_back),
    rr("range_desde_counts_antes", RANGE, DESDE_COUNTS_ANTES, counts_back),
    rr("range_entre_counts_antes", RANGE, ENTRE_COUNTS_ANTES, entre_counts_back),
    rr("range_hace_counts", RANGE, HACE_COUNTS, hace_counts),
    rr("range_hace_de_counts", RANGE, HACE_DE_COUNTS, hace_counts),
    rr("range_hace_entre_counts", RANGE, HACE_ENTRE_COUNTS, hace_entre_counts),
];

/// `de 3 a 5 días después de hoy`: the counts around the connector.
fn counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[2], &v[3], v.last()?, false)
}

/// `entre 3 y 5 días después de hoy`: the counts around `y`.
fn entre_counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[1], &v[2], v.last()?, false)
}

/// `de 3 a 5 días antes de hoy`: the counts around the connector, back.
fn counts_back(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[2], &v[3], v.last()?, true)
}

/// `entre 3 y 5 días antes de hoy`: the counts around `y`, back.
fn entre_counts_back(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_move(c, &v[0], &v[1], &v[2], v.last()?, true)
}

/// `hace 3 a 5 días`, `hace de 3 a 5 días`: back from today, or from now
/// in clock units.
fn hace_counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_ago(c, &v[0], &v[2], &v[3])
}

/// `hace entre 3 y 5 días`.
fn hace_entre_counts(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_ago(c, &v[0], &v[1], &v[2])
}
