//! Counted moves: `3 tot 5 dagen na vandaag`, `tussen 3 en 5 dagen vanaf
//! vandaag`, `3 tot 5 dagen gerekend vanaf vandaag`, `3 tot 5 dagen voor
//! vandaag`, `3 tot 5 dagen geleden`. The
//! range runs from where the nearer count moves the point to the end of
//! where the farther one does, or the mirror window for a move back, as
//! the English and Spanish counted moves do.

use crate::engine::{Ctx, Item, Rule, node, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range as en;
use crate::value::Value;

use super::super::{AMOUNT, DPOINT, RANGE, TO, UNIT};

const fn counts(cue: &'static str) -> [Item; 6] {
    [node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word(cue), node(DPOINT)]
}
const fn tussen(cue: &'static str) -> [Item; 7] {
    [word("tussen"), node(AMOUNT), word("en"), node(AMOUNT), node(UNIT), word(cue), node(DPOINT)]
}

const COUNTS_NA: &[Item] = &counts("na");
const COUNTS_VANAF: &[Item] = &counts("vanaf");
const COUNTS_VOOR: &[Item] = &counts("voor");
const TUSSEN_NA: &[Item] = &tussen("na");
const TUSSEN_VANAF: &[Item] = &tussen("vanaf");
const TUSSEN_VOOR: &[Item] = &tussen("voor");
const COUNTS_GEREKEND: &[Item] =
    &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("gerekend"), word("vanaf"), node(DPOINT)];
const TUSSEN_GEREKEND: &[Item] = &[
    word("tussen"),
    node(AMOUNT),
    word("en"),
    node(AMOUNT),
    node(UNIT),
    word("gerekend"),
    word("vanaf"),
    node(DPOINT),
];
const COUNTS_GELEDEN: &[Item] = &[node(AMOUNT), node(TO), node(AMOUNT), node(UNIT), word("geleden")];
const TUSSEN_GELEDEN: &[Item] = &[word("tussen"), node(AMOUNT), word("en"), node(AMOUNT), node(UNIT), word("geleden")];

/// Whether the counts are a clock range: `uur` is also "o'clock", so `van
/// 15 tot 17 uur` and `tussen 15 en 17 uur` before a bound are the clock
/// range and the bound, not a move by that many hours.
fn clock_range(c: &Ctx<'_>) -> bool {
    let opened = c.word(c.start) == "tussen" || c.before().is_some_and(|b| c.word(b) == "van");
    let cue = (c.start..c.end).find(|&i| matches!(c.word(i), "na" | "vanaf" | "voor" | "gerekend"));
    opened && cue.is_some_and(|i| i > c.start && c.word(i - 1) == "uur")
}

/// `3 tot 5 dagen na vandaag`: the counts around the connector.
fn after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if clock_range(c) {
        return None;
    }
    en::counted_move(c, &v[0], &v[2], &v[3], v.last()?, false)
}

/// `tussen 3 en 5 dagen na vandaag`: the counts around `en`.
fn tussen_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if clock_range(c) {
        return None;
    }
    en::counted_move(c, &v[0], &v[1], &v[2], v.last()?, false)
}

/// `3 tot 5 dagen voor vandaag`: the counts around the connector, back.
fn before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if clock_range(c) {
        return None;
    }
    en::counted_move(c, &v[0], &v[2], &v[3], v.last()?, true)
}

/// `tussen 3 en 5 dagen voor vandaag`: the counts around `en`, back.
fn tussen_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if clock_range(c) {
        return None;
    }
    en::counted_move(c, &v[0], &v[1], &v[2], v.last()?, true)
}

/// `3 tot 5 dagen geleden`: back from today, or from now in clock units.
fn ago(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_ago(c, &v[0], &v[2], &v[3])
}

/// `tussen 3 en 5 dagen geleden`.
fn tussen_ago(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    en::counted_ago(c, &v[0], &v[1], &v[2])
}

pub(in super::super) const RULES: &[Rule] = &[
    r("range_counts_na", RANGE, 0, COUNTS_NA, after),
    r("range_counts_vanaf", RANGE, 0, COUNTS_VANAF, after),
    r("range_tussen_counts_na", RANGE, 0, TUSSEN_NA, tussen_after),
    r("range_tussen_counts_vanaf", RANGE, 0, TUSSEN_VANAF, tussen_after),
    r("range_counts_gerekend_vanaf", RANGE, 0, COUNTS_GEREKEND, after),
    r("range_tussen_counts_gerekend_vanaf", RANGE, 0, TUSSEN_GEREKEND, tussen_after),
    r("range_counts_voor", RANGE, 0, COUNTS_VOOR, before),
    r("range_tussen_counts_voor", RANGE, 0, TUSSEN_VOOR, tussen_before),
    r("range_counts_geleden", RANGE, 0, COUNTS_GELEDEN, ago),
    r("range_tussen_counts_geleden", RANGE, 0, TUSSEN_GELEDEN, tussen_ago),
];
