//! Counted moves: `3 tot 5 dagen na vandaag`, `tussen 3 en 5 dagen vanaf
//! vandaag`, `3 tot 5 dagen gerekend vanaf vandaag`, `3 tot 5 dagen voor
//! vandaag`, `3 tot 5 dagen geleden`. The
//! range runs from where the nearer count moves the point to the end of
//! where the farther one does, or the mirror window for a move back, as
//! the English and Spanish counted moves do.

use crate::engine::{Ctx, Item, Rule, node, word};
use crate::lang::en::time::r;
use crate::lang::en::time::range as en;
use crate::lang::en::time::{emit, tval};
use crate::time::TimeValue;
use crate::time::spec::Range;
use crate::value::Value;

use turbo_analysis_layers::{Modifier, Relation};

use super::super::{AMOUNT, DPOINT, MODED, RANGE, TO, UNIT};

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
const NIET_NA_DE: &[Item] = &[word("niet"), word("na"), word("de"), node(RANGE)];
const NIET_NA_HET: &[Item] = &[word("niet"), word("na"), word("het"), node(RANGE)];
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

/// A relation before a counted stretch from the reference (`tot volgende
/// 3 dagen`, `voor afgelopen 2 weken`, `na komende 3 dagen`) opens the
/// stretch at its near or far edge, as the same relation on a named
/// period point does. A counted move or a range of two bounds is no
/// stretch and stays unbound.
fn stretch_relation(v: &[Value], c: &Ctx<'_>, relation: Relation) -> Option<Value> {
    let Some(TimeValue::Range { range: stretch @ (Range::Next { .. } | Range::Within { .. }), modifier }) =
        tval(c, v.last()?)
    else {
        return None;
    };
    (modifier.relation == Relation::None)
        .then(|| emit(c, TimeValue::Range { range: stretch, modifier: Modifier::relation(relation) }))?
}

/// `tot` before a counted stretch, as the document grammar bounds a named
/// period: before the stretch.
fn until_counted(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    stretch_relation(v, c, Relation::Before)
}

/// `tot` before a counted stretch, as the query grammar takes a named
/// period in: the stretch itself, up to its end.
pub(crate) fn until_counted_query(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    stretch_relation(v, c, Relation::Until)
}

/// `voor` before a counted stretch: before the stretch.
fn before_counted(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    stretch_relation(v, c, Relation::Before)
}

/// `na` before a counted stretch: from the stretch's end.
fn after_counted(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    stretch_relation(v, c, Relation::After)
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
    // A relation word before a counted stretch binds it, as before a
    // named period; the query grammar rebuilds the `tot` rules to take
    // the stretch in, as `tot` before a named period. `tot` and `na`
    // take an article as they do there; `voor de` before a period is no
    // bound (`voor de komende week`), so it stays none here.
    r("moded_until_counted", MODED, 0, &[word("tot"), node(RANGE)], until_counted),
    r("moded_before_counted", MODED, 0, &[word("voor"), node(RANGE)], before_counted),
    r("moded_after_counted", MODED, 0, &[word("na"), node(RANGE)], after_counted),
    r("moded_until_counted_de", MODED, 0, &[word("tot"), word("de"), node(RANGE)], until_counted),
    r("moded_until_counted_het", MODED, 0, &[word("tot"), word("het"), node(RANGE)], until_counted),
    r("moded_after_counted_de", MODED, 0, &[word("na"), word("de"), node(RANGE)], after_counted),
    r("moded_after_counted_het", MODED, 0, &[word("na"), word("het"), node(RANGE)], after_counted),
    // A negated relation word bounds the stretch as the query negates the
    // word: `niet na de afgelopen 3 dagen` runs until the stretch's end.
    r("moded_not_before_counted", MODED, 0, &[word("niet"), word("voor"), node(RANGE)], en::b_negated_before),
    r("moded_not_after_counted", MODED, 0, &[word("niet"), word("na"), node(RANGE)], en::b_negated_after),
    r("moded_not_after_counted_de", MODED, 0, NIET_NA_DE, en::b_negated_after),
    r("moded_not_after_counted_het", MODED, 0, NIET_NA_HET, en::b_negated_after),
];
