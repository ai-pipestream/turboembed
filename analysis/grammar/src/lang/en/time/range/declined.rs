//! The tail of a `within` conjunction that is declined: `within one hour
//! and two business days` mixes clock units with working days and names
//! no window, so the words that go on from it (`from now`, `and 5
//! minutes`) are part of the same declined phrase and no reading of
//! their own. A calendar date after `from` remains a bound of its own.

use super::{Ctx, DPOINT, DUR, RANGE, Range, Rule, TimeValue, UNIT, Value, node, opt_word, rr, tval, word};
use crate::engine::{Dim, Grammar, Lexicon};
use crate::lang::en::time::duration::UNITS;
use crate::time::duration::Unit;

/// The declined conjunction itself, now reaching over its tail. Only the
/// order that says the clock units first: `within two business days and
/// one hour from now` moves from now by the whole length. `lexicon` and
/// `unit` are the language's, to tell which unit the phrase says first.
pub(in crate::lang) fn declined_tail(v: &[Value], c: &Ctx<'_>, lexicon: &Lexicon, unit: Dim) -> Option<Value> {
    // A range of its own goes on from the tail: `from monday to friday`.
    let range_end = |a: usize| {
        crate::lang::en::time::opens_range_end(c, a)
            || c.joins_previous(a) && matches!(c.word(a), "a" | "al" | "hasta" | "tot")
    };
    let from_calendar_date = (c.start..c.end)
        .find(|&i| c.word(i) == "from")
        .is_some_and(|from| from + 1 < c.end && !matches!(c.word(from + 1), "now" | "today" | "tomorrow"));
    if c.has_paragraph_break() || c.after().is_some_and(range_end) || from_calendar_date {
        return None;
    }
    let TimeValue::Range { range: Range::Within { length }, .. } = tval(c, &v[0])? else { return None };
    let parts = length.parts();
    let mixed = parts.iter().any(|(unit, _)| unit.is_clock())
        && parts.iter().any(|(unit, _)| matches!(unit, Unit::BusinessDay | Unit::Weekday));
    let first_unit = (c.start..c.end).find_map(|i| {
        let entry = lexicon.lookup(c.word(i)).iter().find(|e| e.dim == unit)?;
        UNITS.get(usize::try_from(entry.value & 255).ok()?).copied()
    })?;
    (mixed && first_unit.is_clock()).then_some(v[0])
}

fn b_declined_tail(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    declined_tail(v, c, crate::lang::en::time::ENGLISH_TIMES.lexicon(), UNIT)
}

pub(super) static RULES: &[Rule] = &[
    rr("range_within_declined_from", RANGE, &[node(RANGE), opt_word(","), word("from"), node(DPOINT)], b_declined_tail),
    rr("range_within_declined_and", RANGE, &[node(RANGE), opt_word(","), word("and"), node(DUR)], b_declined_tail),
];
