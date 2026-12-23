//! Negated relation words: `not before 3pm`, `not after 2016`, `no
//! earlier than july 14` (#4760). A document reads the negated bound the
//! query reads: `not before` and `no earlier than` are `since` the
//! point, `not after` and `not later than` a clock are `until` it, and
//! `not after` a day or longer period is `before` it.

use super::*;
use crate::engine::opt_glued_word;

use super::modifiers::relate;

/// Whether the negation cue at the match's first lexeme joins the
/// relation word after it: no paragraph break or skipped address between
/// the two, and no line break in their gap, the join a query's negation
/// holds to.
fn cue_joins(c: &Ctx<'_>) -> bool {
    let Some(next) = c.start.checked_add(1) else { return false };
    if !c.joins_previous(next) {
        return false;
    }
    let gap = &c.text[c.lexeme(c.start).end as usize..c.lexeme(next).start as usize];
    gap.chars().all(|ch| {
        turbo_unicode::whitespace::is_whitespace(ch as u32) && !turbo_unicode::whitespace::is_line_break(ch as u32)
    })
}

/// `not before 3pm`, `no earlier than july 14`, `niet voor 3 uur`, `no
/// antes de las 3`: the bound runs from the point on, as the query
/// negates `before`.
pub(in crate::lang) fn b_negated_before(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !cue_joins(c) {
        return None;
    }
    relate(c, v.last()?, Relation::Since)
}

/// `not after 3pm` and `not later than 3pm` are `until` the clock;
/// `not after 2016`, `niet na maandag` and `no despues de 2016` are
/// `before` the day or longer period.
pub(in crate::lang) fn b_negated_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !cue_joins(c) {
        return None;
    }
    let TimeValue::Point { point, .. } = tval(c, v.last()?)? else { return None };
    let relation =
        if matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now) { Relation::Until } else { Relation::Before };
    relate(c, v.last()?, relation)
}

/// `not before 3pm`.
pub(crate) const NOT_BEFORE: &[Item] = &[word("not"), word("before"), opt_word("the"), node(DPOINT)];

/// `not after 2026-07-14`.
pub(crate) const NOT_AFTER: &[Item] = &[word("not"), word("after"), opt_word("the"), node(DPOINT)];

/// `no earlier than july 14`, with the hyphen in the cue's inner gap.
pub(crate) const NO_EARLIER_THAN: &[Item] =
    &[word("no"), word("earlier"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)];

/// `not earlier than july 14`.
pub(crate) const NOT_EARLIER_THAN: &[Item] =
    &[word("not"), word("earlier"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)];

/// `not later than 3pm`.
pub(crate) const NOT_LATER_THAN: &[Item] =
    &[word("not"), word("later"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)];
