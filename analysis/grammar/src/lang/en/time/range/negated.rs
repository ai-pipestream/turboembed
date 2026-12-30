//! Negated relation words: `not before 3pm`, `not after 2016`, `no
//! earlier than july 14` (#4760). A document reads the negated bound the
//! query reads: `not before` and `no earlier than` are `since` the
//! point, and `not after` and `not later than` are `until` it, through
//! its end (`not after 2016` takes in all of 2016).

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
    if !cue_joins(c) || article_declines(v, c) {
        return None;
    }
    relate(c, v.last()?, Relation::Since)
}

/// `not after 3pm`, `not later than 3pm`, `not after 2016`, `niet na
/// maandag`, `no despues de 2016`: `until` the point, through its end, as
/// the query negates `after` (`not after 2016` is before 2017).
pub(in crate::lang) fn b_negated_after(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !cue_joins(c) || article_declines(v, c) {
        return None;
    }
    relate(c, v.last()?, Relation::Until)
}

/// `no desde las 3`, `no a partir del lunes`: `before` the point, as the
/// query negates `since`.
pub(in crate::lang) fn b_negated_since(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    if !cue_joins(c) || article_declines(v, c) {
        return None;
    }
    relate(c, v.last()?, Relation::Before)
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

/// `no later than friday`, with a hyphen in either gap: `no-later-than`.
pub(crate) const NO_LATER_THAN: &[Item] =
    &[word("no"), opt_glued_word("-"), word("later"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)];

/// `not later than 3pm`.
pub(crate) const NOT_LATER_THAN: &[Item] =
    &[word("not"), word("later"), opt_glued_word("-"), word("than"), opt_word("the"), node(DPOINT)];

#[cfg(test)]
mod tests {
    use crate::engine::Item;

    /// The rules that open on `no` or `not` are each a negated phrase of
    /// their own, the relation words with the negated move heads, before a
    /// point or a counted stretch.
    #[test]
    fn hyphenated_cues_add_no_rule_that_opens_on_no_or_later() {
        let opening = |first: &str| -> Vec<&str> {
            super::super::rules()
                .iter()
                .filter(|r| matches!(r.items.first(), Some(Item::Word { text, .. }) if *text == first))
                .map(|r| r.name)
                .collect()
        };
        let no = [
            "moded_no_less_after",
            "moded_no_less_before",
            "moded_no_earlier_than",
            "moded_no_later_than",
            "moded_no_earlier_than_counted",
        ];
        assert_eq!(opening("no"), no);
        let not = [
            "moded_not_less_after",
            "moded_not_less_before",
            "moded_not_before",
            "moded_not_earlier_than",
            "moded_not_after",
            "moded_not_later_than",
            "moded_not_before_counted",
            "moded_not_earlier_than_counted",
            "moded_not_after_counted",
            "moded_not_later_than_counted",
        ];
        assert_eq!(opening("not"), not);
        assert_eq!(opening("later"), ["moded_later_than", "moded_later_in", "moded_later", "moded_later_in_the"]);
    }
}
