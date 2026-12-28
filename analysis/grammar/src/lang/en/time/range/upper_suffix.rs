//! Trailing upper bounds on a calendar point: `2016 or earlier`,
//! `tomorrow or before`, `Friday and earlier`. A clock before `or earlier`
//! has rules of its own, which let a word follow the bound.

use turbo_analysis_layers::Relation;

use super::modifiers::relate;
use super::{Ctx, DPOINT, MODED, Rule, TimeOfDay, Value, node, rr, word};
use crate::engine::{Dim, Grammar as _, Kind};
use crate::lang::en::time::{ENGLISH_TIMES, MONTH};

/// The words in front of a point that take it into a larger reading, which
/// the suffix must not cut: a range join or a portion word right before it
/// (`july 1 to july 5`, `early july`), and a portion noun before its links
/// (`the end of the month`). A day number before the point is the end of a
/// range that names its month once (`1 al 5 de julio`).
pub(in crate::lang) struct Heads {
    pub joins: &'static [&'static str],
    pub nouns: &'static [&'static str],
    pub links: &'static [&'static str],
    /// The words that bound a point themselves (`before 2016`).
    pub bounds: &'static [&'static str],
}

const HEADS: Heads = Heads {
    joins: &["early", "mid", "late", "to", "through", "thru", "-", "\u{2013}", "~"],
    nouns: &["beginning", "start", "middle", "end"],
    links: &["of", "the"],
    bounds: &["before", "after", "since", "until", "till", "til", "by"],
};

fn day_number(c: &Ctx<'_>, i: usize) -> bool {
    c.word(i).parse::<u8>().is_ok_and(|day| (1..=31).contains(&day))
}

fn headed(c: &Ctx<'_>, heads: &Heads) -> bool {
    let Some(mut p) = c.before() else { return false };
    if heads.joins.contains(&c.word(p)) {
        // `dating back to 2016` starts no range.
        return p == 0 || (c.word(p - 1), c.word(p)) != ("back", "to");
    }
    while heads.links.contains(&c.word(p)) && p > 0 && p + 3 > c.start {
        p -= 1;
    }
    heads.nouns.contains(&c.word(p)) || c.lexeme(c.start).kind == Kind::Word && day_number(c, p)
}

/// Whether a sign or a word in front already bounds the point, which then
/// keeps its own reading: `< 2016`, `before 2016`, `antes de 2016`.
fn bounded(c: &Ctx<'_>, heads: &Heads) -> bool {
    let Some(mut p) = c.before() else { return false };
    while p > 0 && heads.links.contains(&c.word(p)) {
        p -= 1;
    }
    matches!(c.word(p), "<" | ">" | "=" | "\u{2264}" | "\u{2265}" | "\u{2a7d}" | "\u{2a7e}")
        || heads.bounds.contains(&c.word(p))
}

/// Whether the suffix matched at `c` took the end of a longer point:
/// `friday or earlier` inside `by last friday or earlier`. `point` is the
/// language's own category of a point. A node that starts earlier is built
/// later, so this is read once the chart is complete.
pub(in crate::lang) fn cuts_longer_point(c: &Ctx<'_>, point: Dim) -> bool {
    let end = c.end - 2;
    (c.start.saturating_sub(6)..c.start).any(|p| c.nodes_at(p, point).any(|n| n.end as usize == end))
}

/// Whether the upper bound matched at `c` stands (`2016 or earlier`): it
/// ends the clause, does not cross a line break to reach `or earlier`,
/// and cuts no longer point.
pub(in crate::lang::en::time) fn upper_suffix_stands(c: &Ctx<'_>) -> bool {
    crate::time::comparison::horizontal_gaps(&Ctx { end: c.end - 1, ..*c }, c.start)
        && c.after().is_none_or(|a| c.lexeme(a).kind == Kind::Punct)
        && !cuts_longer_point(c, DPOINT)
}

/// The point before the suffix, bounded from above. `or earlier` leaves a
/// clock and `now` to their own rules.
fn b_until_first(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    // The year of a range that is refused as a whole: `1 to 5 july 2016`,
    // `july 1-5, 2016`, `q1 to q2 2016`.
    let of_date = |i: usize| {
        let i = if c.word(i) == "," && i > 0 { i - 1 } else { i };
        matches!(c.word(i), "q1" | "q2" | "q3" | "q4")
            || day_number(c, i)
            || ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH)
    };
    if c.lexeme(c.start).kind == Kind::Numeral && c.before().is_some_and(of_date) {
        return None;
    }
    // `later in july` is a portion, and `end in 2016` is not.
    if c.start >= 2 && c.word(c.start - 1) == "in" && c.word(c.start - 2) == "later" {
        return None;
    }
    until_first(v, c, &HEADS)
}

/// [`b_until_first`] for the heads of one language.
pub(in crate::lang) fn until_first(v: &[Value], c: &Ctx<'_>, heads: &Heads) -> Option<Value> {
    if headed(c, heads) || bounded(c, heads) {
        return None;
    }
    let instant = matches!(crate::lang::en::time::any_point(c, &v[0])?.0.time, TimeOfDay::Clock(_) | TimeOfDay::Now);
    if instant && c.word(c.end - 1) == "earlier" && c.word(c.end - 2) == "or" {
        return None;
    }
    relate(c, &v[0], Relation::Until)
}

pub(super) static RULES: &[Rule] = &[
    rr("moded_or_earlier", MODED, &[node(DPOINT), word("or"), word("earlier")], b_until_first),
    rr("moded_or_before", MODED, &[node(DPOINT), word("or"), word("before")], b_until_first),
    rr("moded_and_earlier", MODED, &[node(DPOINT), word("and"), word("earlier")], b_until_first),
    rr("moded_and_before", MODED, &[node(DPOINT), word("and"), word("before")], b_until_first),
];
