//! A bound said loosely: `since around 4pm`, `until around noon`, `by
//! around July 20`. The direction word bounds the point and `around`
//! marks the bound as approximate, as in `before around 2pm`.

use turbo_analysis_layers::{Modifier, Portion, Relation};

use super::{Ctx, DPOINT, DateSpec, MODED, Rule, TimeValue, Value, YearRef, emit, node, rr, tval, word};

/// `before around 2pm`: a bound said loosely.
fn approx_bound(c: &Ctx<'_>, v: &Value, relation: Relation) -> Option<Value> {
    if clock_goes_on(c) || point_goes_on(c, v) {
        return None;
    }
    let TimeValue::Point { point, modifier, clip: false } = tval(c, v)? else { return None };
    if !modifier.is_none() || super::open_day(point.date) && (unit_follows(c) || period_follows(c)) {
        return None;
    }
    emit(c, TimeValue::Point { point, modifier: Modifier { relation, portion: Portion::Approx }, clip: false })
}

/// Whether a longer point starts where the point `v` of this bound does:
/// `4:30` in `until around 4:30 pm`, `de 20` in `voor omstreeks de 20
/// juli`. The bound belongs to the whole point. Where a tail takes the
/// whole point from it (`until around 4:30 pm until Friday`), the first
/// words of the point are no bound either. Every live reading of the
/// point is asked: the newest node at a word may be one with no longer
/// sibling (`4:30 pm` in `4:30 pm tomorrow`), or a replaced one. A longer
/// point that stops at the hour of a clock is no point (`July 20` in
/// `before around July 20:30`), and takes no bound from the shorter one.
fn point_goes_on(c: &Ctx<'_>, v: &Value) -> bool {
    use crate::engine::rule::Dim;
    (c.start + 1..c.end).any(|at| {
        let readings = c.chart.starting_at(at).map(|(_, n)| n);
        let longer = |n: &crate::engine::Node| n.end as usize > c.end && !minutes_follow(c, n.end as usize);
        readings
            .filter(|n| n.dim != Dim::DEAD && n.end as usize == c.end && n.value == *v)
            .any(|point| c.nodes_at(at, point.dim).any(longer))
    })
}

/// Whether the match stops at the hour of a clock whose minutes follow:
/// `de 16` in `sinds rond de 16:00`. A colon or a full stop that ends a
/// clause has no digit right after it (`open since around 2010.`).
fn clock_goes_on(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|a| minutes_follow(c, a))
}

/// Whether lexeme `a` is a glued colon or full stop between an hour and a
/// glued number: the minutes of a clock whose hour stands before `a`. An
/// hour is a number of one or two digits that stands free, so a year, a
/// word or the day of a written date before the sign is none (`before
/// around 20 July 2026:30`, `sinds rond de 20 juli:00`, `before around
/// 2010-07-20:30`), and the bound keeps its point there.
fn minutes_follow(c: &Ctx<'_>, a: usize) -> bool {
    let glued = |i: usize| i < c.lexed.len() && c.lexeme(i).glued;
    let number = |i: usize| c.lexeme(i).kind == crate::engine::Kind::Numeral;
    let hour = |i: usize| number(i) && !c.lexeme(i).glued && c.lexeme(i).end - c.lexeme(i).start <= 2;
    a > 0 && hour(a - 1) && glued(a) && (c.is_punct(a, ':') || c.is_punct(a, '.')) && glued(a + 1) && number(a + 1)
}

/// Whether a unit of time comes next, so that a day with no month is a
/// count: `de 4` in `sinds rond de 4 uur` and in `tot rond de 4 dagen`,
/// `the 4` in `until around the 4 days`.
fn unit_follows(c: &Ctx<'_>) -> bool {
    use crate::engine::rule::Grammar;
    use crate::lang::{en::time as en, es::time as es, nl::time as nl};
    let named = |words: &crate::engine::Lexicon, w: &str, unit| words.lookup(w).iter().any(|e| e.dim == unit);
    c.after().is_some_and(|a| {
        let w = c.word(a);
        w == "uur"
            || named(en::ENGLISH_TIMES.lexicon(), w, en::UNIT)
            || named(es::SPANISH_TIMES.lexicon(), w, es::UNIT)
            || named(nl::DUTCH_TIMES.lexicon(), w, nl::UNIT)
    })
}

/// Whether the period the day is counted in comes next: `the 20th` in
/// `since around the 20th of last month`, `de 20e` in `sinds rond de 20e
/// van vorige maand`. Alone the day would be the 20th of the running
/// month, a second bound beside the month named. Each language has its
/// own word: the Dutch `of` is "or" (`tot rond de 4 of eerder`).
fn period_follows(c: &Ctx<'_>) -> bool {
    let of = if (c.start..c.end).any(|i| c.word(i) == "around") { "of" } else { "van" };
    c.after().is_some_and(|a| c.word(a) == of)
}

pub(in crate::lang) fn b_before_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!season_range_follows(v, c)).then(|| approx_bound(c, v.last()?, Relation::Before))?
}

pub(in crate::lang) fn b_after_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!season_range_follows(v, c)).then(|| approx_bound(c, v.last()?, Relation::After))?
}

pub(in crate::lang) fn b_since_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_range(c)).then(|| approx_bound(c, v.last()?, Relation::Since))?
}

pub(in crate::lang) fn b_until_around(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    (!opens_range(c) && !later_follows(c)).then(|| approx_bound(c, v.last()?, Relation::Before))?
}

/// Whether a range end follows the point: `since around 4pm to 6pm` and
/// `vanaf omstreeks 1 juli t/m 5 juli` are ranges, which the range rules
/// read without the loose bound.
pub(in crate::lang) fn opens_range(c: &Ctx<'_>) -> bool {
    use crate::lang::{en::time as en, nl::time as nl};
    c.after().is_some_and(|a| en::opens_range_end(c, a) || nl::opens_range_end(c, a))
}

/// A lower bound after the loose upper-bound point supersedes it: `until
/// around 2010 or later`, `tot omstreeks 2010 of later`.
fn later_follows(c: &Ctx<'_>) -> bool {
    c.after().is_some_and(|a| a + 1 < c.lexed.len() && matches!((c.word(a), c.word(a + 1)), ("or" | "of", "later")))
}

/// Whether the season of a loose bound opens a range: `before around
/// summer 2016 to 2018`, `before around spring to summer`. A season with
/// no year opens one with another season alone. Before any other end the
/// range would have no dates (`after around spring until today`), and the
/// end is read by itself.
fn season_range_follows(v: &[Value], c: &Ctx<'_>) -> bool {
    use crate::engine::rule::Grammar;
    use crate::lang::en::time::{ENGLISH_TIMES, SEASON, opens_range_end};
    let Some(TimeValue::Point { point, .. }) = v.last().and_then(|value| tval(c, value)) else { return false };
    let DateSpec::Season { year, .. } = point.date else { return false };
    let season = |i: usize| ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == SEASON);
    c.after().is_some_and(|a| opens_range_end(c, a) && (year != YearRef::Any || a + 1 < c.lexed.len() && season(a + 1)))
}

/// `from around 2010` in a query. Before a tail that bounds the point from
/// above (`photos from around 2010 or earlier`) `from` names the source,
/// and the tail bounds the point, as it does without `around`.
fn b_from_around_query(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let tail = |a: usize| {
        a + 1 < c.lexed.len()
            && match (c.word(a), c.word(a + 1)) {
                ("or" | "and", "earlier") | ("or", "before") => true,
                // `from around 2010 and before 2015` has two bounds.
                ("and", "before") => a + 2 == c.lexed.len(),
                _ => false,
            }
    };
    (!c.after().is_some_and(tail)).then(|| b_since_around(v, c))?
}

/// `until around 2010` in a query: the bound takes the named day or
/// period in where `until 2010` does, so both end with 2010.
pub(in crate::lang) fn b_until_around_query(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let relation = super::bounds::DateCue::Until.relation(c, v.last()?)?;
    (!opens_range(c) && !later_follows(c)).then(|| approx_bound(c, v.last()?, relation))?
}

/// `by around July 20` in a query takes that day in, as `by July 20` does.
fn b_by_around_query(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let relation = super::bounds::DateCue::By.relation(c, v.last()?)?;
    (!opens_range(c) && !later_follows(c)).then(|| approx_bound(c, v.last()?, relation))?
}

/// A document rule as the query grammar reads it: `from` names a source
/// as often as a start (`photos from around 2018`), so only a query
/// reads `from around` as a bound. An upper bound is read as the query
/// reads it without `around`.
pub(in crate::lang::en::time) fn query_rule(rule: Rule) -> Rule {
    match rule.name {
        "moded_from_around" => Rule { build: b_from_around_query, ..rule },
        "moded_until_around" | "moded_till_around" | "moded_til_around" => Rule { build: b_until_around_query, ..rule },
        "moded_by_around" => Rule { build: b_by_around_query, ..rule },
        _ => rule,
    }
}

pub(super) static RULES: &[Rule] = &[
    rr("moded_since_around", MODED, &[word("since"), word("around"), node(DPOINT)], b_since_around),
    rr("moded_from_around", MODED, &[word("from"), word("around"), node(DPOINT)], super::b_query_only),
    rr("moded_until_around", MODED, &[word("until"), word("around"), node(DPOINT)], b_until_around),
    rr("moded_till_around", MODED, &[word("till"), word("around"), node(DPOINT)], b_until_around),
    rr("moded_til_around", MODED, &[word("til"), word("around"), node(DPOINT)], b_until_around),
    rr("moded_by_around", MODED, &[word("by"), word("around"), node(DPOINT)], b_until_around),
];
