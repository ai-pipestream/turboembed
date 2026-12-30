//! Relation words that take `the` before their point: `before the next
//! week`, `since the 2016 release`, `any time from the 3pm`.

use super::*;
use crate::engine::Grammar;
use crate::lang::en::time::{AMBIG, ENGLISH_TIMES, UNIT};

/// Whether an English relation word or sign takes `the` before `year to
/// date`. `since the year to date` is the year to date, read from `since
/// the year` and `to date` ([`b_moded_to_date`]), so the article rules
/// leave that point alone.
fn the_year_to_date(v: &[Value], c: &Ctx<'_>) -> bool {
    v.last().and_then(|point| date_of(c, point)) == Some(DateSpec::YearToDate)
        && (c.start..c.end).any(|i| c.word(i).eq_ignore_ascii_case("the"))
}

/// Whether `the` stands right before the point and makes it a noun or an
/// amount, not a date: a word with another common sense (`before the sun
/// came up`, `after the March on Washington`, `until the may fair`), a
/// dotted number (`after the 3.5 release`, `driven by the 2.2%
/// reduction`), or a number that a unit follows, as the unit grammar
/// reads one there (a measure, money, a currency code or sign, a degree
/// or `%`) or as this grammar's own lexicon names a time unit (`mins`,
/// `nights`, `weekdays`): `after the 1500 meters`, `by the 1/2 inch`,
/// `before the 1500 m race`, `before the 2000€ limit`, `before the 2000
/// mins`. One `weekend` or `quarter` after a year or a date is a stretch
/// of the calendar and leaves the date alone (`before the 2025 weekend
/// sale`, `after the 2016 quarter results`). Without the article nothing
/// changes: a bare `may` asks for its month cue and a dotted day stands
/// after `on`.
fn article_names_no_time(c: &Ctx<'_>) -> bool {
    let Some(the) = (c.start..c.end).find(|&i| c.word(i).eq_ignore_ascii_case("the")) else { return false };
    let point = the + 1..c.end;
    if point.is_empty() || !c.nodes_at(point.start, DPOINT).any(|node| node.end as usize == c.end) {
        return false;
    }
    if point.len() == 1 {
        let homograph = ENGLISH_TIMES.lexicon().lookup(c.word(point.start)).iter().any(|e| e.flags & AMBIG != 0);
        let dotted = c.lexeme(point.start).kind == Kind::Numeral && c.raw(point.start).contains('.');
        if homograph || dotted {
            return true;
        }
    }
    let amount = point.clone().all(|i| c.lexeme(i).kind != Kind::Word);
    let time_unit = |next: usize| {
        let word = c.word(next);
        let calendar = ["weekend", "quarter"].iter().any(|noun| word.eq_ignore_ascii_case(noun));
        !calendar && ENGLISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim == UNIT)
    };
    amount
        && c.after().is_some_and(|next| {
            c.joins_previous(next)
                && (c.punct(next) == Some('%')
                    || time_unit(next)
                    || (point.len() == 1 && price_after_number(c, next))
                    || crate::lang::en::unit::unit_after_number(c.word(next), c.raw(next)))
        })
}

/// `TOP`, `STD` and `SIT` alone leave a year in place. A price noun
/// on the same line makes them currency codes (#4967).
fn price_after_number(c: &Ctx<'_>, code: usize) -> bool {
    let Some(noun) = c.lexed.lexemes.get(code + 1) else { return false };
    crate::lang::en::currency_with_noun(c.raw(code), c.raw(code + 1), &c.text[noun.end as usize..])
        && !c.lexeme(code).glued
        && !noun.glued
        && crate::time::comparison::horizontal_gaps(&Ctx { end: code + 2, ..*c }, code - 1)
}

/// Whether the article rules leave the point alone: [`the_year_to_date`],
/// or a point the article makes a noun or an amount.
pub(in crate::lang) fn article_declines(v: &[Value], c: &Ctx<'_>) -> bool {
    the_year_to_date(v, c) || article_names_no_time(c)
}

/// A bound that a relation word takes across `the` (`before the next
/// week`), unless [`article_declines`] the point.
pub(in crate::lang) fn article_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    (!article_declines(v, c)).then(|| bound(v, c))?
}

/// A bound that declines only where [`article_names_no_time`]: the query
/// grammar's `until`, `till` and `by` builders keep their own reading of
/// `the year to date`.
pub(in crate::lang) fn noun_bound(v: &[Value], c: &Ctx<'_>, bound: crate::engine::Build) -> Option<Value> {
    (!article_names_no_time(c)).then(|| bound(v, c))?
}

/// `any time from X` stays one lower bound only while no range opens at
/// its `from` and runs past X. `any time from 3pm to 5pm` reads as the
/// range `from 3pm to 5pm` in a document, as in a query (#4764), and
/// `any time from 3pm` keeps its whole surface as a lower bound (#4749).
pub(in crate::lang) fn b_any_time_from(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let from = c.start + 2;
    // `to date` after the point closes the bound itself (`any time from
    // the year to date`), so a range that opens at `from` there yields.
    let to_date = c.nodes_at(c.end, DATE).any(|node| date_of(c, &node.value) == Some(DateSpec::CurrentDate));
    if !to_date
        && [RANGE, TRANGE, LRANGE].into_iter().any(|dim| c.nodes_at(from, dim).any(|node| node.end as usize > c.end))
    {
        return None;
    }
    article_bound(v, c, b_since)
}
