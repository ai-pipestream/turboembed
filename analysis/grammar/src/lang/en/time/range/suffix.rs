//! Bounds written after their point: `3pm or later`, `2018 and after`,
//! `noon or earlier`. A suffix keeps its bound before a following word
//! (`3pm or later appointments`), and yields only where its own last word
//! starts another time phrase (`3pm or later today`, `3pm or after 5pm`).

use crate::engine::{Dim, Grammar};
use crate::lang::en::time::{DAYWORD, HOLIDAY, PART, SEASON, WEEKDAY};

use super::modifiers::relate;
use super::*;

fn is_possessive_mark(c: char) -> bool {
    matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{FF07}')
}

/// `s` alone, or `s` with combining marks (`'s`, `'\u{0301}s`, `'s\u{0301}`).
fn is_possessive_s(word: &str) -> bool {
    let mut saw_s = false;
    for c in word.chars() {
        if ('\u{300}'..='\u{36f}').contains(&c) {
            continue;
        }
        if c == 's' && !saw_s {
            saw_s = true;
            continue;
        }
        return false;
    }
    saw_s
}

pub(super) fn is_possessive_after(c: &Ctx<'_>, at: usize) -> bool {
    let n = c.lexed.len();
    at + 2 < n
        && c.lexeme(at + 1).glued
        && c.punct(at + 1).is_some_and(is_possessive_mark)
        && c.lexeme(at + 2).glued
        && is_possessive_s(c.word(at + 2))
}

/// A clock, `now`, or `at` plus a bare hour sits just before this `or`,
/// so `or earlier` is the upper bound and not the start of `earlier tomorrow`.
fn bound_clock_before_or(c: &Ctx<'_>, or_at: usize) -> bool {
    if or_at == 0 {
        return false;
    }
    let prev = or_at - 1;
    match c.word(prev) {
        "pm" | "am" | "noon" | "midnight" | "now" | "oclock" | "clock" | "ish" => true,
        "m" if prev >= 2 && c.lexeme(prev).glued && c.is_punct(prev - 1, '.') && c.lexeme(prev - 1).glued => {
            matches!(c.word(prev - 2), "p" | "a")
        }
        "." if prev >= 3 && c.lexeme(prev).glued && c.word(prev - 1) == "m" && c.lexeme(prev - 1).glued => {
            c.is_punct(prev - 2, '.') && c.lexeme(prev - 2).glued && matches!(c.word(prev - 3), "p" | "a")
        }
        _ => {
            c.lexeme(prev).kind == Kind::Numeral
                && prev > 0
                && (c.word(prev - 1) == "at" || (c.lexeme(prev).glued && c.is_punct(prev - 1, ':')))
        }
    }
}

/// Whether lexeme `at` is in the time vocabulary as one of `dims`; a
/// unit counts only in the singular (`week`, not `weeks`).
fn is_time_word(c: &Ctx<'_>, at: usize, dims: &[Dim]) -> bool {
    at < c.lexed.len()
        && crate::lang::en::time::ENGLISH_TIMES
            .lexicon()
            .lookup(c.word(at))
            .iter()
            .any(|e| dims.contains(&e.dim) && (e.dim != UNIT || e.flags & crate::lang::en::time::PLURAL == 0))
}

/// Whether lexeme `at` can start the point of `earlier than`: a numeral,
/// `now`, `noon`, `midnight`, or a day, month, season or holiday word.
fn starts_point(c: &Ctx<'_>, at: usize) -> bool {
    at < c.lexed.len()
        && (c.lexeme(at).kind == Kind::Numeral
            || matches!(c.word(at), "now" | "noon" | "midnight")
            || is_time_word(c, at, &[WEEKDAY, MONTH, DAYWORD, RELW, SEASON, HOLIDAY]))
}

/// Whether a point `than` can compare to starts at lexeme `at`: a word
/// [`starts_point`] knows, or any point the chart holds there, such as
/// `mid 2021`, `half past five` or `the weekend`. The parse runs right to
/// left, so that point is built before the words in front of it are read.
fn starts_than_point(c: &Ctx<'_>, at: usize) -> bool {
    let after_article = if at < c.lexed.len() && c.word(at) == "the" { at + 1 } else { at };
    starts_point(c, at) || [at, after_article].iter().any(|&p| c.nodes_at(p, DPOINT).next().is_some())
}

/// Whether the lexemes from `at`, just after `or earlier`, make a phrase
/// with `earlier` that the bound yields to: `earlier today`, `earlier
/// yesterday`, `earlier this week`, `earlier next Friday`, `earlier in the
/// week`, `earlier than 5pm`. A head word alone is not enough: `earlier
/// than expected`, `earlier this morning` and `earlier next time` are no
/// such phrase, so the bound stays. Neither is a possessive
/// (`today's notes`).
fn starts_earlier_phrase(c: &Ctx<'_>, at: usize) -> bool {
    if is_possessive_after(c, at) {
        return false;
    }
    match c.word(at) {
        "today" | "yesterday" => true,
        "this" | "next" | "last" => is_time_word(c, at + 1, &[UNIT, WEEKDAY]),
        "than" => starts_point(c, at + 1),
        "-" => at + 1 < c.lexed.len() && c.lexeme(at + 1).glued && c.word(at + 1) == "than" && starts_point(c, at + 2),
        "in" => at + 2 < c.lexed.len() && c.word(at + 1) == "the" && is_time_word(c, at + 2, &[UNIT]),
        _ => false,
    }
}

/// Whether the lexemes from `at`, just after `or later` or `and later`,
/// make a phrase with `later` that the bound yields to: `later today`,
/// `later this week`, `later next Friday`, `later in the week`, `later
/// than 5pm`. Any other word leaves the bound, and a day after it stays a
/// day of its own (`3pm or later tomorrow`, `3pm or later Wednesday`), as
/// one does after `or earlier`.
fn starts_later_phrase(c: &Ctx<'_>, at: usize) -> bool {
    if is_possessive_after(c, at) {
        return false;
    }
    match c.word(at) {
        "today" => true,
        "this" | "next" | "last" => is_time_word(c, at + 1, &[UNIT, WEEKDAY]),
        "than" => starts_than_point(c, at + 1),
        "-" => {
            at + 1 < c.lexed.len() && c.lexeme(at + 1).glued && c.word(at + 1) == "than" && starts_than_point(c, at + 2)
        }
        "in" => at + 2 < c.lexed.len() && c.word(at + 1) == "the" && is_time_word(c, at + 2, &[UNIT]),
        _ => false,
    }
}

/// Whether the lexemes from `at`, just after `or after` or `and after`,
/// name a point that `after` bounds on its own: `after 5pm`, `after
/// lunch`, `after the weekend`, `after next week`.
fn starts_after_phrase(c: &Ctx<'_>, at: usize) -> bool {
    if is_possessive_after(c, at) || at >= c.lexed.len() {
        return false;
    }
    let head = if matches!(c.word(at), "the" | "a" | "an" | "this" | "next" | "last") { at + 1 } else { at };
    starts_point(c, head) || is_time_word(c, head, &[UNIT, PART])
}

/// Whether a suffix bound whose last word is the lexeme before `at`
/// yields to a phrase that word starts: [`starts_later_phrase`] for
/// `later`, any word for `after`, and `greater than` before a point
/// (see [`starts_after_phrase`]) for `greater`.
fn starts_suffix_phrase(c: &Ctx<'_>, at: usize) -> bool {
    match c.word(at - 1) {
        "later" => starts_later_phrase(c, at),
        // `after` is a preposition before any word: `2026 and after the merger`.
        "after" => c.lexeme(at).kind != Kind::Punct,
        "greater" => c.word(at) == "than" && (starts_after_phrase(c, at + 1) || starts_than_point(c, at + 1)),
        _ => false,
    }
}

/// Whether the suffix bound matched at `c` stands (`2018 or later`,
/// `monday and after`, `3pm and greater`): its words sit on one line, and
/// its last word starts no phrase of its own. A word after it that is no
/// such phrase leaves the bound (`3pm or later appointments`). A break
/// inside the two words (`3pm or\nlater`) still leaves them the suffix.
///
/// Before a word the bound also yields to a longer reading that ends with
/// its point: `until 2018 and later growth`, `2010 to 2015 and later
/// growth`.
pub(in crate::lang::en::time) fn suffix_stands(c: &Ctx<'_>) -> bool {
    crate::time::comparison::horizontal_gaps(&Ctx { end: c.end - 1, ..*c }, c.start)
        && !c.after().is_some_and(|at| {
            starts_suffix_phrase(c, at) || (c.lexeme(at).kind != Kind::Punct && ends_longer_reading(c))
        })
}

/// Whether a bound, a range or a point that starts earlier ends with the
/// point of the suffix bound matched at `c`. No bound or range that ends
/// there is longer than eight lexemes before the point.
fn ends_longer_reading(c: &Ctx<'_>) -> bool {
    let end = c.end - 2;
    (c.start.saturating_sub(8)..c.start).any(|p| {
        [MODED, RANGE, TRANGE, LRANGE, DPOINT].iter().any(|&dim| c.nodes_at(p, dim).any(|n| n.end as usize == end))
    })
}

/// Whether a point can end at the lexeme before the `or` or `and` at
/// `joiner`: a clock (see [`bound_clock_before_or`]), a numeral, or a
/// word of the time vocabulary (`monday or later`, `2018 and later`).
fn point_before_joiner(c: &Ctx<'_>, joiner: usize) -> bool {
    joiner > 0
        && (bound_clock_before_or(c, joiner)
            || c.lexeme(joiner - 1).kind == Kind::Numeral
            || !crate::lang::en::time::ENGLISH_TIMES.lexicon().lookup(c.word(joiner - 1)).is_empty())
}

/// Whether a match starting at `earlier` must leave that word to a bound
/// before it (`3pm or earlier Tuesday`): the bound and this match are
/// decided by the same [`starts_earlier_phrase`], so a longer match does
/// not take `earlier` from a bound that keeps it.
pub(super) fn bound_takes_earlier(c: &Ctx<'_>) -> bool {
    c.before().is_some_and(|or_at| c.word(or_at) == "or" && bound_clock_before_or(c, or_at))
        && !starts_earlier_phrase(c, c.start + 1)
}

/// Whether a match starting at `later` must leave that word to a bound
/// before it (`3pm or later Tuesday`, `monday and later next time`), by
/// the same [`starts_later_phrase`] that decides the bound.
pub(super) fn bound_takes_later(c: &Ctx<'_>) -> bool {
    c.word(c.start) == "later"
        && c.before().is_some_and(|joiner| matches!(c.word(joiner), "or" | "and") && point_before_joiner(c, joiner))
        && !(c.start + 1 < c.lexed.len() && starts_later_phrase(c, c.start + 1))
}

fn b_or_bound(v: &[Value], c: &Ctx<'_>, relation: Relation) -> Option<Value> {
    // Check before building the node so a parent cannot consume the suffix
    // when it starts its own expression, as in `earlier today` or `later
    // today`: the bound is refused when its last word starts a temporal
    // phrase, and stands before any other word.
    let blocked = match relation {
        Relation::Until => c.after().is_some_and(|a| starts_earlier_phrase(c, a)),
        _ => c.after().is_some_and(|a| starts_later_phrase(c, a)),
    };
    if blocked {
        return None;
    }
    // Keep a leading `before` so `before 3pm or earlier` stays `< 15:00`
    // instead of letting the longer suffix replace it with `<= 15:00`.
    if relation == Relation::Until && c.before().is_some_and(|p| c.word(p) == "before") {
        return None;
    }
    let point = plain(c, &v[0])?;
    // An instant only: a clock or `now`, as `now or later` is one.
    matches!(point.time, TimeOfDay::Clock(_) | TimeOfDay::Now).then(|| relate(c, &v[0], relation))?
}

pub(super) fn b_or_earlier(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    b_or_bound(v, c, Relation::Until)
}

pub(super) fn b_or_later(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    b_or_bound(v, c, Relation::Since)
}
