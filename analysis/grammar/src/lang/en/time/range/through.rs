//! `through`, `thru` and `up to`, and Dutch `tot en met`, in a query: an
//! upper bound before a whole period named from the reference.

use crate::engine::{Dim, Grammar, Lexicon};
use crate::lang::en::time::{ENGLISH_TIMES, MONTH, PART, WEEKDAY};

use super::modifiers::{relate, whole_relative_period};
use super::*;

/// `at`, `om`: the words that put a clock after a day.
const AT: &[&str] = &["at", "om"];
/// `after`, `na`: the words that put a clock after a day.
const AFTER: &[&str] = &["after", "na"];
/// `of`, `van`: the words that put a month or a day after a period.
const OF: &[&str] = &["of", "van"];
/// The grains whose unit after an article takes `of` or `after` to name a
/// point (`the month of october`, `the week after next`).
const OF_GRAINS: &[TimeGrain] = &[TimeGrain::Week, TimeGrain::Month, TimeGrain::Quarter, TimeGrain::Year];
/// The articles that make a unit a point of its own (`the week`).
const ARTICLES: &[&str] = &["the", "de", "het"];
/// Words that name a time of day by themselves and are not in the lexicon.
const NOON: &[&str] = &["noon", "midnight"];
/// Words that follow an hour to make it a clock.
const HOUR_MARKS: &[&str] = &["am", "pm", "uur"];
/// A year is named by its four digits: `the year 2008`.
const YEAR_DIGITS: usize = 4;
/// The last week number of a year.
const MAX_WEEK: u8 = 53;

/// What a language lets follow a period so that the two are one point.
pub(in crate::lang) struct Joiners<'a> {
    pub lexicon: &'a Lexicon,
    pub weekday: Dim,
    pub part: Dim,
    pub month: Dim,
    /// The dims of the words that spell an hour: `five`, `eleven`, `twenty`.
    pub hour_words: &'a [Dim],
    /// The grains a number after an article names: `the week 31`.
    pub numbered: &'a [TimeGrain],
}

impl Joiners<'_> {
    fn is(&self, word: &str, dim: Dim) -> bool {
        self.lexicon.lookup(word).iter().any(|e| e.dim == dim)
    }

    fn is_hour_word(&self, word: &str) -> bool {
        self.lexicon.lookup(word).iter().any(|e| self.hour_words.contains(&e.dim))
    }
}

/// The English query builder for `through`, `thru` and `up to`.
pub(in crate::lang) fn b_through_period(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let joiners = Joiners {
        lexicon: ENGLISH_TIMES.lexicon(),
        weekday: WEEKDAY,
        part: PART,
        month: MONTH,
        hour_words: &[crate::lang::en::UNIT, crate::lang::en::TEEN, crate::lang::en::TENS],
        numbered: &[TimeGrain::Week, TimeGrain::Year],
    };
    through_period(v, c, &joiners)
}

/// Before a whole period named from the reference (`through next week`)
/// the cue is an upper bound that takes in the period, as `until` is.
/// Before any other point it reads nothing, and the point reads alone. So
/// does a period that the next words go on naming ([`goes_on`]): the
/// period is then only the start of a longer point. A bare `to` has no
/// such rule: with no range start before it, it names a goal (`move the
/// meeting to next week`), not a range end.
pub(in crate::lang) fn through_period(v: &[Value], c: &Ctx<'_>, joiners: &Joiners<'_>) -> Option<Value> {
    let point = v.last()?;
    if !whole_relative_period(c, point)? {
        return None;
    }
    let TimeValue::Point { point: p, .. } = tval(c, point)? else { return None };
    (!goes_on(c, p.date, joiners)).then(|| relate(c, point, Relation::Until))?
}

/// Whether the words after the match go on naming its period, so that a
/// longer point reads from them. Each period takes only the words that
/// join it, as the point reads with no cue:
///
/// - a day takes a clock (`tomorrow 3pm`, `tomorrow at noon`, `today
///   after 5pm`) or a part of the day (`tomorrow morning`, `tomorrow in
///   the morning`), not a weekday, a bare number, or `at the office`;
/// - a week takes a weekday (`next week monday`);
/// - `last week` takes a month after `of` (`last week of october`);
/// - a unit after an article takes `of` or `after` (`the month of
///   october`, `the week after next`) and, for a week or a year, its
///   number (`the week 31`, `the year 2008`).
///
/// Any other period keeps its bound: `through next month monday`,
/// `through next week after lunch`.
fn goes_on(c: &Ctx<'_>, date: DateSpec, joiners: &Joiners<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    let word = c.word(next);
    if c.end >= 2 && ARTICLES.contains(&c.word(c.end - 2)) {
        let of =
            date.grain().is_some_and(|grain| OF_GRAINS.contains(&grain)) && (word == "after" || OF.contains(&word));
        return of || numbers_the_unit(c, date, next, joiners);
    }
    match date {
        DateSpec::Rel { grain: TimeGrain::Day, .. } => day_goes_on(c, next, joiners),
        DateSpec::Rel { grain: TimeGrain::Week, .. } => {
            joiners.is(word, joiners.weekday) || last_of_month(c, next, joiners)
        }
        _ => false,
    }
}

/// Whether the number at `next` names the unit after an article.
fn numbers_the_unit(c: &Ctx<'_>, date: DateSpec, next: usize, joiners: &Joiners<'_>) -> bool {
    let Some(grain) = date.grain() else { return false };
    c.lexeme(next).kind == Kind::Numeral
        && !glued_to_next(c, next)
        && joiners.numbered.contains(&grain)
        && match grain {
            TimeGrain::Year => c.word(next).len() == YEAR_DIGITS,
            TimeGrain::Week => c.word(next).parse::<u8>().is_ok_and(|week| (1..=MAX_WEEK).contains(&week)),
            _ => true,
        }
}

/// Whether a word is written right after lexeme `at` (`3pm`).
fn glued_to_next(c: &Ctx<'_>, at: usize) -> bool {
    at + 1 < c.lexed.len() && c.lexeme(at + 1).glued && c.lexeme(at + 1).is_alnum()
}

/// `last week of october`: the week of a month, not a week and a month.
fn last_of_month(c: &Ctx<'_>, next: usize, joiners: &Joiners<'_>) -> bool {
    c.end >= 2
        && c.word(c.end - 2) == "last"
        && OF.contains(&c.word(next))
        && next + 1 < c.lexed.len()
        && joiners.is(c.word(next + 1), joiners.month)
}

/// Whether the words from `next` make a point of a day and what follows.
fn day_goes_on(c: &Ctx<'_>, next: usize, joiners: &Joiners<'_>) -> bool {
    let word = c.word(next);
    if is_part(c, next, joiners) || is_clock(c, next) {
        return true;
    }
    let after = next + 1;
    if AT.contains(&word) {
        return starts_clock_after_at(c, after, joiners);
    }
    if AFTER.contains(&word) {
        return is_clock(c, after) || is_noon(c, after);
    }
    word == "in" && after + 1 < c.lexed.len() && ARTICLES.contains(&c.word(after)) && is_part(c, after + 1, joiners)
}

fn is_noon(c: &Ctx<'_>, at: usize) -> bool {
    at < c.lexed.len() && NOON.contains(&c.word(at))
}

/// Whether lexeme `at` is a part of the day, `noon` and `midnight` too.
fn is_part(c: &Ctx<'_>, at: usize, joiners: &Joiners<'_>) -> bool {
    is_noon(c, at) || (at < c.lexed.len() && joiners.is(c.word(at), joiners.part))
}

/// Whether the lexemes from `at` are an hour that says it is a clock:
/// `3pm`, `5 pm`, `15 uur`, `5:30`. A bare number is not.
fn is_clock(c: &Ctx<'_>, at: usize) -> bool {
    if at >= c.lexed.len() || c.lexeme(at).kind != Kind::Numeral {
        return false;
    }
    let next = at + 1;
    next < c.lexed.len()
        && (HOUR_MARKS.contains(&c.word(next))
            || (c.is_punct(next, ':') && c.lexeme(next).glued && next + 1 < c.lexed.len() && c.lexeme(next + 1).glued))
}

/// Whether the lexemes from `at`, after `at` or `om`, start a clock: an
/// hour as a number or a word, `noon` or `midnight`.
fn starts_clock_after_at(c: &Ctx<'_>, at: usize, joiners: &Joiners<'_>) -> bool {
    at < c.lexed.len() && (c.lexeme(at).kind == Kind::Numeral || is_noon(c, at) || joiners.is_hour_word(c.word(at)))
}

/// The document builder of the rules [`through_period`] reads in a query:
/// the document grammar keeps the Recognizers-Text reading, which has no
/// bound there.
pub(in crate::lang) fn b_query_only(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    None
}
