//! `through`, `thru` and `up to`, and Dutch `tot en met`, in a query: an
//! upper bound before a whole date, which it takes in (`through next
//! week`, `through july 20`).

use crate::engine::{Dim, Grammar, Lexicon};
use crate::lang::en::time::{ENGLISH_TIMES, MONTH, PART, WEEKDAY};
use crate::time::Duration;

use super::modifiers::{relate, whole_date};
use super::*;

/// `at`, `om`, `rond`: the words that put a clock after a day.
const AT: &[&str] = &["at", "om", "rond"];
/// `after`, `before`, `by`, `na`, `voor`: the words that put a clock
/// bound after a day (`tomorrow by 5pm`, `morgen voor 5 uur`).
const AFTER: &[&str] = &["after", "before", "by", "na", "voor"];
/// The apostrophes of Dutch `'s middags`.
const APOSTROPHES: &[&str] = &["'", "\u{2018}", "\u{2019}"];
/// The words that count a day from a date after a length: `2 weeks from
/// today`, `a day after tomorrow`, `2 dagen voor vrijdag`.
pub(in crate::lang) const FROM: &[&str] = &["after", "before", "from", "na", "voor", "vanaf"];
/// `of`, `van`: the words that put a month or a day after a period.
const OF: &[&str] = &["of", "van"];
/// The grains whose unit after an article takes `of` or `after` to name a
/// point (`the month of october`, `the week after next`).
const OF_GRAINS: &[TimeGrain] = &[TimeGrain::Week, TimeGrain::Month, TimeGrain::Quarter, TimeGrain::Year];
/// The grains a number after an article names, in both languages: `the
/// week 31`, `het jaar 2008`. No rule numbers a month (`de maand 10`).
pub(in crate::lang) const NUMBERED: &[TimeGrain] = &[TimeGrain::Week, TimeGrain::Year];
/// The articles that make a unit a point of its own (`the week`).
const ARTICLES: &[&str] = &["the", "de", "het"];
/// Words that name a time of day by themselves and are not in the lexicon.
const NOON: &[&str] = &["noon", "midnight"];
/// The last hour and minute a clock in figures names: `24:00`, `5:59`.
const MAX_HOUR: u8 = 24;
const MAX_MINUTE: u8 = 59;
/// A minute has both its digits: `5:05`, not `5:5`.
const MINUTE_DIGITS: usize = 2;
/// A year is named by its four digits: `the year 2008`.
const YEAR_DIGITS: usize = 4;
/// The last week number of a year.
const MAX_WEEK: u8 = 53;
/// The last day a month has.
const MAX_DAY: u8 = 31;
/// The hours a word names before an hour mark or after `half`: `twelve
/// pm`, `half twaalf`. `dertien uur` is a length, not a clock.
const WORD_HOURS: std::ops::RangeInclusive<i64> = 1..=12;
/// The last hour a number names after `half`: `half 24`.
const MAX_HALF_HOUR: u8 = 24;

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
    /// The words that put a half hour before the hour they name: Dutch
    /// `half vier`, `half 4`.
    pub half: &'a [&'a str],
    /// The words that follow an hour to make it a clock (`am`, `pm`;
    /// `uur`) and the last hour in figures they follow: `12 pm`, `24 uur`.
    pub hour_marks: (&'a [&'a str], u8),
    /// Whether the language is Dutch, which scopes duration units, `een`,
    /// and `de`/`het ... van` to Dutch rules only.
    pub dutch: bool,
}

impl Joiners<'_> {
    fn is(&self, word: &str, dim: Dim) -> bool {
        self.lexicon.lookup(word).iter().any(|e| e.dim == dim)
    }

    /// Whether lexeme `at` is a word that names an hour of the clock by
    /// itself: `five`, `vijf`, `twaalf`. The Dutch article `een` is not
    /// (`een uur` is one hour long); only the accented `één` is the hour.
    fn names_hour(&self, c: &Ctx<'_>, at: usize) -> bool {
        let named = self
            .lexicon
            .lookup(c.word(at))
            .iter()
            .any(|e| self.hour_words.contains(&e.dim) && WORD_HOURS.contains(&e.value));
        named && !c.raw(at).eq_ignore_ascii_case("een")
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
        numbered: NUMBERED,
        half: &[],
        hour_marks: (&["am", "pm"], 12),
        dutch: false,
    };
    through_period(v, c, &joiners)
}

/// Before a whole date, named from the reference (`through next week`) or
/// by itself (`through july 20`, `through friday`, `through 2027`), the
/// cue is an upper bound that takes in the date, as `until` is before the
/// dates [`whole_date`] names (#4465). Before any other point, such as a
/// clock, it reads nothing, and the point reads alone. So does a date
/// that the next words go on naming ([`goes_on`]): the date is then only
/// the start of a longer point. A bare `to` has no such rule: with no
/// range start before it, it names a goal (`move the meeting to next
/// week`), not a range end.
pub(in crate::lang) fn through_period(v: &[Value], c: &Ctx<'_>, joiners: &Joiners<'_>) -> Option<Value> {
    let point = v.last()?;
    whole_date(c, point)??;
    let TimeValue::Point { point: p, .. } = tval(c, point)? else { return None };
    (!goes_on(c, p.date, p.shift, joiners)).then(|| relate(c, point, Relation::Until))?
}

/// Whether the words after the match go on naming its date, so that a
/// longer point reads from them. Each date takes only the words that
/// join it, as the point reads with no cue:
///
/// - a bare month takes its day in figures ([`month_goes_on`]);
/// - a day takes a clock (`tomorrow 3pm`, `tomorrow at noon`, `today
///   after 5pm`, `tomorrow by 5pm`, `morgen vijf uur`, `morgen half
///   vier`, `morgen 17.00`) or a part of the day (`tomorrow morning`,
///   `tomorrow in the morning`, `morgen 's middags`), not a weekday, a
///   bare number or hour word, or `at the office`;
/// - a week takes a weekday (`next week monday`);
/// - `last week` takes a month after `of` (`last week of october`);
/// - a unit after an article takes `of` or `after` (`the month of
///   october`, `the week after next`) and, for a week or a year, its
///   number (`the week 31`, `the year 2008`).
///
/// A holiday takes no clock or part, as no rule joins one after it
/// (`through christmas 3pm` keeps its bound).
///
/// A match that ends in the hour of a clock is a day and a clock, not a
/// date (`20 juli 15 uur`). Any other date keeps its bound: `through next
/// month monday`, `through next week after lunch`. A moved date keeps its
/// bound unless its open duration goes on ([`open_duration_continues`]),
/// except the day next to a date, which takes a clock or a part as a day
/// does (`the day after tomorrow 3pm`, [`next_to_a_date`]), and a day
/// counted from a date, which takes a clock as that date does (`2 weeks
/// from today 3pm`, [`counted_from_a_date`]).
fn goes_on(c: &Ctx<'_>, date: DateSpec, shift: Duration, joiners: &Joiners<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    // A bare month before its day is only the start of the date, moved or
    // not: `july` in `the day after july 20`.
    if month_goes_on(c, date, next) {
        return true;
    }
    let holiday = matches!(date, DateSpec::Holiday { .. } | DateSpec::HolidayNear { .. });
    if !shift.is_zero() && !next_to_a_date(c) {
        // A counted match ending in the hour of a clock is a day and a
        // clock, as below: `a week from monday five pm`.
        let clock = is_clock(c, c.end - 1, joiners) || (date.is_day() && clock_goes_on(c, next, joiners));
        return (!holiday && counted_from_a_date(c, joiners) && clock) || open_duration_continues(c, next, joiners);
    }
    // The last word of the match is the hour of a clock, not a part of
    // the date: `20 juli 15 uur`, `july 20 5 pm`, `friday five pm`.
    let last = c.end - 1;
    if is_clock(c, last, joiners) {
        return true;
    }
    let word = c.word(next);
    if c.end >= 2 && ARTICLES.contains(&c.word(c.end - 2)) {
        // Mirror `bounds::bare_unit_goes_on` for Dutch `de`/`het ... van`
        // (`de dag van morgen`, `het weekend van 10 april`). English keeps
        // its query-layer behavior where `until` re-attaches differently.
        if joiners.dutch && matches!(date, DateSpec::Rel { n: 0, .. } | DateSpec::Fortnight { n: 0 }) && word == "van" {
            return true;
        }
        let of =
            date.grain().is_some_and(|grain| OF_GRAINS.contains(&grain)) && (word == "after" || OF.contains(&word));
        return of || numbers_the_unit(c, date, next, joiners.numbered);
    }
    match date {
        _ if date.is_day() && !holiday => day_goes_on(c, next, joiners),
        DateSpec::Rel { grain: TimeGrain::Week, .. } => {
            joiners.is(word, joiners.weekday) || last_of_month(c, next, joiners)
        }
        _ => false,
    }
}

/// Whether the match names the day next to a date (`the day after
/// tomorrow`, `the day before friday`): that day takes a clock or a part
/// after it as the date would, where a date moved by a counted length
/// (`2 days from now`, `a day after tomorrow`) takes none.
fn next_to_a_date(c: &Ctx<'_>) -> bool {
    let after_cue = if c.word(c.start) == "up" { c.start + 2 } else { c.start + 1 };
    after_cue + 2 < c.end
        && c.word(after_cue) == "the"
        && c.word(after_cue + 1) == "day"
        && matches!(c.word(after_cue + 2), "after" | "before")
}

/// Whether the match counts a day from a date written after the length
/// (`2 weeks from today`, `a day after tomorrow`, `2 dagen voor
/// vrijdag`), where `2 days from now`, `in 2 days` and `3 days ago` are
/// counted from the reference. The query reads a clock after it with the
/// date it is counted from: `2 weeks from today 3pm` is one point.
fn counted_from_a_date(c: &Ctx<'_>, joiners: &Joiners<'_>) -> bool {
    (c.start..c.end.saturating_sub(2))
        .any(|at| unit_rank(c.word(at), joiners.dutch).is_some() && FROM.contains(&c.word(at + 1)))
        && !matches!(c.word(c.end - 1), "now" | "nu")
}

/// Whether a clock follows a day counted from a date, as it joins the
/// date: `3pm`, `noon`, `at five`, `om half 4`, `half 4`. A part of the
/// day and a clock bound do not join a counted day (`2 weeks from today
/// morning`, `2 weeks from today after 3pm`).
fn clock_goes_on(c: &Ctx<'_>, next: usize, joiners: &Joiners<'_>) -> bool {
    if is_clock(c, next, joiners) || is_half_hour(c, next, joiners) || is_noon(c, next) {
        return true;
    }
    let after = next + 1;
    AT.contains(&c.word(next)) && (starts_clock_after_at(c, after, joiners) || is_half_hour(c, after, joiners))
}

/// Whether an open duration (`in 2 days`, `over 2 dagen`) goes on with a
/// smaller unit after it (`3 hours`, `een uur`), so that the longer
/// duration reads instead of the bound. A tail the duration does not
/// take keeps the bound: a clock or a part (`3pm`, `morning`, `5u`), or
/// a unit no smaller than the open one (`3 days` after `in 2 days`).
fn open_duration_continues(c: &Ctx<'_>, next: usize, joiners: &Joiners<'_>) -> bool {
    let Some(open) = unit_rank(c.word(c.end - 1), joiners.dutch) else { return false };
    let count =
        c.lexeme(next).kind == Kind::Numeral || joiners.names_hour(c, next) || (joiners.dutch && c.word(next) == "een");
    count && next + 1 < c.lexed.len() && unit_rank(c.word(next + 1), joiners.dutch).is_some_and(|tail| tail < open)
}

/// The rank of a duration-unit word in the active language, seconds
/// lowest, or `None` for anything else. `u` is no continuing unit: `5u` is
/// a clock.
fn unit_rank(word: &str, dutch: bool) -> Option<u8> {
    if dutch {
        Some(match word {
            "seconde" | "seconden" => 0,
            "minuut" | "minuten" => 1,
            "uur" | "uren" => 2,
            "dag" | "dagen" => 3,
            "week" | "weken" => 4,
            "maand" | "maanden" => 5,
            "jaar" | "jaren" => 6,
            _ => return None,
        })
    } else {
        Some(match word {
            "second" | "seconds" => 0,
            "minute" | "minutes" => 1,
            "hour" | "hours" => 2,
            "day" | "days" => 3,
            "week" | "weeks" => 4,
            "month" | "months" => 5,
            "year" | "years" => 6,
            _ => return None,
        })
    }
}

/// Whether the number after a bare month is its day (`july 20`), so that
/// the month is only the start of a longer date. The longer date has a
/// match of its own, which keeps the bound or stands down by the words
/// after it (`through july 20 3pm`). A number no month has for a day
/// leaves the month its bound (`through july 45`).
fn month_goes_on(c: &Ctx<'_>, date: DateSpec, next: usize) -> bool {
    let DateSpec::Cal { month, day, .. } = date else { return false };
    month > 0
        && day == 0
        && !glued_to_next(c, next)
        && c.word(next).parse::<u8>().is_ok_and(|n| (1..=MAX_DAY).contains(&n))
}

/// Whether the number at `next` names the unit after an article, one of
/// the `numbered` grains: a week number a year has, or a year in four
/// figures. `until` (`tot`) declines its bound by the same rule.
pub(super) fn numbers_the_unit(c: &Ctx<'_>, date: DateSpec, next: usize, numbered: &[TimeGrain]) -> bool {
    let Some(grain) = date.grain() else { return false };
    c.lexeme(next).kind == Kind::Numeral
        && !glued_to_next(c, next)
        && numbered.contains(&grain)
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
    if is_part(c, next, joiners) || is_clock(c, next, joiners) || is_half_hour(c, next, joiners) {
        return true;
    }
    let after = next + 1;
    if AT.contains(&word) {
        return starts_clock_after_at(c, after, joiners) || is_half_hour(c, after, joiners);
    }
    // Dutch `'s middags`: the part of the day stands after `'s`.
    if APOSTROPHES.contains(&word) && after < c.lexed.len() && c.lexeme(after).glued && c.word(after) == "s" {
        return is_part(c, after + 1, joiners);
    }
    if AFTER.contains(&word) {
        return is_clock(c, after, joiners) || is_noon(c, after);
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
/// `3pm`, `5 pm`, `15 uur`, `5:30`, and the hour as a word before its
/// mark (`five pm`, `vijf uur`). A bare number or hour word is not, and
/// neither is a number no clock has (`13 pm`, `25 uur`, `25:30`) or the
/// other language's mark (`5 uur` in English).
fn is_clock(c: &Ctx<'_>, at: usize, joiners: &Joiners<'_>) -> bool {
    let numeral = at < c.lexed.len() && c.lexeme(at).kind == Kind::Numeral;
    // An hour and its minutes after a period are a clock with no mark: `17.00`.
    if numeral && c.word(at).contains('.') && hour_figure(c.word(at), MAX_HOUR) {
        return true;
    }
    let next = at + 1;
    if next >= c.lexed.len() {
        return false;
    }
    let (marks, last) = joiners.hour_marks;
    // A mark of one letter is written right after its hour: `5u`.
    let marked =
        marks.contains(&c.word(next)) && (c.word(next).len() > 1 || (c.lexeme(next).glued && !glued_to_next(c, next)));
    if marked || dotted_mark(c, next, marks) {
        return (numeral && hour_figure(c.word(at), last)) || joiners.names_hour(c, at);
    }
    let minute = next + 1;
    numeral
        && up_to(c.word(at), MAX_HOUR)
        && c.is_punct(next, ':')
        && c.lexeme(next).glued
        && minute < c.lexed.len()
        && c.lexeme(minute).glued
        && c.lexeme(minute).kind == Kind::Numeral
        && is_minute(c.word(minute))
}

fn up_to(figure: &str, max: u8) -> bool {
    figure.parse::<u8>().is_ok_and(|n| n <= max)
}

/// A minute has both its digits: `05`, not `5` or `75`.
fn is_minute(figure: &str) -> bool {
    figure.len() == MINUTE_DIGITS && up_to(figure, MAX_MINUTE)
}

/// An hour in figures up to `last`, alone or with its minutes after a
/// period: `5`, `17`, `5.30`.
fn hour_figure(figure: &str, last: u8) -> bool {
    match figure.split_once('.') {
        Some((hour, minute)) => up_to(hour, last) && is_minute(minute),
        None => up_to(figure, last),
    }
}

/// Whether the lexemes from `at` spell a two-letter hour mark with a
/// period between its letters: `p.m.`, `a.m`.
fn dotted_mark(c: &Ctx<'_>, at: usize, marks: &[&str]) -> bool {
    let second = at + 2;
    second < c.lexed.len()
        && c.is_punct(at + 1, '.')
        && c.lexeme(at + 1).glued
        && c.lexeme(second).glued
        && marks.iter().any(|mark| {
            mark.len() == 2 && mark.starts_with(c.word(at)) && mark.ends_with(c.word(second)) && c.word(at).len() == 1
        })
}

/// Whether the lexemes from `at` are a half hour before the hour they
/// name: Dutch `half vier`, `half 4`. A `half` before any other word or
/// number is not (`half werk`, `half 2026`, `half 4pm`).
fn is_half_hour(c: &Ctx<'_>, at: usize, joiners: &Joiners<'_>) -> bool {
    let hour = at + 1;
    if hour >= c.lexed.len() || !joiners.half.contains(&c.word(at)) {
        return false;
    }
    if c.lexeme(hour).kind == Kind::Numeral {
        return !glued_to_next(c, hour) && up_to(c.word(hour), MAX_HALF_HOUR);
    }
    joiners.names_hour(c, hour)
}

/// Whether the lexemes from `at`, after `at` or `om`, start a clock: an
/// hour as a number or a word, `noon` or `midnight`. A number or a word
/// that is no hour does not (`at 99`, `at twenty`, `om dertien`).
fn starts_clock_after_at(c: &Ctx<'_>, at: usize, joiners: &Joiners<'_>) -> bool {
    if at >= c.lexed.len() {
        return false;
    }
    let hour = c.lexeme(at).kind == Kind::Numeral && hour_figure(c.word(at), MAX_HOUR);
    hour || is_noon(c, at) || joiners.names_hour(c, at)
}

/// The document builder of the rules [`through_period`] reads in a query:
/// the document grammar keeps the Recognizers-Text reading, which has no
/// bound there.
pub(in crate::lang) fn b_query_only(_: &[Value], _: &Ctx<'_>) -> Option<Value> {
    None
}
