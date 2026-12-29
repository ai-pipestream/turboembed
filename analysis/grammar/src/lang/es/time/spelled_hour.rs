//! A clock hour said in words: `a las tres`, `a las quince de la tarde`.
//! A number above twelve is far more often a count than an hour, so it is
//! read as one only where the words around it say so.

use crate::engine::{Ctx, Grammar, Kind};
use crate::lang::en::time::clock as en;
use crate::time::spec::Shown;
use crate::value::Value;

use super::super::unit::is_amount_unit_word;
use super::super::{ORD_WORD, REL_WORD, SCALE, TEEN};
use super::clock::half_past_cue;
use super::{SPANISH_TIMES, UNIT, after_article};

/// A spelled hour: `a las quince` is 15:00, the reading the digit path
/// gives `a las 15`. Hours 1 to 12 keep their open meridiem through the
/// English builder; hours 13 to 24 take the 24-hour reading
/// (`Meridiem::Day`, hour 24 as midnight, like the digit `24`), so a
/// spelled hour composes with a part of the day exactly as its digit does.
/// A number above twelve is far more often a count (`las veinte
/// victorias`, `quince y treinta años`), so it is an hour only where the
/// words around it say so. A larger count is no hour and stays refused.
pub(super) fn b_bare_word(v: &[Value], c: &Ctx<'_>) -> Option<Value> {
    let n = v[0].num()?;
    (n.has(crate::value::flag::SPELLED) && !n.has(crate::value::flag::DIGITS)).then_some(())?;
    let h = n.value.to_i64()?;
    if h <= 12 {
        return en::b_bare_word(v, c);
    }
    if follows_a_join(c) || !said_as_clock(c) || (h == 20 && counts_with_unit(c)) {
        return None;
    }
    en::hm(c, h, 0, 0, Shown::Hour)
}

/// Whether the number at `c.start` follows `y` or `menos`, and so is the
/// minutes of an hour or a count, never an hour of its own: `tres y
/// veinte en punto`, `cuatro menos veinte por la tarde`. Only after
/// `entre` are the two numbers the bounds of a range (`entre quince y
/// veinte de la tarde`).
fn follows_a_join(c: &Ctx<'_>) -> bool {
    let Some(join) = c.start.checked_sub(1) else { return false };
    matches!(c.word(join), "y" | "menos") && !(join >= 2 && c.word(join) == "y" && c.word(join - 2) == "entre")
}

/// Lexeme `i` in lowercase, or nothing past the end of the text.
fn word_at<'a>(c: &Ctx<'a>, i: usize) -> &'a str {
    if i < c.lexed.len() { c.word(i) } else { "" }
}

/// Whether the words around the spelled hour above twelve at `c.start`
/// say that it is a clock: a part of the day, `y media`, `y cuarto`,
/// `menos cuarto` or `en punto` after it, or a clock cue and the article
/// before it (`a las quince`, `desde las quince`, `antes de las quince`,
/// `entre las catorce y las quince`).
fn said_as_clock(c: &Ctx<'_>) -> bool {
    let after = match word_at(c, c.end) {
        "y" => matches!(word_at(c, c.end + 1), "media" | "cuarto") || minutes_in_a_part(c, c.end + 1),
        "menos" => word_at(c, c.end + 1) == "cuarto",
        "en" if word_at(c, c.end + 1) == "punto" => true,
        // The first hour of a range whose second is in a part of the
        // day: `de quince a veinte de la tarde`.
        "a" | "hasta" if minutes_in_a_part(c, c.end + 1) || (after_article(c) && second_bound(c, c.end)) => true,
        _ => part_at(c, c.end),
    };
    after || (c.start >= 2 && after_article(c) && clock_cue(c, c.start - 2) && !counts_what_follows(c))
}

/// Whether the `a` or `hasta` at `to` joins the hour before it to a second
/// hour with its own article, which counts nothing: `las quince a las
/// veinte`. A query window shows `de las quince a las veinte` without
/// its `de`, and the range is one all the same.
fn second_bound(c: &Ctx<'_>, to: usize) -> bool {
    let hour = to + 2;
    matches!(word_at(c, to + 1), "la" | "las")
        && hour < c.lexed.len()
        && (c.lexeme(hour).kind == Kind::Numeral || super::counted_number(c, hour))
        && !(counted_word(c, hour + 1)
            || super::counted_noun_at(c, hour, hour + 1)
            || (hour + 1 < c.lexed.len() && super::percent_at(c, hour + 1)))
}

/// Whether the spelled hour above twelve at `c.start`, after its cue and
/// article, counts the word after it: `hasta las catorce semanas de
/// gestación` is a length and `antes de las quince primeras jornadas` a
/// count. In a range the word after the second number counts the first
/// too (`entre las quince y las veinte semanas`). A noun that `las`
/// counts (`las quince páginas`) never reaches this rule: `starts_count`
/// refuses it for every bare hour.
fn counts_what_follows(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    let bound = next + 2;
    counted_word(c, next)
        || (matches!(c.word(next), "y" | "a" | "hasta")
            && matches!(word_at(c, next + 1), "la" | "las")
            && bound < c.lexed.len()
            && super::counted_number(c, bound)
            && counted_word(c, bound + 1))
}

/// Whether lexeme `i` is a number above twelve in words that counts the
/// word after it, and so makes a count of the number before it in a range
/// too: `entre las doce y las veinte semanas`.
pub(super) fn counts_above_twelve(c: &Ctx<'_>, i: usize) -> bool {
    let above = |word| SPANISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim == TEEN && e.value > 12);
    above(c.word(i)) && counted_word(c, i + 1)
}

/// Whether lexeme `i` is a word a number counts or one that stands before
/// such a word: a unit of time other than the hour (`semanas`, `días`),
/// `primeras`, `últimas`, `siguientes` or `próximas` (in the singular they
/// count nothing: `hasta las quince próximo lunes`), a plural part of the
/// day (`tardes`), or one of the adjectives that come between a number and
/// its noun (`las veinte mejores universidades`). `mil` and `millones`
/// make the number a larger one (`hasta las veinte mil personas`), and a
/// measure that agrees with `las` makes it an amount (`hasta las veinte
/// toneladas`). `a las quince horas` is a clock, as `a las 15 horas` is,
/// unless the words after `horas` count them (`antes de las veinticuatro
/// horas de vida`).
pub(super) fn counted_word(c: &Ctx<'_>, i: usize) -> bool {
    let word = word_at(c, i);
    let before_a_noun = matches!(
        word,
        "mejores" | "peores" | "mayores" | "menores" | "principales" | "grandes" | "nuevas" | "otras" | "restantes"
    );
    before_a_noun || word == "ultimas" || bare_count(c, i) || (hour_word(word) && super::counted_after(c, i))
}

fn hour_word(word: &str) -> bool {
    matches!(word, "hora" | "horas" | "hra" | "hras" | "hr" | "hrs" | "hs")
}

/// Counts shared by digits and words. The hour rules need the whole
/// phrase to decide "las 8 horas de Madrid" or a range ending in hours.
/// "Ultimas" can be a verb in "a las tres ultimas tareas". For an
/// adjective such as "mejores", the noun after it decides the reading.
pub(super) fn bare_count(c: &Ctx<'_>, i: usize) -> bool {
    let word = word_at(c, i);
    if hour_word(word) || word == "ultimas" {
        return false;
    }
    matches!(word, "mañanas" | "mananas" | "tardes" | "madrugadas")
        || (word.ends_with("as") && is_amount_unit_word(word))
        || SPANISH_TIMES.lexicon().lookup(word).iter().any(|e| match e.dim {
            UNIT | SCALE => true,
            ORD_WORD | REL_WORD => word.ends_with('s'),
            _ => false,
        })
}

/// Whether the word at `cue`, before the article of the spelled hour at
/// `c.start`, is a clock cue. `entre` is one only with its partner after
/// the hour, as `entre las quince primeras` counts.
fn clock_cue(c: &Ctx<'_>, cue: usize) -> bool {
    let article = |i: usize| matches!(word_at(c, i), "la" | "las");
    match c.word(cue) {
        "entre" => (c.end..c.end + 5).any(|i| word_at(c, i) == "y" && article(i + 1)),
        "y" => second_hour(c, cue),
        "que" | "como" => false,
        _ => half_past_cue(c, cue),
    }
}

/// Whether the `y` at `and` joins the hour after it to an hour before it:
/// `entre las catorce y las quince`, `a las catorce y las quince`. The
/// words between that first hour's article and `y` are all its own, so
/// `entre la gente y las quince capitales` counts.
fn second_hour(c: &Ctx<'_>, and: usize) -> bool {
    let own = |i: usize| {
        c.lexeme(i).kind == Kind::Numeral
            || super::counted_number(c, i)
            || matches!(c.word(i), "y" | "media" | "cuarto" | "menos")
    };
    let Some(article) = (and.saturating_sub(5)..and).rev().find(|&i| matches!(c.word(i), "la" | "las")) else {
        return false;
    };
    article >= 1
        && article + 1 < and
        && (article + 1..and).all(own)
        && matches!(c.word(article - 1), "entre" | "a" | "de" | "desde" | "hasta")
}

/// Whether a part of the day starts at lexeme `at`, in the ways `OF_PART`
/// and `PARTD` say one after a clock: `de la tarde`, `de noche`, `a la
/// tarde`, `por la tarde`, `en la tarde`.
fn part_at(c: &Ctx<'_>, at: usize) -> bool {
    let part = |i: usize| matches!(word_at(c, i), "mañana" | "manana" | "tarde" | "noche" | "madrugada");
    match word_at(c, at) {
        "de" => part(at + 1) || (word_at(c, at + 1) == "la" && part(at + 2)),
        "a" | "por" | "en" => word_at(c, at + 1) == "la" && part(at + 2),
        _ => false,
    }
}

/// Whether minutes in words at `minutes` end before a part of the day:
/// `quince y treinta de la tarde`, `quince y treinta y cinco de la tarde`.
fn minutes_in_a_part(c: &Ctx<'_>, minutes: usize) -> bool {
    let number = |i: usize| i < c.lexed.len() && super::counted_number(c, i);
    number(minutes)
        && (part_at(c, minutes + 1)
            || (word_at(c, minutes + 1) == "y" && number(minutes + 2) && part_at(c, minutes + 3)))
}

/// Whether the spelled `veinte` at `c.start` heads a counted amount:
/// `veinte y cinco minutos` is the separated spelling of twenty-five
/// minutes, so the hour is no clock. No other hour above twelve joins a
/// count this way: `a las quince y veinte minutos` keeps its hour, as the
/// digit path does.
fn counts_with_unit(c: &Ctx<'_>) -> bool {
    let Some(next) = c.after() else { return false };
    if c.word(next) != "y" || next + 2 >= c.lexed.len() || !super::counted_number(c, next + 1) {
        return false;
    }
    matches!(c.word(next + 2), "hora" | "horas" | "h" | "minuto" | "minutos" | "min" | "m")
}
