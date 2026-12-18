//! The words before a bare `day` that keep `day before <date>`, `day after
//! <date>` and `day after tomorrow` from reading one day: a word that
//! counts or picks the day (`any day before christmas` is any day until
//! then) and, before `day before <date>` or `day after <date>`, a holiday
//! name that `day` ends (`labor day before july 4` is labor day, not july
//! 3).

use crate::engine::{Ctx, Grammar, Kind};
use crate::lang::en::{ENGLISH, ORD_SCALE, ORD_SUFFIX, ORD_TENS, ORD_WORD, TENS};

use super::{ENGLISH_TIMES, HOLIDAY, MONTH};

/// Words before a bare `day` that count it or pick one of many: `every
/// day before christmas` is each day until then, and `the last day before
/// christmas` or `3 day before` is no day right next to the date. The query
/// window takes them before `day before` and `day after` for that reason.
pub const PICKS_DAY: &[&str] = &[
    "every", "each", "all", "per", "a", "an", "one", "that", "this", "same", "any", "full", "whole", "entire", "more",
    "last", "first", "next", "previous", "final", "other", "another", "business", "work", "working", "school",
    "single", "no", "some", "which", "what",
];

/// Words that a holiday name puts before `day` (`labor day`, `earth day`),
/// besides a holiday's own name (`christmas day`), as the holiday rules
/// spell them out.
const HOLIDAY_HEADS: &[&str] =
    &["labor", "labour", "memorial", "veterans", "independence", "earth", "freedom", "jubilee"];

/// Whether `word` before a bare `day` counts or picks it: a word of
/// [`PICKS_DAY`], `alternate` (`every alternate day`, as `every other
/// day`) or a spelled ordinal (`second day`, `twenty-first day`).
pub fn picks_day(word: &str) -> bool {
    PICKS_DAY.contains(&word)
        || word == "alternate"
        || ENGLISH.lexicon().lookup(word).iter().any(|e| matches!(e.dim, ORD_WORD | ORD_TENS | ORD_SCALE))
}

/// A separator that joins the word before `day` to it, as in a compared
/// head: `Some(true)` for a dash (`any-day`, also with an en or em dash), which after
/// a day of the month is a range's instead, and `Some(false)` for an
/// invisible joiner (a soft hyphen, a zero-width space or joiner).
fn joins_day(sep: char) -> Option<bool> {
    match sep {
        '-' | '\u{2010}'..='\u{2014}' => Some(true),
        '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}' => Some(false),
        _ => None,
    }
}

/// Whether a word before the match counts or picks its `day`: a word of
/// [`picks_day`], a numeral (`3 day before`) or a glued ordinal suffix
/// (`2nd day before`). A dash or an invisible joiner between the word and
/// `day` joins them (`any-day after tomorrow`), as in a compared head. A
/// dash after a day of the month is a range's instead (`december 10 - day
/// before christmas`, `december tenth-day before christmas`): past one a
/// numeral picks nothing, and an ordinal picks only when the dash is closed
/// on both sides and no month stands before the ordinal (`december
/// twenty-first-day before christmas` is a range too).
pub(super) fn day_is_picked(c: &Ctx<'_>) -> bool {
    word_takes_day(c, false)
}

/// Whether a word before a bare `day before <date>` or `day after <date>`
/// takes its `day`: it picks the day as for [`day_is_picked`], also one word
/// further back (`a rainy day`, `the second rainy day`, and joined to that
/// word as to `day`: `any-rainy day`), or `day` ends a holiday name with it
/// (`labor day`, `mother's day`, `new year's day`).
pub(super) fn day_is_taken(c: &Ctx<'_>) -> bool {
    word_takes_day(c, true)
}

fn word_takes_day(c: &Ctx<'_>, bare: bool) -> bool {
    let Some(mut p) = c.before() else { return false };
    let (mut dashed, mut closed) = (false, true);
    while let Some(dash) = c.punct(p).and_then(joins_day) {
        if dash {
            dashed = true;
            closed &= c.lexeme(p).glued && c.lexeme(p + 1).glued;
        }
        let Some(q) = p.checked_sub(1) else { return false };
        p = q;
    }
    let (lexeme, known) =
        (c.lexeme(p), |i: usize, dim| ENGLISH.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == dim));
    let suffix = lexeme.glued && known(p, ORD_SUFFIX);
    let ordinal = suffix || [ORD_WORD, ORD_TENS, ORD_SCALE].into_iter().any(|dim| known(p, dim));
    if lexeme.kind == Kind::Numeral || ordinal {
        let mut m = p.checked_sub(1 + usize::from(suffix));
        while let Some(i) = m.filter(|&i| c.is_punct(i, '-') || known(i, TENS)) {
            m = i.checked_sub(1);
        }
        let of_month = m.is_some_and(|i| ENGLISH_TIMES.lexicon().lookup(c.word(i)).iter().any(|e| e.dim == MONTH));
        return !dashed || (ordinal && closed && !of_month);
    }
    let counts = |q: usize| {
        let l = c.lexeme(q);
        l.kind == Kind::Numeral || l.glued && known(q, ORD_SUFFIX) || picks_day(c.word(q))
    };
    // One word further back, past a dash or an invisible joiner as before
    // `day` (`any-rainy day`, `2nd - rainy day`).
    let mut back = p.checked_sub(1);
    while let Some(q) = back.filter(|&q| c.punct(q).and_then(joins_day).is_some()) {
        back = q.checked_sub(1);
    }
    picks_day(c.word(p)) || bare && (ends_holiday_name(c, p) || lexeme.kind == Kind::Word && back.is_some_and(counts))
}

/// Whether `day` after lexeme `p` ends a holiday name: a holiday's own name
/// (`christmas day`, `thanksgiving day`), a word of [`HOLIDAY_HEADS`],
/// `new year` or `new years`, a possessive (`mother's day`, `new year's
/// day`) or `international workers day`, with or without the apostrophe.
fn ends_holiday_name(c: &Ctx<'_>, p: usize) -> bool {
    let back = |n: usize| p.checked_sub(n).map_or("", |i| c.word(i));
    let apostrophe = |w: &str| matches!(w, "'" | "\u{2019}");
    match c.word(p) {
        "year" | "years" => back(1) == "new",
        "s" if apostrophe(back(1)) => {
            matches!(back(2), "patrick" | "valentine" | "mother" | "father") || back(2) == "year" && back(3) == "new"
        }
        "workers" => back(1) == "international",
        w if apostrophe(w) => back(1) == "workers" && back(2) == "international",
        w => HOLIDAY_HEADS.contains(&w) || ENGLISH_TIMES.lexicon().lookup(w).iter().any(|e| e.dim == HOLIDAY),
    }
}
