//! The words between a numbered day and the week, month or year that the
//! day is counted in: `3 de la muy próxima semana`, `3 del ya pasado año`,
//! `3 de esta misma semana`, `3 del recién pasado mes`.

use crate::engine::{Ctx, Grammar, Kind};

/// The periods a numbered day is counted in.
const UNITS: &[&str] = &["semana", "año", "mes"];

/// How many words may stand between the `de` and the period.
const REACH: usize = 5;

/// Words that start something else: another link, a clause or a day.
const ENDS: &[&str] = &[
    "de", "del", "y", "e", "o", "u", "ni", "en", "a", "al", "por", "para", "con", "sin", "hasta", "desde", "que",
    "como", "día", "dia", "días", "dias",
];

/// A second article or demonstrative starts a new phrase: `del 3 de la
/// reunión la semana pasada`.
const ARTICLES: &[&str] = &["la", "el", "las", "los", "esta", "este", "esa", "ese", "aquella", "aquel", "un", "una"];

/// Whether a lowercase `word` can describe the period named after it.
/// `first` is the word right after the `de`, where the article stands.
fn describes(word: &str, first: bool) -> bool {
    let named = || {
        let dims = [super::MONTH, super::WEEKDAY];
        super::SPANISH_TIMES.lexicon().lookup(word).iter().any(|e| dims.contains(&e.dim))
    };
    !word.is_empty()
        && word.chars().all(char::is_alphabetic)
        && !ENDS.contains(&word)
        && (first || !ARTICLES.contains(&word))
        && !named()
}

/// The lexeme of the period that the `de` or `del` at lexeme `i` leads to
/// over words that describe it.
pub(super) fn period_after(c: &Ctx<'_>, i: usize) -> Option<usize> {
    if i >= c.lexed.len() || !matches!(c.word(i), "de" | "del") {
        return None;
    }
    for k in i + 1..c.lexed.len().min(i + 2 + REACH) {
        if UNITS.contains(&c.word(k)) {
            return Some(k);
        }
        if c.lexeme(k).kind != Kind::Word || !describes(c.word(k), k == i + 1) {
            return None;
        }
    }
    None
}

/// Whether `word` stands between a numbered day's `de` and the period the
/// day is counted in. `before` and `after` are the text on its two sides.
/// A reader that takes a time phrase out of a longer text keeps such a
/// word, so that the day is read with its period.
pub fn describes_day_period(before: &str, word: &str, after: &str) -> bool {
    let lower = |w: &str| w.to_lowercase();
    let mut back = before.split_whitespace().rev().map(lower);
    let mut words = vec![lower(word)];
    let linked = loop {
        match back.next() {
            Some(w) if matches!(w.as_str(), "de" | "del") => break true,
            Some(w) if words.len() <= REACH => words.push(w),
            _ => break false,
        }
    };
    // The day and the clock before it: `9 del 3`, `18 horas del tres`,
    // `9 de la mañana del 1º`.
    let day = back.next().is_some_and(|w| names_number(&w));
    let clock =
        back.next().as_deref() == Some("del") && back.next().is_some_and(|w| names_number(&w) || says_clock(&w));
    if !linked || !day || !clock {
        return false;
    }
    words.reverse();
    let mut forth = after.split_whitespace().map(lower);
    let unit = loop {
        match forth.next() {
            Some(w) if UNITS.contains(&w.trim_end_matches(|c: char| !c.is_alphanumeric())) => {
                break Some(w.trim_end_matches(|c: char| !c.is_alphanumeric()).to_string());
            }
            Some(w) if words.len() < REACH => words.push(w),
            _ => break None,
        }
    };
    // `de este mismo año` is the year of the day itself, and the figures
    // of `del mismo año 2025` name the year.
    let figures = forth.next().is_some_and(|w| w.starts_with(|c: char| c.is_ascii_digit()));
    let same = words.iter().any(|w| w.starts_with("mism"));
    unit.is_some_and(|unit| !(words[0] == "este" && unit == "año") && !(same && figures))
        && words.iter().enumerate().all(|(k, w)| describes(w, k == 0))
}

/// A figure, an ordinal in figures or a spelled number: `3`, `1º`, `tres`.
fn names_number(word: &str) -> bool {
    word.starts_with(|c: char| c.is_ascii_digit()) && word.chars().all(|c| c.is_alphanumeric() || c == ':')
        || super::SPANISH_TIMES.lexicon().lookup(word).iter().any(|e| e.dim.0 < super::NUMBER_DIMS)
}

/// A word that ends a clock: its unit or its part of the day.
fn says_clock(word: &str) -> bool {
    matches!(word, "hora" | "horas" | "hs" | "hrs" | "h" | "mañana" | "tarde" | "noche" | "madrugada" | "punto")
}
