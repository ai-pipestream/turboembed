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
    if i + 1 >= c.lexed.len() || !matches!(c.word(i), "de" | "del") || COUNTS.contains(&c.word(i + 1)) {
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

/// The month, counted from the current one, that the `de` or `del` at
/// lexeme `i` leads to over words that describe it: `del muy próximo mes`
/// and `de este próximo mes` are 1, `del ya pasado mes` and `del largo mes
/// pasado` are -1 and `de este mismo mes` is 0. The day before it is a day
/// of that month, as before the plain `del próximo mes`.
pub(super) fn described_month(c: &Ctx<'_>, i: usize) -> Option<i8> {
    let unit = period_after(c, i).filter(|&k| k > i + 1 && c.word(k) == "mes" && !names_follow(c, k + 1))?;
    let months = |n: &crate::engine::chart::Node| match crate::lang::en::time::date::month_of(c, &n.value)?.1 {
        crate::time::spec::MonthRef::Rel(months) => Some(months),
        crate::time::spec::MonthRef::Abs(_) => None,
    };
    // The longest period that holds the word: `mes pasado`, not its `mes`.
    let holds = |p: usize| c.nodes_at(p, super::PERIOD).filter(move |n| n.end as usize > unit);
    let period = (i + 1..=unit).flat_map(holds).filter(|n| n.end - n.start > 1).max_by_key(|n| n.end - n.start);
    // The plain `del próximo mes` and `de este mes` have their own rules.
    if unit == i + 2 && period.is_none_or(|n| n.start as usize == i + 1) {
        return None;
    }
    // A word that counts the month says which one it is, also after `este`.
    period.and_then(months).or_else(|| (c.word(i + 1) == "este").then_some(0))
}

/// Whether a month's name or a year in figures follows at lexeme `i`,
/// which says which month it is: `mes` before `de mayo`, `de 2025`.
pub(super) fn names_follow(c: &Ctx<'_>, i: usize) -> bool {
    let named = |w: &str| super::SPANISH_TIMES.lexicon().lookup(w).iter().any(|e| e.dim == super::MONTH);
    let year = |w: &str| w.len() == 4 && w.bytes().all(|b| b.is_ascii_digit());
    i + 1 < c.lexed.len() && matches!(c.word(i), "de" | "del") && (named(c.word(i + 1)) || year(c.word(i + 1)))
}

/// The month, and the year in figures if one follows, that the `de` or
/// `del` at lexeme `i` names after words that describe it: `del caluroso
/// mes de agosto`, `del muy lejano mes de mayo de 2025`. The day before it
/// is a day of that month.
pub(super) fn named_month(c: &Ctx<'_>, i: usize) -> Option<(u8, Option<i16>)> {
    let unit = period_after(c, i).filter(|&k| k > i + 1 && c.word(k) == "mes" && k + 2 < c.lexed.len())?;
    // `del mismo mes de mayo` points back at a month said before.
    (c.word(unit + 1) == "de" && !(i + 1..unit).any(|k| c.word(k).starts_with("mism"))).then_some(())?;
    let month = super::SPANISH_TIMES.lexicon().lookup(c.word(unit + 2)).iter().find(|e| e.dim == super::MONTH)?;
    let figures = |k: usize| k < c.lexed.len() && c.word(k).len() == 4;
    let year = (figures(unit + 4) && matches!(c.word(unit + 3), "de" | "del")).then(|| c.word(unit + 4).parse().ok());
    Some((u8::try_from(month.value).ok()?, year.flatten()))
}

/// Whether month `month` of `year`, or of any year, has day `day`.
pub(super) fn month_has(month: u8, day: u8, year: Option<i16>) -> bool {
    let leap = year.is_none_or(|y| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0));
    let days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    (1..=12).contains(&month) && (1..=days[usize::from(month) - 1]).contains(&day)
}

/// Words that count the period or name another one: `de cada mes`, `de
/// otro mes`, `de un mes`. They describe no period that a day is counted in.
const COUNTS: &[&str] = &["cada", "un", "una", "otro", "otra", "algún", "algun", "alguna", "ningún", "ningun"];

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
    let at = words.len();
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
    // of `del mismo año 2025` or the name in `del mismo mes de mayo` say
    // which period it is.
    let figures = forth.next().is_some_and(|w| w == "de" || w.starts_with(|c: char| c.is_ascii_digit()));
    let same = words.iter().any(|w| w.starts_with("mism"));
    let Some(unit) = unit.filter(|unit| !(words[0] == "este" && unit == "año") && !(same && figures)) else {
        return false;
    };
    // A month is read with its day only where the words place it: a word
    // that counts it from now on either side, or its name.
    let fold = |w: &str| w.chars().map(crate::engine::lexer::fold).collect::<String>();
    let entries = |w: &str, dim| super::SPANISH_TIMES.lexicon().lookup(&fold(w)).iter().any(|e| e.dim == dim);
    let rest: Vec<String> = after.split_whitespace().skip(words.len() - at).take(3).map(lower).collect();
    let word = |k: usize| rest.get(k).map_or("", |w| w.trim_end_matches(|c: char| !c.is_alphanumeric()));
    let placed = words.iter().any(|w| entries(w, super::RELW))
        || entries(word(1), super::RELW)
        || word(1) == "que"
        || word(1) == "de" && entries(word(2), super::MONTH);
    (unit != "mes" || placed)
        && !COUNTS.contains(&words[0].as_str())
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
