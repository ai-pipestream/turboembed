//! The name of an organisation or a person that a place's name is a part of,
//! from its first word to its last (`Glasgow School of Art`, `University of
//! Leeds`, `Lord Halifax`): a second reading of the same words, reported
//! beside the place.
//!
//! This is no finder of organisations and people. It starts at the name of
//! a place and reads the words beside it that made the rules doubt it, so an
//! organisation or a person without a place in the name is not seen.

use turbo_analysis::Span;

use super::around::{Word, has, is_apostrophe, is_one_space, next_word, next_word_or_part, word_before};
use super::organisation::{ends_organisation, is_head, next_in_name};
use super::person::{STARTERS, is_first_name, person_start, title_before};

/// The words that an organisation's name goes on with after the one that
/// ends it most often (`Oxford University Press`, `Dover Area School
/// District`, `New York Times Magazine`), in lower case.
const GOES_ON: [&str; 40] = [
    "agency",
    "association",
    "bank",
    "board",
    "bureau",
    "center",
    "centre",
    "club",
    "commission",
    "committee",
    "council",
    "department",
    "district",
    "division",
    "entertainment",
    "faculty",
    "foundation",
    "fund",
    "group",
    "holdings",
    "hospital",
    "international",
    "library",
    "magazine",
    "museum",
    "network",
    "news",
    "press",
    "review",
    "school",
    "service",
    "services",
    "society",
    "studios",
    "syndicate",
    "system",
    "systems",
    "team",
    "trust",
    "union",
];

/// The words before `of` that start the name of an organisation and end it
/// with a place (`University of Leeds`, `Bank of New York`).
const BEFORE_OF: [&str; 15] = [
    "academy",
    "archdiocese",
    "authority",
    "bank",
    "club",
    "clubs",
    "college",
    "diocese",
    "institute",
    "league",
    "museum",
    "orchestra",
    "polytechnic",
    "school",
    "university",
];

/// The organisation that the place at `name` starts, or that ends with the
/// place after `of`.
///
/// The name goes on a few times at most, so a line of thousands of such
/// names takes no more time a name than a short one.
pub(super) fn organisation_around(text: &str, name: Span) -> Option<Span> {
    /// How often the name goes on ([`goes_on`]) at most.
    const MAX_STEPS: usize = 4;
    let (before, after) = (&text[..name.start as usize], &text[name.end as usize..]);
    let caseless = text[name.range()].starts_with(char::is_lowercase);
    let mut last = ends_organisation(before, after, caseless);
    let start = start_before_of(before, caseless);
    if last.is_none() && start.is_none() {
        return None;
    }
    for _ in 0..MAX_STEPS {
        if last.is_some_and(|w| is_possessive(after, &w)) {
            break;
        }
        let Some(word) = goes_on(before, last.map_or(after, |w| w.after), caseless) else { break };
        last = Some(word);
    }
    let end = last.map_or(0, |w| end_of(after, &w));
    Some(Span::new(start.map_or(name.start, |s| s as u32), name.end + end as u32))
}

/// The person whose name the place at `name` is a part of: from the first
/// of the titles and first names before it, and to the family name when the
/// place is a first name after a title (`President George Bush`).
pub(super) fn person_around(text: &str, name: Span) -> Span {
    let (before, after) = (&text[..name.start as usize], &text[name.end as usize..]);
    let written = &text[name.range()];
    let end = if is_first_name(written) && title_before(before, written) { family_name_after(after) } else { 0 };
    Span::new(person_start(before) as u32, name.end + end as u32)
}

/// The next word, or the last of the next words, that an organisation's name
/// goes on with: one of [`GOES_ON`] or another that ends one, the second
/// part of `Journal-Sentinel`, or `of` and at most two words with a capital
/// (`School of Economics`).
fn goes_on<'t>(before: &str, after: &'t str, caseless: bool) -> Option<Word<'t>> {
    let is_capital = |w: &Word| w.text.starts_with(char::is_uppercase);
    if after.starts_with('-') {
        return next_word_or_part(after).filter(is_capital);
    }
    let word = next_in_name(before, after)?;
    if (has(&GOES_ON, word.text) || is_head(word.text)) && (caseless || is_capital(&word)) {
        return Some(word);
    }
    if word.text != "of" {
        return None;
    }
    let first = next_in_name(before, word.after).filter(is_capital)?;
    if is_possessive(after, &first) {
        return Some(first);
    }
    Some(next_in_name(before, first.after).filter(is_capital).unwrap_or(first))
}

/// Where the organisation's name starts whose last words are `of` and the
/// place after `before`: at one of [`BEFORE_OF`], or at the words with a
/// capital before it (`Federal Reserve Bank of New York`, `Boys & Girls
/// Clubs of Indianapolis`).
fn start_before_of(before: &str, caseless: bool) -> Option<usize> {
    /// The most words before one of [`BEFORE_OF`].
    const MAX_WORDS: usize = 2;
    let before_word = |text: &str, word: &str| text.trim_end().len() - word.len();
    let of = word_before(before).filter(|w| w.eq_ignore_ascii_case("of"))?;
    let rest = &before[..before_word(before, of)];
    let is_capital = |w: &&str| w.starts_with(char::is_uppercase);
    let word = word_before(rest).filter(|w| has(&BEFORE_OF, w) && (caseless || is_capital(w)))?;
    let mut start = before_word(rest, word);
    for _ in 0..MAX_WORDS {
        let rest = &before[..start];
        let rest = rest.strip_suffix("& ").unwrap_or(rest);
        let Some(word) = word_before(rest).filter(|w| is_capital(w) && !has(&STARTERS, w)) else { break };
        if !is_one_space(&rest[rest.trim_end().len()..]) {
            break;
        }
        start = before_word(rest, word);
    }
    Some(start)
}

/// How many bytes of `after`, the text after a first name, a family name
/// takes, with an initial before it or without (`George E. Pataki`).
fn family_name_after(after: &str) -> usize {
    let word = |text: &'_ str| -> Option<(usize, usize)> {
        let w = next_word(text).filter(|w| w.text.starts_with(char::is_uppercase))?;
        let gap = text.len() - text.trim_start().len();
        is_one_space(&text[..gap]).then(|| (end_of(text, &w), w.text.chars().count()))
    };
    let Some((end, letters)) = word(after) else { return 0 };
    if letters > 1 {
        return end;
    }
    let Some(rest) = after[end..].strip_prefix('.') else { return 0 };
    word(rest).map_or(0, |(family, _)| end + 1 + family)
}

/// The end of `word` in `text`, which it was read out of, without a
/// closing quotation mark or a possessive (`Arts'`, `Art's`).
fn end_of(text: &str, word: &Word) -> usize {
    let read = text[..text.len() - word.after.len()].trim_end_matches(is_apostrophe);
    let word = read.strip_suffix(['s', 'S']).filter(|w| w.ends_with(is_apostrophe)).unwrap_or(read);
    word.trim_end_matches(is_apostrophe).len()
}

/// Whether a possessive or a closing quotation mark ends `word`, which no
/// name goes on after.
fn is_possessive(text: &str, word: &Word) -> bool {
    end_of(text, word) + word.after.len() < text.len()
}
