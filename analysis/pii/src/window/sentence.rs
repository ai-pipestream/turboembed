//! The words of a number's sentence, for the rules of the second pass: the
//! numbers a register gives a person ([`super::named`]) and phones of eight
//! and nine digits. [`super::near`] is the search of the first pass. This one
//! knows numbers in groups and dates between a label and its number.

use super::near::{AFTER, MAX_BETWEEN, NUMBER_DIGITS, has_digits};
use super::{words_after, words_before};
use crate::text::whitespace;

/// Where `word`, a slice of `text`, starts.
pub(super) fn offset(text: &str, word: &str) -> usize {
    word.as_ptr() as usize - text.as_ptr() as usize
}

/// Whether word `i` is a number or a group of one, where the search for a
/// label stops: four digits or more in all its groups (`08-555 01 23`), but no
/// date and no hours.
fn is_number(text: &str, words: &[&str], i: usize) -> bool {
    if !has_digits(words[i], 1) || dotted_date(words[i]) {
        return false;
    }
    let joined = |pair: &&[&str]| one_number(text, pair[0], pair[1]);
    let from = i - words[..=i].windows(2).rev().take_while(joined).count();
    let to = i + words[i..].windows(2).take_while(joined).count();
    let run = &words[from..=to];
    let dated = usize::from(run.len() >= 3 && like_a_date(&run[..3])) * 3;
    match run[dated..] {
        [a, b] if a.len() <= 2 && b.len() <= 2 => false,
        [word] => has_digits(word, NUMBER_DIGITS),
        ref groups => groups.iter().map(|w| w.len()).sum::<usize>() >= NUMBER_DIGITS,
    }
}

/// Whether three groups are a day, a month and a year in some order: `05`,
/// `12`, `64`.
fn like_a_date(groups: &[&str]) -> bool {
    let &[a, b, c] = groups else { return false };
    let two = |w: &str, most: u8| w.len() <= 2 && w.parse::<u8>().is_ok_and(|n| (1..=most).contains(&n));
    let year = |w: &str| w.len() == 2 || w.len() == 4 && (w.starts_with("19") || w.starts_with("20"));
    let days = |a: &str, b: &str| (two(a, 31) && two(b, 12)) || (two(a, 12) && two(b, 31));
    (days(a, b) && year(c)) || (year(a) && days(b, c))
}

/// Whether `word` is a date with full stops, which part no words: `05.12.64`.
fn dotted_date(word: &str) -> bool {
    word.len() <= "05.12.2064".len() && like_a_date(&word.split('.').collect::<Vec<_>>())
}

/// Whether a date in digits starts at `at`: `05/12/24`, `2024-12-05`,
/// `05.12.24`.
pub(crate) fn starts_a_date(text: &str, at: usize) -> bool {
    let words = words_after(&text[at..], 3);
    if words.first().is_some_and(|w| offset(text, w) == at && dotted_date(w)) {
        return true;
    }
    let parted = |pair: &[&str]| matches!(gap(text, pair[0], pair[1]), "/" | "-");
    words.len() == 3
        && offset(text, words[0]) == at
        && words.windows(2).all(parted)
        && words.iter().all(|w| w.bytes().all(|c| c.is_ascii_digit()))
        && like_a_date(&words)
}

/// The text between two words of `text`.
fn gap<'t>(text: &'t str, a: &str, b: &str) -> &'t str {
    &text[offset(text, a) + a.len()..offset(text, b)]
}

/// Whether two words, one right after the other, are groups of one number.
fn one_number(text: &str, a: &str, b: &str) -> bool {
    let group = |w: &str| w.bytes().all(|c| c.is_ascii_digit());
    group(a) && group(b) && matches!(gap(text, a, b), " " | "-" | "/" | ") " | "\u{a0}")
}

/// Whether the text between `word` and what follows it ends a sentence. A
/// dot after three letters or fewer, or after `nr`, is an abbreviation (`no.`,
/// `Telefonnr.`), and a `;` with no space after it parts the cells of a table.
fn ends_sentence(word: &str, gap: &str) -> bool {
    // `Tlf.nr. 22 55 01 23`, `Personnr. 811228-9874`.
    let short = word.get(word.len().saturating_sub(2)..).is_some_and(|w| w.eq_ignore_ascii_case("nr"));
    let mut lines = 0;
    gap.char_indices().any(|(at, c)| {
        let next = gap[at + c.len_utf8()..].chars().next();
        lines += usize::from(c == '\n');
        lines > 1
            || match c {
                ';' => next.is_some_and(whitespace),
                '!' | '?' => next.is_none_or(whitespace),
                '.' => next.is_none_or(whitespace) && word.chars().nth(3).is_some() && !short,
                _ => false,
            }
    })
}

/// Whether five digits in a row come first, past blanks and signs: the word
/// they are in is a number for [`is_number`], whatever is around them. In a
/// table that takes no search.
fn number_first(mut bytes: impl Iterator<Item = u8>) -> bool {
    let sign = |b: &u8| b.is_ascii_whitespace() || b.is_ascii_punctuation();
    let first = bytes.find(|b| !sign(b));
    first.is_some_and(|b| b.is_ascii_digit()) && bytes.take(4).filter(u8::is_ascii_digit).count() == 4
}

/// The words before `start` in its sentence, back to another number, in
/// text order. A word that only a full stop parts from the number is the
/// last one read.
pub(super) fn words_in_front(text: &str, start: usize, limit: usize) -> Vec<&str> {
    if number_first(text[..start].bytes().rev()) {
        return Vec::new();
    }
    let mut words = words_before(&text[..start], limit);
    let mut next = start;
    let mut from = words.len();
    for (i, word) in words.iter().enumerate().rev() {
        let end = offset(text, word) + word.len();
        let ends = ends_sentence(word, &text[end..next]);
        if is_number(text, &words, i) || (ends && next != start) {
            break;
        }
        from = i;
        if ends {
            break;
        }
        next = offset(text, word);
    }
    words.split_off(from)
}

/// The words after `end` in its sentence, up to another number.
pub(super) fn words_behind(text: &str, end: usize, limit: usize) -> Vec<&str> {
    if number_first(text[end..].bytes()) {
        return Vec::new();
    }
    let mut words = words_after(&text[end..], limit);
    let mut at = end;
    let mut last = "number";
    let keep = words.iter().enumerate().take_while(|&(i, word)| {
        let start = offset(text, word);
        let more = !is_number(text, &words, i) && !ends_sentence(last, &text[at..start]);
        (at, last) = (start + word.len(), word);
        more
    });
    let keep = keep.count();
    words.truncate(keep);
    words
}

/// Whether a label that ends at `end` belongs to a number after it
/// (`PESEL is ...`), not to the one before. One that closes a parenthesis
/// does not, nor one with another label, which `named` knows, before that
/// number: `811228-9874 (personnummer), tel. 08-555 01 23`.
pub(super) fn labels_the_next(text: &str, end: usize, named: impl Fn(&[&str], usize) -> bool) -> bool {
    let words = words_after(&text[end..], AFTER);
    let next = (0..words.len()).find(|&i| is_number(text, &words, i) || named(&words, i));
    !text[end..].starts_with(')') && next.is_some_and(|i| is_number(text, &words, i))
}

/// Whether the label `word` may belong to a number right before it, not to one
/// after it: `123456789 (passport), 44051401359`, `123456789 is my passport,
/// 44051401359` or the last cell of a line (`4111 1111 1111 1111<TAB>card`).
pub(super) fn labels_the_last(text: &str, word: &str) -> bool {
    /// Characters beside the word in a label of several (`(NHS number)`).
    const LONGEST: usize = 40;
    let part = |c: &char| c.is_alphabetic() || matches!(c, ' ' | '.' | '-' | '\'' | '\u{2019}');
    let length = |chars: &mut dyn Iterator<Item = char>| -> usize {
        chars.take(LONGEST).take_while(part).map(char::len_utf8).sum()
    };
    let from = offset(text, word);
    let head = &text[..from];
    let head = &head[..head.len() - length(&mut head.chars().rev())];
    // `131052-308T` and `12345678Z` end with a letter.
    let number = head.trim_end_matches(['(', ' ', '\t']).bytes().rev().take(2);
    if !number.take_while(u8::is_ascii_alphanumeric).any(|c| c.is_ascii_digit()) {
        return false;
    }
    let tail = &text[from + word.len()..];
    let (rest, next) = tail.split_at(length(&mut tail.chars()));
    if head.ends_with('(') {
        return next.starts_with(')');
    }
    next.starts_with([',', ';', '/', '|', '\t', '\n', '\r']) || rest.trim_end().ends_with(['-', '.'])
}

/// The word right before the number at `start` and where it starts, past
/// words that `between` knows (`nummer er`), as [`super::word_in_front`] finds it. A no-break
/// space may part them too, and `nr.` ends no sentence.
pub(crate) fn word_right_before(text: &str, start: usize, between: impl Fn(&str) -> bool) -> Option<(&str, usize)> {
    let joins = |c: char| {
        whitespace(c) || matches!(c, ':' | '#' | '=' | '(' | '.' | '\u{b0}' | '\u{ba}' | '\u{a0}' | '\u{202f}')
    };
    // A comma or a slash there takes no search.
    if text[..start].ends_with(|c: char| c.is_ascii_punctuation() && !joins(c)) {
        return None;
    }
    let words = words_before(&text[..start], 1 + MAX_BETWEEN);
    let mut next = start;
    for word in words.iter().rev() {
        let from = offset(text, word);
        let gap = &text[from + word.len()..next];
        if !gap.chars().all(joins) || ends_sentence(word, gap) {
            return None;
        }
        if !between(word) {
            return Some((word, from));
        }
        next = from;
    }
    None
}
