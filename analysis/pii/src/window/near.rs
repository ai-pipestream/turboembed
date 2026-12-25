//! Labels that belong to a number without standing right in front of it:
//! `The IMEI of the phone is ...`. The words are read outward from the
//! number, nearest first, and never past the end of the sentence or
//! another number, so a label is not taken from its own number.

use turbo_analysis_layers::PiiKind;

use super::{LabelMatch, find_strict_prefix_label, words_after, words_before, words_span};
use crate::text::whitespace;

/// Words before a number that may hold its label.
const BEFORE: usize = 8;
/// Words after a number that may hold its label.
const AFTER: usize = 4;
/// Digits from which a word is a number of its own.
const NUMBER_DIGITS: usize = 4;

/// Words that name a payment card.
const CARD_WORDS: [&str; 13] = [
    "card",
    "credit",
    "debit",
    "amex",
    "express",
    "charge",
    "karte",
    "kreditkarte",
    "carte",
    "tarjeta",
    "carta",
    "cart\u{e3}o",
    "creditcard",
];

fn is_number(word: &str) -> bool {
    word.bytes().filter(u8::is_ascii_digit).count() >= NUMBER_DIGITS
}

/// Whether the text between `word` and what follows it ends a sentence. A
/// dot after three letters or fewer is an abbreviation (`no.`, `Nr.`).
fn ends_sentence(word: &str, gap: &str) -> bool {
    let mut chars = gap.chars().peekable();
    let mut lines = 0;
    while let Some(c) = chars.next() {
        let spaced = chars.peek().is_none_or(|&n| whitespace(n));
        lines += usize::from(c == '\n');
        if lines > 1 || c == ';' || (matches!(c, '!' | '?') && spaced) {
            return true;
        }
        if c == '.' && spaced && word.chars().count() > 3 {
            return true;
        }
    }
    false
}

/// The words before `start` in its sentence, back to another number, in
/// text order. A word that only a full stop parts from the number is the
/// last one read.
pub(crate) fn sentence_before(text: &str, start: usize, limit: usize) -> Vec<&str> {
    let mut words = words_before(&text[..start], limit);
    let offset = |w: &str| w.as_ptr() as usize - text.as_ptr() as usize;
    let mut next = start;
    let mut from = words.len();
    for (i, word) in words.iter().enumerate().rev() {
        let end = offset(word) + word.len();
        let ends = ends_sentence(word, &text[end..next]);
        if is_number(word) || (ends && next != start) {
            break;
        }
        from = i;
        if ends {
            break;
        }
        next = offset(word);
    }
    words.split_off(from)
}

/// The words after `end` in its sentence, up to another number.
fn sentence_after(text: &str, end: usize, limit: usize) -> Vec<&str> {
    let mut words = words_after(&text[end..], limit);
    let mut at = end;
    let mut last = "number";
    let keep = words.iter().take_while(|word| {
        let start = word.as_ptr() as usize - text.as_ptr() as usize;
        let more = !is_number(word) && !ends_sentence(last, &text[at..start]);
        (at, last) = (start + word.len(), word);
        more
    });
    let keep = keep.count();
    words.truncate(keep);
    words
}

/// Whether `word` is one of `list`, in any ASCII case.
pub(crate) fn is_one_of(word: &str, list: &[&str]) -> bool {
    list.iter().any(|w| w.eq_ignore_ascii_case(word))
}

/// `IMEI`, a phone's first or second one (`IMEI1`), or either after an
/// elided article (`l'IMEI`).
fn is_imei(word: &str) -> bool {
    let word = word.rsplit(['\'', '\u{2019}']).next().unwrap_or(word);
    is_one_of(word, &["imei", "imei1", "imei2"])
}

/// The label that makes the fifteen digits over `start..end` a device's:
/// one of the strict prefix labels, or else `IMEI` in the same sentence. A
/// number that starts like an American Express card, whose numbers have
/// fifteen digits too, takes only a label before it that no card word
/// parts from it.
pub(crate) fn find_imei_label(text: &str, start: usize, end: usize) -> Option<LabelMatch> {
    if let Some(strict) = find_strict_prefix_label(text, start, PiiKind::Imei) {
        return Some(strict);
    }
    let at = |words: &[&str], i: usize| LabelMatch { span: words_span(text, words, i, 1), phrase: 0 };
    let like_a_card = text[start..].starts_with("34") || text[start..].starts_with("37");
    let before = sentence_before(text, start, BEFORE);
    for (i, word) in before.iter().enumerate().rev() {
        if is_imei(word) {
            return Some(at(&before, i));
        }
        if like_a_card && is_one_of(word, &CARD_WORDS) {
            return None;
        }
    }
    if like_a_card {
        return None;
    }
    let after = sentence_after(text, end, AFTER);
    let i = after.iter().position(|word| is_imei(word))?;
    let label = at(&after, i);
    // Not the label of the next number (`IMEI is ...`).
    let next = words_after(&text[label.span.end as usize..], AFTER);
    (!next.iter().any(|word| is_number(word))).then_some(label)
}
