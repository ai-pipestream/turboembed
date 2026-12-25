//! Labels that belong to a number without standing right in front of it:
//! `The IMEI of the phone is ...`. The words are read outward from the
//! number, nearest first, and never past the end of the sentence or
//! another number, so a label is not taken from its own number.

use turbo_analysis_layers::{PiiKind, PiiKinds};

use super::{LabelMatch, default_label_phrases, find_strict_prefix_label, words_after, words_before, words_span};
use crate::checksum::luhn;
use crate::text::{on_word_start, whitespace};

/// Words before a number that may hold its label.
const BEFORE: usize = 8;
/// Words after a number that may hold its label.
const AFTER: usize = 4;
/// Words like `number is` between a name and its number.
const MAX_BETWEEN: usize = 2;
/// Digits from which a word is a number of its own.
const NUMBER_DIGITS: usize = 4;

/// Digits of an IMEI.
const IMEI_DIGITS: usize = 15;
/// How many IMEIs before this one are read under one label.
const SERIES: usize = 8;

/// Words that name a payment card.
const CARD_WORDS: [&str; 19] = [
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
    "kreditkort",
    "kort",
    "luottokortti",
    "kortti",
    "karta",
    "karty",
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

/// `IMEI`, `IMEIs`, a phone's first or second one (`IMEI1`), or one of
/// them after an elided article (`l'IMEI`).
fn is_imei(word: &str) -> bool {
    let word = word.rsplit(['\'', '\u{2019}']).next().unwrap_or(word);
    is_one_of(word, &["imei", "imeis", "imei1", "imei2"])
}

/// The label that makes the fifteen digits over `start..end` a device's:
/// one of the strict prefix labels, or else `IMEI` in the same sentence. A
/// number that starts like an American Express card, whose numbers have
/// fifteen digits too, takes only a label before it that no card word
/// parts from it. Any other also takes the label of the IMEI before it in a
/// series (`IMEI ... / ...`).
pub(crate) fn find_imei_label(text: &str, start: usize, end: usize) -> Option<LabelMatch> {
    if let Some(label) = own_imei_label(text, start, end) {
        return Some(label);
    }
    // Only the first of a series has the label before it.
    let in_front = |at: usize| imei_in_front(text, at).filter(|_| !like_a_card(text, at));
    let (mut first, mut first_end) = in_front(start)?;
    for _ in 1..SERIES {
        let Some(earlier) = in_front(first) else { break };
        (first, first_end) = earlier;
    }
    own_imei_label(text, first, first_end)
}

/// The fifteen digits, bare or with hyphens, that only a comma, a slash, an
/// ampersand or a word such as `and` parts from the number at `start`.
fn imei_in_front(text: &str, start: usize) -> Option<(usize, usize)> {
    let head = text[..start].trim_end_matches(' ');
    let joined = ["and", "or", "und", "oder", "et", "ou", "y", "e", "en"]
        .iter()
        .find_map(|w| head.strip_suffix(w).filter(|h| h.ends_with(' ')))
        .or_else(|| head.strip_suffix([',', '/', '&']))?;
    let joined = joined.trim_end_matches(' ');
    let joined = joined.strip_suffix(',').unwrap_or(joined);
    let run = joined.bytes().rev().take_while(|c| c.is_ascii_digit() || *c == b'-').count();
    let from = joined.len() - run;
    let digits: Vec<u8> = joined.bytes().skip(from).filter(u8::is_ascii_digit).collect();
    (digits.len() == IMEI_DIGITS && luhn::valid(&digits) && on_word_start(text, from)).then_some((from, joined.len()))
}

/// Whether the digits at `start` start like an American Express card.
fn like_a_card(text: &str, start: usize) -> bool {
    text[start..].starts_with("34") || text[start..].starts_with("37")
}

/// The label of these fifteen digits alone.
fn own_imei_label(text: &str, start: usize, end: usize) -> Option<LabelMatch> {
    if let Some(strict) = find_strict_prefix_label(text, start, PiiKind::Imei) {
        return Some(strict);
    }
    let at = |words: &[&str], i: usize| LabelMatch { span: words_span(text, words, i, 1), phrase: 0 };
    let like_a_card = like_a_card(text, start);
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
    (!labels_the_next(text, label.span.end as usize)).then_some(label)
}

/// Whether a label that ends at `end` belongs to a number after it
/// (`IMEI is ...`), not to the one before.
fn labels_the_next(text: &str, end: usize) -> bool {
    words_after(&text[end..], AFTER).iter().any(|word| is_number(word))
}

/// What the words near ten digits grouped 3-3-4 say they are.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum TenDigits {
    Phone,
    Nhs,
}

/// Words that point to a phone in front of these ten digits and that are no
/// phone label elsewhere: `number` in languages without NHS numbers, `ring`.
const PHONE_NUMBER_WORDS: [&str; 5] = ["numero", "n\u{fa}mero", "num\u{e9}ro", "nummer", "ring"];

/// Whether `word` is a phone label of one word.
fn is_phone_word(word: &str) -> bool {
    default_label_phrases(PiiKind::Phone).iter().any(|p| p.len() == 1 && is_one_of(word, p))
}

/// Whether the digits over `start..end` are named as a phone or as an NHS
/// number in their sentence.
pub(crate) fn phone_or_nhs(text: &str, start: usize, end: usize) -> Option<TenDigits> {
    nearest(text, start, end, |word| {
        if word.eq_ignore_ascii_case("nhs") {
            return Some(TenDigits::Nhs);
        }
        (is_phone_word(word) || is_one_of(word, &PHONE_NUMBER_WORDS)).then_some(TenDigits::Phone)
    })
}

/// The kinds that are the number a register gives a person, most of them a
/// birth date and more digits (`070761-4285`).
const PERSON_KINDS: [PiiKind; 7] = [
    PiiKind::PlPesel,
    PiiKind::SePersonnummer,
    PiiKind::DkCpr,
    PiiKind::NoFodselsnummer,
    PiiKind::FiHenkilotunnus,
    PiiKind::NlBsn,
    PiiKind::CzRodneCislo,
];

/// What a sentence calls a number.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Named {
    Phone,
    /// A person's number of one of these kinds: `personnummer` is a word of
    /// Swedish, Danish and Norwegian.
    Persons(PiiKinds),
}

/// Whether the sentence of the digits over `start..end` calls them a phone
/// or a person's number. The nearest word decides.
pub(crate) fn named_in_sentence(text: &str, start: usize, end: usize) -> Option<Named> {
    nearest(text, start, end, |word| {
        let labels = |kind: PiiKind| default_label_phrases(kind).iter().any(|p| p.len() == 1 && is_one_of(word, p));
        let persons = PERSON_KINDS
            .into_iter()
            .filter(|&k| labels(k))
            .fold(PiiKinds::EMPTY, |set, k| set.union(PiiKinds::of(&[k])));
        if !persons.is_empty() {
            return Some(Named::Persons(persons));
        }
        is_phone_word(word).then_some(Named::Phone)
    })
}

/// Whether the sentence calls the digits over `start..end` a person's
/// number, and no phone word stands nearer.
pub(crate) fn names_a_person(text: &str, start: usize, end: usize) -> bool {
    matches!(named_in_sentence(text, start, end), Some(Named::Persons(_)))
}

/// What `named` says of the nearest word in the sentence of `start..end`
/// that it knows. A word before the number comes first.
fn nearest<T>(text: &str, start: usize, end: usize, named: impl Fn(&str) -> Option<T>) -> Option<T> {
    if let Some(found) = sentence_before(text, start, BEFORE).iter().rev().find_map(|word| named(word)) {
        return Some(found);
    }
    let after = sentence_after(text, end, AFTER);
    let (word, found) = after.iter().find_map(|word| Some((word, named(word)?)))?;
    let label_end = word.as_ptr() as usize - text.as_ptr() as usize + word.len();
    (!labels_the_next(text, label_end)).then_some(found)
}

/// The word right before the number at `start` and where it starts, past
/// `between` words (`number`, `no.`, `is`). Only spaces, one line break and
/// `:`, `#`, `=`, `(` or an abbreviation's dot may stand between them.
pub(crate) fn word_in_front<'t>(text: &'t str, start: usize, between: &[&str]) -> Option<(&'t str, usize)> {
    let words = words_before(&text[..start], 1 + MAX_BETWEEN);
    let mut next = start;
    for (skipped, word) in words.iter().rev().enumerate() {
        let from = word.as_ptr() as usize - text.as_ptr() as usize;
        let gap = &text[from + word.len()..next];
        let joined = gap.chars().all(|c| {
            whitespace(c) || matches!(c, ':' | '#' | '=' | '(' | '.' | '\u{b0}' | '\u{ba}' | '\u{a0}' | '\u{202f}')
        });
        if !joined || ends_sentence(word, gap) {
            return None;
        }
        if skipped == MAX_BETWEEN || !is_one_of(word, between) {
            return Some((word, from));
        }
        next = from;
    }
    None
}
