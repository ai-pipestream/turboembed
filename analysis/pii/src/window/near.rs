//! Labels that belong to a number without standing right in front of it:
//! `The IMEI of the phone is ...`. The words are read outward from the
//! number, nearest first, and never past the end of the sentence or
//! another number, so a label is not taken from its own number.

use turbo_analysis_layers::PiiKind;

use super::{LabelMatch, find_strict_prefix_label, words_after, words_before, words_span};
use crate::checksum::luhn;
use crate::text::{on_word_start, whitespace};

/// Words before a number that may hold its label.
pub(super) const BEFORE: usize = 8;
/// Words after a number that may hold its label.
pub(super) const AFTER: usize = 4;
/// Words like `number is` between a name and its number.
pub(super) const MAX_BETWEEN: usize = 2;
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

fn digits(word: &str) -> usize {
    word.bytes().filter(u8::is_ascii_digit).count()
}

/// Which words of a sentence are a number of their own, where the search for
/// a label stops.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Numbers {
    /// Those with four digits or more in one word.
    InOneWord,
    /// Those with four or more in all their groups too (`08-555 01 23`), but
    /// no date and no hours.
    InGroups,
}

impl Numbers {
    /// Whether word `i` is a number or a group of one.
    fn holds(self, text: &str, words: &[&str], i: usize) -> bool {
        if self == Numbers::InOneWord || digits(words[i]) == 0 {
            return digits(words[i]) >= NUMBER_DIGITS;
        }
        let joined = |pair: &&[&str]| one_number(text, pair[0], pair[1]);
        let from = i - words[..=i].windows(2).rev().take_while(joined).count();
        let to = i + words[i..].windows(2).take_while(joined).count();
        let run = &words[from..=to];
        let dated = usize::from(run.len() >= 3 && like_a_date(&run[..3])) * 3;
        match run[dated..] {
            [] => false,
            [word] => digits(word) >= NUMBER_DIGITS,
            [a, b] if a.len() <= 2 && b.len() <= 2 => false,
            ref groups => groups.iter().map(|w| digits(w)).sum::<usize>() >= NUMBER_DIGITS,
        }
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

/// Whether two words, one right after the other, are groups of one number.
fn one_number(text: &str, a: &str, b: &str) -> bool {
    let gap =
        &text[a.as_ptr() as usize - text.as_ptr() as usize + a.len()..b.as_ptr() as usize - text.as_ptr() as usize];
    let group = |w: &str| w.bytes().all(|c| c.is_ascii_digit());
    group(a) && group(b) && matches!(gap, " " | "-" | "/" | "." | ") " | "\u{a0}")
}

/// Whether the text between `word` and what follows it ends a sentence. A
/// dot after three letters or fewer, or after `nr`, is an abbreviation (`no.`,
/// `Telefonnr.`).
fn ends_sentence(word: &str, gap: &str) -> bool {
    // `Tlf.nr. 22 55 01 23`, `Personnr. 811228-9874`.
    let short = word.get(word.len().saturating_sub(2)..).is_some_and(|w| w.eq_ignore_ascii_case("nr"));
    let mut chars = gap.chars().peekable();
    let mut lines = 0;
    while let Some(c) = chars.next() {
        let spaced = chars.peek().is_none_or(|&n| whitespace(n));
        lines += usize::from(c == '\n');
        if lines > 1 || c == ';' || (matches!(c, '!' | '?') && spaced) {
            return true;
        }
        if c == '.' && spaced && word.chars().count() > 3 && !short {
            return true;
        }
    }
    false
}

/// The words before `start` in its sentence, back to another number, in
/// text order. A word that only a full stop parts from the number is the
/// last one read.
pub(super) fn sentence_before(text: &str, start: usize, limit: usize, numbers: Numbers) -> Vec<&str> {
    let mut words = words_before(&text[..start], limit);
    let offset = |w: &str| w.as_ptr() as usize - text.as_ptr() as usize;
    let mut next = start;
    let mut from = words.len();
    for (i, word) in words.iter().enumerate().rev() {
        let end = offset(word) + word.len();
        let ends = ends_sentence(word, &text[end..next]);
        if numbers.holds(text, &words, i) || (ends && next != start) {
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
pub(super) fn sentence_after(text: &str, end: usize, limit: usize, numbers: Numbers) -> Vec<&str> {
    let mut words = words_after(&text[end..], limit);
    let mut at = end;
    let mut last = "number";
    let keep = words.iter().enumerate().take_while(|&(i, word)| {
        let start = word.as_ptr() as usize - text.as_ptr() as usize;
        let more = !numbers.holds(text, &words, i) && !ends_sentence(last, &text[at..start]);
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
    let before = sentence_before(text, start, BEFORE, Numbers::InOneWord);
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
    let after = sentence_after(text, end, AFTER, Numbers::InOneWord);
    let i = after.iter().position(|word| is_imei(word))?;
    let label = at(&after, i);
    (!labels_the_next(text, label.span.end as usize, Numbers::InOneWord, |_, _| false)).then_some(label)
}

/// Whether a label that ends at `end` belongs to a number after it
/// (`IMEI is ...`), not to the one before. One that closes a parenthesis
/// does not, nor one with another label, which `named` knows, before that
/// number: `811228-9874 (personnummer), tel. 08-555 01 23`.
pub(super) fn labels_the_next(
    text: &str,
    end: usize,
    numbers: Numbers,
    named: impl Fn(&[&str], usize) -> bool,
) -> bool {
    let words = words_after(&text[end..], AFTER);
    let next = (0..words.len()).find(|&i| numbers.holds(text, &words, i) || named(&words, i));
    !text[end..].starts_with(')') && next.is_some_and(|i| numbers.holds(text, &words, i))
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
    let from = word.as_ptr() as usize - text.as_ptr() as usize;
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
