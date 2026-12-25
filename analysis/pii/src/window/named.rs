//! What a sentence calls a number that may be one a register gives a person:
//! a phone, a person's number, or another number with a name of its own. The
//! nearest word decides, so in `Patient had CPR, NHS number 070761 4285` it is
//! `NHS`. A word for a person's number counts only for digits that pass the
//! check of its kind: in `131052-308T is my hetu: 070761-4285 is my CPR` the
//! second number has no Finnish layout, so `CPR` is its word.

use turbo_analysis_layers::{PiiKind, PiiKinds};

use super::near::{AFTER, BEFORE, is_one_of};
use super::sentence::{labels_the_last, labels_the_next, offset, words_behind, words_in_front};
use super::{default_label_phrases, words_after};
use crate::scan::PERSON_NUMBERS;

/// Kinds of the first pass whose words say what a number is.
const OTHER_KINDS: [PiiKind; 13] = [
    PiiKind::UkNhs,
    PiiKind::DeSteuerId,
    PiiKind::BrCpf,
    PiiKind::BrCnpj,
    PiiKind::AbaRouting,
    PiiKind::FrSiren,
    PiiKind::FrSiret,
    PiiKind::FrNir,
    PiiKind::TrackingNumber,
    PiiKind::PassportNumber,
    PiiKind::UsSsn,
    PiiKind::UsItin,
    PiiKind::UsEin,
];

/// What a sentence calls a number.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Named {
    Phone,
    /// A person's number of one of these kinds: `personnummer` is a word of
    /// Swedish, Danish and Norwegian.
    Persons(PiiKinds),
    /// The number of a parcel, a bank, a company, a card or a passport, with
    /// the kinds of a word for a person's number right beside that word.
    Other(PiiKinds),
}

/// The words around one number, and the kinds its digits can be.
#[derive(Copy, Clone)]
struct Number<'t> {
    text: &'t str,
    start: usize,
    end: usize,
    fits: PiiKinds,
}

/// What the sentence of the digits over `start..end` calls them, which pass
/// the checks of the kinds in `fits`.
pub(crate) fn named_in_sentence(text: &str, start: usize, end: usize, fits: PiiKinds) -> Option<Named> {
    Number { text, start, end, fits }.named()
}

/// The kinds of person's numbers that the digits over `start..end` are named
/// as, although a word for the number of a thing at `thing` stands right before
/// them: the text has a word for them after the digits (`Kundenummer
/// 070761-4285 (CPR)`), or beside that word (`CPR / kundenr.: 070761-4285`). A
/// comma parts two labels: `Personnummer, serial 811228-9874`.
pub(crate) fn named_despite(text: &str, start: usize, end: usize, fits: PiiKinds, thing: usize) -> PiiKinds {
    let number = Number { text, start, end, fits };
    if let Some((Named::Persons(kinds), _)) = number.named_after() {
        return kinds;
    }
    let words = words_in_front(text, start, BEFORE);
    let at = words.iter().position(|w| offset(text, w) == thing);
    at.map_or(PiiKinds::EMPTY, |i| number.beside(&words, i))
}

/// The kinds that `words` from word `i` on are a word for.
fn persons_named(words: &[&str], i: usize) -> PiiKinds {
    let kinds = PERSON_NUMBERS.iter().filter(|&k| labels(k, words, i));
    kinds.fold(PiiKinds::EMPTY, |set, k| set.union(PiiKinds::of(&[k])))
}

fn labels(kind: PiiKind, words: &[&str], i: usize) -> bool {
    default_label_phrases(kind)
        .iter()
        .any(|p| words[i..].get(..p.len()).is_some_and(|w| w.iter().zip(*p).all(|(w, p)| w.eq_ignore_ascii_case(p))))
}

/// Whether word `i` says what some number is, whatever its digits.
fn is_a_label(words: &[&str], i: usize) -> bool {
    !persons_named(words, i).is_empty() || is_other(words, i) || is_phone(words[i])
}

/// `CPR card no. 0707614285` is about first aid.
fn is_other(words: &[&str], i: usize) -> bool {
    words[i].eq_ignore_ascii_case("card") || OTHER_KINDS.into_iter().any(|kind| labels(kind, words, i))
}

/// `Contact: Anna, 811228-9874` names a person, not a phone.
fn is_phone(word: &str) -> bool {
    let phones = default_label_phrases(PiiKind::Phone).iter();
    !word.eq_ignore_ascii_case("contact") && phones.filter(|p| p.len() == 1).any(|p| is_one_of(word, p))
}

impl Number<'_> {
    /// What word `i` of `words` calls this number.
    fn named_by(&self, words: &[&str], i: usize) -> Option<Named> {
        let persons = persons_named(words, i).intersection(self.fits);
        if !persons.is_empty() {
            return Some(Named::Persons(persons));
        }
        if is_other(words, i) {
            return Some(Named::Other(self.beside(words, i)));
        }
        is_phone(words[i]).then_some(Named::Phone)
    }

    /// What the nearest word that says something calls it. A word before the
    /// number comes first, but for one that belongs to the number before it,
    /// which counts where no other does, and where the number has its own in
    /// parentheses (`811228-9874 (personnummer)`).
    fn named(&self) -> Option<Named> {
        if let Some(kinds) = self.first_column() {
            return Some(Named::Persons(kinds));
        }
        if self.text[self.end..].trim_start_matches(' ').starts_with('(')
            && let Some((found, true)) = self.named_after()
        {
            return Some(found);
        }
        let before = words_in_front(self.text, self.start, BEFORE);
        let found = (0..before.len()).rev().find_map(|i| Some((before[i], self.named_by(&before, i)?)));
        match found {
            Some((word, found)) if !labels_the_last(self.text, word) => Some(found),
            last => self.named_after().map(|(found, _)| found).or(last.map(|(_, found)| found)),
        }
    }

    /// The kinds that the first cell of the line above names, where the number is
    /// the first cell of its line: `pesel,passport` over `44051401359,AB1234567`.
    fn first_column(&self) -> Option<PiiKinds> {
        /// Bytes of that cell: `"numer PESEL pacjenta"`.
        const LONGEST: usize = 40;
        let cell = |c: char| matches!(c, ',' | ';' | '\t' | '|');
        if !self.text[self.end..].trim_start_matches([' ', '"']).starts_with(cell) {
            return None;
        }
        let above = self.text[..self.start].trim_end_matches([' ', '"']).strip_suffix('\n')?;
        let head = &above[above.rfind('\n').map_or(0, |at| at + 1)..];
        let first = &head[..head.find(cell).filter(|&at| at <= LONGEST)?];
        let words = words_after(first, BEFORE);
        let kinds = (0..words.len()).map(|i| persons_named(&words, i)).fold(PiiKinds::EMPTY, PiiKinds::union);
        Some(kinds.intersection(self.fits)).filter(|kinds| !kinds.is_empty())
    }

    /// What the first word after it calls it, unless that is the label of the
    /// next number, and whether the word closes the line or a parenthesis.
    fn named_after(&self) -> Option<(Named, bool)> {
        let words = words_behind(self.text, self.end, AFTER);
        let (word, found) = (0..words.len()).find_map(|i| Some((words[i], self.named_by(&words, i)?)))?;
        let closes = labels_the_last(self.text, word);
        let next = || labels_the_next(self.text, offset(self.text, word) + word.len(), is_a_label);
        (closes || !next()).then_some((found, closes))
    }

    /// The kinds of the word for a person's number that word `i`, a word for
    /// another one, only explains or stands beside in a list or a table's head:
    /// `PESEL (tax id): 44051401359`, `PESEL / passport`, `PESEL and passport`.
    fn beside(&self, words: &[&str], i: usize) -> PiiKinds {
        /// Words from the one to the other: `PESEL (my Polish SSN)`.
        const FAR: usize = 4;
        let at = |w: &str| offset(self.text, w);
        let mut near = (i.saturating_sub(FAR)..i).rev().map(|j| (persons_named(words, j).intersection(self.fits), j));
        let Some((persons, j)) = near.find(|(kinds, _)| !kinds.is_empty()) else { return PiiKinds::EMPTY };
        let Some(next) = self.text.get(at(words[j]) + words[j].len()..self.start) else { return PiiKinds::EMPTY };
        let joined = match next.trim_start_matches(' ').chars().next() {
            Some('/' | '|' | '\t') => true,
            Some('(') => next.contains(')') && !self.text[..at(words[i])].ends_with(") "),
            _ => is_one_of(words[j + 1], &["and", "och", "og", "ja", "i", "a", "und", "en", "e", "et"]),
        };
        if joined { persons } else { PiiKinds::EMPTY }
    }
}
