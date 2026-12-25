//! What a sentence calls a number: a phone, the number a register gives a
//! person, or another number with a name of its own. The nearest word
//! decides, so in `Patient had CPR, NHS number 943 476 5919` it is `NHS`.

use turbo_analysis_layers::{PiiKind, PiiKinds};

use super::default_label_phrases;
use super::near::{AFTER, BEFORE, MAX_BETWEEN, is_one_of, labels_the_next, sentence_after, sentence_before};
use crate::checksum::persons as check;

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
    nearest(text, start, end, |words, i| {
        if words[i].eq_ignore_ascii_case("nhs") {
            return Some(TenDigits::Nhs);
        }
        (is_phone_word(words[i]) || is_one_of(words[i], &PHONE_NUMBER_WORDS)).then_some(TenDigits::Phone)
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

/// Other kinds whose words say what a number is.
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
    /// The number of a parcel, a bank, a company, a card or a passport.
    Other,
}

/// Whether the sentence of the digits over `start..end` calls them a phone,
/// a person's number or another one.
pub(crate) fn named_in_sentence(text: &str, start: usize, end: usize) -> Option<Named> {
    nearest(text, start, end, |words, i| {
        let labels = |kind: PiiKind| labels(kind, words, i);
        let persons = persons_named(words, i);
        if !persons.is_empty() {
            return Some(Named::Persons(persons));
        }
        // `CPR card no. 1001234567` is about first aid.
        if words[i].eq_ignore_ascii_case("card") || OTHER_KINDS.into_iter().any(labels) {
            return Some(Named::Other);
        }
        // `Contact: Anna, 811228-9874` names a person, not a phone.
        (is_phone_word(words[i]) && !words[i].eq_ignore_ascii_case("contact")).then_some(Named::Phone)
    })
}

fn labels(kind: PiiKind, words: &[&str], i: usize) -> bool {
    default_label_phrases(kind).iter().any(|p| phrase_over(words, i, p))
}

/// The kinds that word `i` of `words` is a word for.
fn persons_named(words: &[&str], i: usize) -> PiiKinds {
    let kinds = PERSON_KINDS.into_iter().filter(|&k| labels(k, words, i));
    kinds.fold(PiiKinds::EMPTY, |set, k| set.union(PiiKinds::of(&[k])))
}

/// Whether the word right before `start`, past `between` words such as `nummer
/// er`, is one for a person's number.
pub(crate) fn person_word_in_front(text: &str, start: usize, between: &[&str]) -> bool {
    let words = sentence_before(text, start, 1 + MAX_BETWEEN);
    let passed = |&i: &usize| persons_named(&words, i).is_empty() && is_one_of(words[i], between);
    let word = (0..words.len()).rev().find(|i| !passed(i));
    word.is_some_and(|i| !persons_named(&words, i).is_empty())
}

/// Whether word `i` is part of `phrase` in `words`.
fn phrase_over(words: &[&str], i: usize, phrase: &[&str]) -> bool {
    let n = phrase.len();
    (i.saturating_sub(n - 1)..=i).any(|from| {
        words.get(from..from + n).is_some_and(|w| w.iter().zip(phrase).all(|(w, p)| w.eq_ignore_ascii_case(p)))
    })
}

/// Whether the digits over `start..end` are a person's number and none of
/// another kind whose check they pass: the nearest word calls them one, and
/// they have its length and a birth date. `CPR` and `BSN` are words of
/// first aid and of nursing in English, so the word is not enough.
pub(crate) fn names_a_person(text: &str, start: usize, end: usize) -> bool {
    let Some(Named::Persons(kinds)) = named_in_sentence(text, start, end) else { return false };
    let digits: Vec<u8> = text[start..end].bytes().filter(u8::is_ascii_digit).collect();
    kinds.iter().any(|kind| has_layout(kind, &digits))
}

/// Whether `d` has the length and the birth date of a number of `kind`, with
/// any check digit. A BSN has no date, so its check has to pass.
fn has_layout(kind: PiiKind, d: &[u8]) -> bool {
    match (kind, d.len()) {
        (PiiKind::PlPesel, 11) => check::pesel_date(d),
        (PiiKind::SePersonnummer, 10 | 12) => check::personnummer_date(d),
        (PiiKind::DkCpr | PiiKind::FiHenkilotunnus, 10) => check::cpr_date(d),
        (PiiKind::NoFodselsnummer, 11) => check::fodselsnummer_date(d),
        (PiiKind::CzRodneCislo, 9 | 10) => check::rodne_cislo_date(d),
        (PiiKind::NlBsn, 9) => d.try_into().is_ok_and(check::bsn),
        _ => false,
    }
}

/// What `named` says of the nearest word in the sentence of `start..end`
/// that it knows. A word before the number comes first.
fn nearest<T>(text: &str, start: usize, end: usize, named: impl Fn(&[&str], usize) -> Option<T>) -> Option<T> {
    let before = sentence_before(text, start, BEFORE);
    if let Some(found) = (0..before.len()).rev().find_map(|i| named(&before, i)) {
        return Some(found);
    }
    let after = sentence_after(text, end, AFTER);
    let (word, found) = (0..after.len()).find_map(|i| Some((after[i], named(&after, i)?)))?;
    let label_end = word.as_ptr() as usize - text.as_ptr() as usize + word.len();
    (!labels_the_next(text, label_end, |words, i| named(words, i).is_some())).then_some(found)
}
