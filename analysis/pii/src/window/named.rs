//! What a sentence calls a number: a phone, the number a register gives a
//! person, or another number with a name of its own. The nearest word
//! decides, so in `Patient had CPR, NHS number 943 476 5919` it is `NHS`.

use turbo_analysis::Span;
use turbo_analysis_layers::{PiiKind, PiiKinds};

use super::near::{
    AFTER, BEFORE, MAX_BETWEEN, Numbers, is_one_of, labels_the_last, labels_the_next, sentence_after, sentence_before,
};
use super::{LabelPolicy, default_label_phrases, default_policy, has_kind_label};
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

/// The first of the phone labels in Polish, Swedish, Danish, Norwegian,
/// Finnish and Czech, which stand last in the list. No phone of theirs has ten
/// digits in the groups of an NHS number, so none tells the two apart.
const NO_TEN_DIGITS_FROM: &str = "telefonu";

/// Whether `word` is a phone label of one word.
fn is_phone_word(word: &str) -> bool {
    default_label_phrases(PiiKind::Phone).iter().any(|p| p.len() == 1 && is_one_of(word, p))
}

/// Whether `word` is one for phones that may have ten digits as an NHS number
/// has them.
pub(crate) fn names_ten_digits(word: &str) -> bool {
    let all = default_label_phrases(PiiKind::Phone).iter();
    all.take_while(|p| p[0] != NO_TEN_DIGITS_FROM).any(|p| p.len() == 1 && is_one_of(word, p))
}

/// Whether the digits over `start..end` are named as a phone or as an NHS
/// number in their sentence.
pub(crate) fn phone_or_nhs(text: &str, start: usize, end: usize) -> Option<TenDigits> {
    nearest(text, start, end, Numbers::InOneWord, |words, i| {
        if words[i].eq_ignore_ascii_case("nhs") {
            return Some(TenDigits::Nhs);
        }
        (names_ten_digits(words[i]) || is_one_of(words[i], &PHONE_NUMBER_WORDS)).then_some(TenDigits::Phone)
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
    /// The number of a parcel, a bank, a company, a card or a passport, with
    /// the kinds of a word for a person's number right beside that word.
    Other(PiiKinds),
}

/// What word `i` of `words` calls a number.
fn named(words: &[&str], i: usize) -> Option<Named> {
    let persons = persons_named(words, i);
    if !persons.is_empty() {
        return Some(Named::Persons(persons));
    }
    // `CPR card no. 0707614285` is about first aid.
    if words[i].eq_ignore_ascii_case("card") || OTHER_KINDS.into_iter().any(|kind| labels(kind, words, i)) {
        return Some(Named::Other(PiiKinds::EMPTY));
    }
    // `Contact: Anna, 811228-9874` names a person, not a phone.
    (is_phone_word(words[i]) && !words[i].eq_ignore_ascii_case("contact")).then_some(Named::Phone)
}

/// Whether the sentence of the digits over `start..end` calls them a phone,
/// a person's number or another one.
pub(crate) fn named_in_sentence(text: &str, start: usize, end: usize) -> Option<Named> {
    nearest(text, start, end, Numbers::InGroups, |words, i| match named(words, i)? {
        Named::Other(_) => Some(Named::Other(beside(text, start, words, i))),
        found => Some(found),
    })
}

/// The kinds of the word for a person's number that word `i`, a word for
/// another one, only explains or stands beside in a list or a table's head:
/// `PESEL (tax id): 44051401359`, `PESEL / passport`, `PESEL and passport`.
fn beside(text: &str, start: usize, words: &[&str], i: usize) -> PiiKinds {
    /// Words from the one to the other: `PESEL (my Polish SSN)`.
    const FAR: usize = 4;
    let at = |w: &str| w.as_ptr() as usize - text.as_ptr() as usize;
    let person = (i.saturating_sub(FAR)..i).rev().map(|j| (persons_named(words, j), j)).find(|(k, _)| !k.is_empty());
    let Some((persons, j)) = person else { return PiiKinds::EMPTY };
    let next = &text[at(words[j]) + words[j].len()..start];
    let joined = match next.trim_start_matches(' ').chars().next() {
        Some('/' | '|' | '\t') => true,
        Some('(') => next.contains(')') && !text[..at(words[i])].ends_with(") "),
        _ => is_one_of(words[j + 1], &["and", "och", "og", "ja", "i", "a", "und", "en", "e", "et"]),
    };
    if joined { persons } else { PiiKinds::EMPTY }
}

fn labels(kind: PiiKind, words: &[&str], i: usize) -> bool {
    default_label_phrases(kind).iter().any(|p| starts_with(&words[i..], p))
}

/// Whether `words` start with `phrase`.
fn starts_with(words: &[&str], phrase: &[&str]) -> bool {
    words.get(..phrase.len()).is_some_and(|w| w.iter().zip(phrase).all(|(w, p)| w.eq_ignore_ascii_case(p)))
}

/// The kinds that `words` from word `i` on are a word for.
fn persons_named(words: &[&str], i: usize) -> PiiKinds {
    let kinds = PERSON_KINDS.into_iter().filter(|&k| labels(k, words, i));
    kinds.fold(PiiKinds::EMPTY, |set, k| set.union(PiiKinds::of(&[k])))
}

/// Whether the word right before `start`, past `between` words such as `nummer
/// er`, is one for a person's number of so many `digits`.
pub(crate) fn person_word_in_front(text: &str, start: usize, digits: usize, between: &[&str]) -> bool {
    // One word more, for `rodné číslo`, which `číslo` alone does not start.
    let words = sentence_before(text, start, 2 + MAX_BETWEEN, Numbers::InGroups);
    let word = (0..words.len()).rev().find(|&i| !is_one_of(words[i], between));
    word.is_some_and(|i| persons_named(&words, i).iter().any(|kind| has_length(kind, digits)))
}

/// Whether a number of `kind` may have this many digits.
fn has_length(kind: PiiKind, digits: usize) -> bool {
    match kind {
        PiiKind::PlPesel | PiiKind::NoFodselsnummer => digits == 11,
        PiiKind::SePersonnummer => matches!(digits, 10 | 12),
        PiiKind::DkCpr | PiiKind::FiHenkilotunnus => digits == 10,
        PiiKind::CzRodneCislo => matches!(digits, 9 | 10),
        PiiKind::NlBsn => digits == 9,
        _ => false,
    }
}

/// Whether the digits over `start..end` are a person's number and none of
/// another kind whose check they pass: the nearest word calls them one, and
/// they have its length and a birth date. `CPR` and `BSN` are words of
/// first aid and of nursing in English, so the word is not enough. A kind
/// that needs its label in a narrow window has to have it there, or the digits
/// would be of no kind at all.
pub(crate) fn names_a_person(text: &str, start: usize, end: usize) -> bool {
    let named = named_in_sentence(text, start, end);
    matches!(named, Some(Named::Persons(kinds)) if fits_one_of(kinds, text, start, end))
}

/// The same with a word for another number right beside the person's: `CPR
/// (Danish SSN) 070761-4285`. For digits that no such number is written like.
pub(crate) fn names_a_person_too(text: &str, start: usize, end: usize) -> bool {
    let named = named_in_sentence(text, start, end);
    matches!(named, Some(Named::Persons(kinds) | Named::Other(kinds)) if fits_one_of(kinds, text, start, end))
}

fn fits_one_of(kinds: PiiKinds, text: &str, start: usize, end: usize) -> bool {
    let digits: Vec<u8> = text[start..end].bytes().filter(u8::is_ascii_digit).collect();
    let span = Span::new(start as u32, end as u32);
    let labelled = |kind| default_policy(kind) != LabelPolicy::Required || has_kind_label(text, span, kind);
    kinds.iter().any(|kind| has_layout(kind, &digits) && labelled(kind))
}

/// Whether `d` has the length and the birth date of a number of `kind`, with
/// any check digit. A BSN has no date, so its check has to pass.
fn has_layout(kind: PiiKind, d: &[u8]) -> bool {
    has_length(kind, d.len())
        && match kind {
            PiiKind::PlPesel => check::pesel_date(d),
            PiiKind::SePersonnummer => check::personnummer_date(d),
            PiiKind::DkCpr | PiiKind::FiHenkilotunnus => check::cpr_date(d),
            PiiKind::NoFodselsnummer => check::fodselsnummer_date(d),
            PiiKind::CzRodneCislo => check::rodne_cislo_date(d),
            PiiKind::NlBsn => d.try_into().is_ok_and(check::bsn),
            _ => false,
        }
}

/// What `named` says of the nearest word in the sentence of `start..end`
/// that it knows. A word before the number comes first, but for one that
/// belongs to the number before it, which counts where no other does, and
/// where the number has its own in parentheses (`811228-9874 (personnummer)`).
fn nearest<T>(
    text: &str,
    start: usize,
    end: usize,
    numbers: Numbers,
    named: impl Fn(&[&str], usize) -> Option<T>,
) -> Option<T> {
    let known = |words: &[&str], i: usize| named(words, i).is_some();
    if numbers == Numbers::InGroups
        && text[end..].trim_start_matches(' ').starts_with('(')
        && let Some((found, true)) = after(text, end, numbers, &named, known)
    {
        return Some(found);
    }
    let before = sentence_before(text, start, BEFORE, numbers);
    let mut last = None;
    if let Some((i, found)) = (0..before.len()).rev().find_map(|i| Some((i, named(&before, i)?))) {
        if !labels_the_last(text, before[i]) {
            return Some(found);
        }
        last = Some(found);
    }
    after(text, end, numbers, &named, known).map(|(found, _)| found).or(last)
}

/// What `named` says of the first word after the number that ends at `end`,
/// unless it is the label of the next number, and whether the word closes the
/// line or a parenthesis. `known` answers for the words of any number.
fn after<T>(
    text: &str,
    end: usize,
    numbers: Numbers,
    named: impl Fn(&[&str], usize) -> Option<T>,
    known: impl Fn(&[&str], usize) -> bool,
) -> Option<(T, bool)> {
    let words = sentence_after(text, end, AFTER, numbers);
    let (word, found) = (0..words.len()).find_map(|i| Some((words[i], named(&words, i)?)))?;
    let label_end = word.as_ptr() as usize - text.as_ptr() as usize + word.len();
    let closes = labels_the_last(text, word);
    (closes || !labels_the_next(text, label_end, numbers, known)).then_some((found, closes))
}

/// Whether the digits over `start..end` have a label of `kind` of their own in
/// their sentence.
pub(crate) fn has_own_label(text: &str, start: usize, end: usize, kind: PiiKind) -> bool {
    let own = |words: &[&str], i: usize| labels(kind, words, i).then_some(());
    let known = |words: &[&str], i: usize| named(words, i).is_some();
    let before = sentence_before(text, start, BEFORE, Numbers::InGroups);
    (0..before.len()).any(|i| own(&before, i).is_some() && !labels_the_last(text, before[i]))
        || after(text, end, Numbers::InGroups, own, known).is_some()
}
