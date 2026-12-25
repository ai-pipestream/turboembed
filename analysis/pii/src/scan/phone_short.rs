//! Whether eight or nine digits written without a `+` are a telephone
//! number: Denmark and Norway write eight, Poland, the Czech Republic,
//! Spain and Portugal nine, and Finland and Sweden eight or nine with a
//! trunk `0`.
//!
//! So few digits are in counts, amounts, dates and serial numbers too, so
//! the text has to call them a phone right before them (`Tlf. 22 55 01 23`),
//! with at most two words such as `number is` between, and they have to
//! stand in the groups of [`PLANS`] or behind a trunk `0`.

use turbo_analysis_layers::PiiKind;

use super::aba::is_routing_number;
use super::phone_layout::{BETWEEN, Written, apart, joined, labelled_in_front};
use crate::checksum::fr::siren;
use crate::window::{has_own_label, is_one_of, names_a_person, word_in_front};

pub(super) const MIN_DIGITS: usize = 8;
const MAX_DIGITS: usize = 9;

/// The groups those countries write, and the lowest first digit.
const PLANS: [(&[usize], u8); 8] = [
    // Denmark and Norway: `32 55 01 23`, and mobiles `412 34 567`.
    (&[2, 2, 2, 2], b'2'),
    (&[3, 2, 3], b'2'),
    (&[4, 4], b'2'),
    // Mobiles in Poland, the Czech Republic, Spain and Portugal.
    (&[3, 3, 3], b'2'),
    // Polish area codes, Lisbon and Madrid: `22 555 01 23`.
    (&[2, 3, 2, 2], b'1'),
    (&[2, 3, 4], b'1'),
    (&[2, 7], b'1'),
    (&[3, 2, 2, 2], b'2'),
];

/// Words that name eight or nine digits only: a mob is a crowd, and `GSM` a
/// radio network or grams per square metre.
const SHORT_ONLY: [&str; 4] = ["mob", "gsm", "kom\u{f3}rka", "kom\u{f3}rk\u{119}"];

/// Phone words of English, after which nine digits with no separator are a
/// mistyped number of ten.
const ENGLISH: [&str; 11] =
    ["phone", "telephone", "mobile", "cell", "fax", "call", "dial", "hotline", "helpline", "whatsapp", "my"];

/// Whether eight digits are a date with its year from 1900 to 2099 in front
/// or at the end (`20240315`, `15032024`, `03152024`), or two such years.
pub(super) fn like_a_date(d: &[u8]) -> bool {
    let two = |at: usize| (d[at] - b'0') * 10 + d[at + 1] - b'0';
    let year = |at: usize| matches!(two(at), 19 | 20);
    let date = |day: usize, month: usize| matches!(two(day), 1..=31) && matches!(two(month), 1..=12);
    d.len() == MIN_DIGITS && ((year(0) && (date(6, 4) || year(4))) || (year(4) && (date(0, 2) || date(2, 0))))
}

/// Whether eight digits are two times of a day, as in opening hours: `08 00
/// 16 00`, `0930-1745`. The minutes are a quarter of an hour.
fn like_hours(d: &[u8]) -> bool {
    let time = |t: &[u8]| &t[..2] < b"25".as_slice() && matches!(&t[2..4], b"00" | b"15" | b"30" | b"45");
    d.len() == MIN_DIGITS && time(&d[..4]) && time(&d[4..]) && d[..4] < d[4..]
}

/// Whether the word before the number at `start` is one that eight or nine
/// digits in these groups do not answer: `TFN 865 414 088` is a tax file number
/// in Australia, `GSM 2100 1900` names radio bands and `80 gsm 200 250 300`
/// weights of paper. A Swedish number after `Tfn` starts with 0.
fn other_word(written: &Written<'_>, text: &str, start: usize) -> bool {
    let Some((word, from)) = word_in_front(text, start, &BETWEEN) else { return false };
    let round = || {
        let ends = written.groups().scan(0, |end, size| {
            *end += size;
            Some(*end)
        });
        ends.map(|end| written.digits[end - 1]).all(|last| last == b'0')
    };
    let counted = || text[..from].trim_end_matches(' ').ends_with(|c: char| c.is_ascii_digit());
    (word.eq_ignore_ascii_case("tfn") && written.digits[0] != b'0')
        || (word.eq_ignore_ascii_case("gsm") && (round() || counted()))
}

/// Whether nine digits are a company's or a bank's number, which the text says
/// too: `SIREN, téléphone : 732 829 320, 01 99 00 12 34`.
fn is_labelled_as_other(d: &[u8], text: &str, start: usize, end: usize) -> bool {
    let own = |kind| has_own_label(text, start, end, kind);
    d.try_into().is_ok_and(siren) && own(PiiKind::FrSiren)
        || d.len() == MAX_DIGITS && is_routing_number(d) && own(PiiKind::AbaRouting)
}

/// Four pairs with one separator throughout, or with a hyphen after the
/// first only (`08-12 34 56`): `09-12 13-15` are opening hours.
fn pairs(number: &str) -> bool {
    let separators: Vec<u8> = number.bytes().filter(|c| !c.is_ascii_digit()).collect();
    matches!(separators[..], [a, b, c] if b == c && (a == b || a == b'-'))
}

/// Whether the candidate over `start..end` of `text` is a telephone number
/// of eight or nine digits.
pub(super) fn is_phone(written: &Written<'_>, text: &str, start: usize, end: usize) -> bool {
    let d = written.digits;
    if !(MIN_DIGITS..=MAX_DIGITS).contains(&d.len())
        || (d[0] == b'0' && d[1] == b'0')
        || joined(text, start, end)
        || !apart(text, start, end)
        || decimal(text, end)
    {
        return false;
    }
    let named = |except: &[&str]| {
        (labelled_in_front(text, start, except)
            || word_in_front(text, start, &BETWEEN).is_some_and(|(word, _)| is_one_of(word, &SHORT_ONLY)))
            && !other_word(written, text, start)
            && !is_labelled_as_other(d, text, start, end)
    };
    if written.breaks & !1 == 0 {
        return d[0] != b'1' && !like_a_date(d) && named(&ENGLISH);
    }
    let sizes = || written.groups();
    let planned = PLANS.iter().any(|(plan, first)| d[0] >= *first && sizes().eq(plan.iter().copied()));
    let trunk = d[0] == b'0' && written.no_single_digits() && sizes().next().is_some_and(|area| area > 1);
    let hours = || match d[0] {
        b'0' => sizes().eq([2, 2, 2, 2]) || (sizes().eq([4, 4]) && text[start..end].contains('-')),
        // `Telefon 2000-2200`.
        b'2' => sizes().eq([4, 4]),
        _ => false,
    };
    (planned || trunk)
        && !((sizes().eq([4, 4]) || sizes().eq([2, 2, 4])) && like_a_date(d))
        && !(hours() && like_hours(d))
        && !(sizes().eq([2, 2, 2, 2]) && !pairs(&text[start..end]))
        && !d.ends_with(b"000000")
        && named(&[])
}

/// A comma and a digit follow `end`: an amount (`601 555 012,50`).
fn decimal(text: &str, end: usize) -> bool {
    matches!(text.as_bytes()[end..], [b',', b'0'..=b'9', ..])
}

/// Whether the nine digits over `start..end`, bare or in threes, are a phone
/// because the text calls them one right before them. One in ten passes the
/// check of a SIREN or of a routing number.
pub(super) fn is_named_phone(text: &str, start: usize, end: usize) -> bool {
    let digits: Vec<u8> = text.bytes().skip(start).take(end - start).filter(u8::is_ascii_digit).collect();
    let breaks = if end - start == digits.len() { 0 } else { 1 << 3 | 1 << 6 };
    is_phone(&Written { digits: &digits, breaks }, text, start, end)
}

/// Whether the text calls the nine digits over `start..end` a phone right
/// before them, or a person's number in their sentence.
pub(super) fn is_named_otherwise(text: &str, start: usize, end: usize) -> bool {
    is_named_phone(text, start, end) || names_a_person(text, start, end)
}
