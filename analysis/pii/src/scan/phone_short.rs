//! Whether eight or nine digits written without a `+` are a telephone
//! number: Denmark and Norway write eight, Poland, the Czech Republic,
//! Spain and Portugal nine, and Finland and Sweden eight or nine with a
//! trunk `0`.
//!
//! So few digits are in counts, amounts, dates and serial numbers too, so
//! the text has to call them a phone right before them (`Tlf. 22 55 01 23`),
//! with at most two words such as `number is` between, and they have to
//! stand in the groups of [`PLANS`] or behind a trunk `0`.

use super::phone_layout::{Written, apart, joined, labelled_in_front};
use crate::window::names_a_person;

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

/// Phone words of English, after which nine digits with no separator are a
/// mistyped number of ten.
const ENGLISH: [&str; 11] =
    ["phone", "telephone", "mobile", "cell", "fax", "call", "dial", "hotline", "helpline", "whatsapp", "my"];

/// `20240315`, `15032024` and `2019 2020`.
fn like_years(d: &[u8]) -> bool {
    let year = |at: usize| matches!(&d[at..at + 2], b"19" | b"20");
    d.len() == MIN_DIGITS && (year(0) || year(4))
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
    if written.breaks & !1 == 0 {
        return d[0] != b'1' && !like_years(d) && labelled_in_front(text, start, &ENGLISH);
    }
    let sizes = || written.groups();
    let planned = PLANS.iter().any(|(plan, first)| d[0] >= *first && sizes().eq(plan.iter().copied()));
    let trunk = d[0] == b'0' && written.no_single_digits() && sizes().next().is_some_and(|area| area > 1);
    (planned || trunk)
        && !(sizes().eq([4, 4]) && like_years(d))
        && !(sizes().eq([2, 2, 2, 2]) && !pairs(&text[start..end]))
        && !d.ends_with(b"000000")
        && labelled_in_front(text, start, &[])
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
