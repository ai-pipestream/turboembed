//! `Integer.parseInt` and `Long.parseLong`.

use super::{digit, is_supplementary};

/// `Integer.parseInt(s)`: an optional `+` or `-`, then one or more decimal
/// digits, within the range of an `int`. `None` where Java throws a
/// `NumberFormatException`.
///
/// A digit is whatever `Character.digit(c, 10)` takes: the decimal digits
/// of every script, so `١٢٣` and `１２３` read as 123. Java reads the text
/// one UTF-16 unit at a time and half of a surrogate pair is no digit, so
/// a digit outside the Basic Multilingual Plane is refused. Only the ASCII
/// signs are signs, nothing is trimmed, and leading zeros are allowed.
#[inline]
pub fn parse_int(s: &str) -> Option<i32> {
    i32::try_from(parse_long(s)?).ok()
}

/// `Long.parseLong(s)`, as [`parse_int`] for the range of a `long`.
#[inline]
pub fn parse_long(s: &str) -> Option<i64> {
    match ascii(s.as_bytes()) {
        Ascii::Settled(value) => value,
        // Every byte before `at` is ASCII, so `at` starts a character.
        Ascii::Beyond { negative, value, at } => beyond(negative, value, &s[at..]),
    }
}

/// A text met a byte above 0x7F before [`parse_int_ascii`] could settle
/// what it reads as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotAscii;

/// [`parse_int`] for a text held as bytes in an encoding that writes
/// ASCII as itself, read without decoding it. `Err` when a byte above
/// 0x7F stands where the answer is still open: the caller then decodes
/// the text as its encoding has it and calls [`parse_int`]. A text of
/// ASCII alone never needs that, and neither does one that is refused
/// before its first such byte.
#[inline]
pub fn parse_int_ascii(bytes: &[u8]) -> Result<Option<i32>, NotAscii> {
    match ascii(bytes) {
        Ascii::Settled(value) => Ok(value.and_then(|v| i32::try_from(v).ok())),
        Ascii::Beyond { .. } => Err(NotAscii),
    }
}

/// How far the ASCII bytes of a text settle it.
enum Ascii {
    /// The whole answer: every byte read was ASCII, or the text was
    /// refused on the way.
    Settled(Option<i64>),
    /// The digits before the byte at `at`, the first above 0x7F, make
    /// `value`, held negatively.
    Beyond { negative: bool, value: i64, at: usize },
}

/// Reads the sign and the ASCII digits by the byte, the whole of nearly
/// every number there is to read, without a look at the digit table. A
/// refusal settles the text whatever follows: no later character undoes
/// a character that is no digit, or a value already out of range.
#[inline]
fn ascii(bytes: &[u8]) -> Ascii {
    let (negative, start) = match bytes.first() {
        None => return Ascii::Settled(None),
        Some(b'-') => (true, 1),
        Some(b'+') => (false, 1),
        Some(_) => (false, 0),
    };
    if start == bytes.len() {
        return Ascii::Settled(None);
    }
    // Accumulate negatively, as Java does, so that the most negative value
    // parses.
    let mut value: i64 = 0;
    for (at, &byte) in bytes.iter().enumerate().skip(start) {
        if byte > 0x7F {
            return Ascii::Beyond { negative, value, at };
        }
        let digit = byte.wrapping_sub(b'0');
        if digit > 9 {
            return Ascii::Settled(None);
        }
        match value.checked_mul(10).and_then(|v| v.checked_sub(i64::from(digit))) {
            Some(next) => value = next,
            None => return Ascii::Settled(None),
        }
    }
    Ascii::Settled(if negative { Some(value) } else { value.checked_neg() })
}

/// Carries on from the first character that is not ASCII, with the digit
/// table.
fn beyond(negative: bool, mut value: i64, rest: &str) -> Option<i64> {
    for c in rest.chars() {
        if is_supplementary(c) {
            return None;
        }
        value = value.checked_mul(10)?.checked_sub(i64::from(digit(c)?))?;
    }
    if negative { Some(value) } else { value.checked_neg() }
}
