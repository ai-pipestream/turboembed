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
pub fn parse_int(s: &str) -> Option<i32> {
    i32::try_from(parse_long(s)?).ok()
}

/// `Long.parseLong(s)`, as [`parse_int`] for the range of a `long`.
pub fn parse_long(s: &str) -> Option<i64> {
    let (negative, digits) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if digits.is_empty() {
        return None;
    }
    // Accumulate negatively, as Java does, so that the most negative value
    // parses.
    let mut value: i64 = 0;
    for c in digits.chars() {
        if is_supplementary(c) {
            return None;
        }
        value = value.checked_mul(10)?.checked_sub(i64::from(digit(c)?))?;
    }
    if negative { Some(value) } else { value.checked_neg() }
}
