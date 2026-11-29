//! `Integer.parseInt` and `Long.parseLong`.

use super::{digit, is_supplementary};
use crate::integer::{Ascii, ascii};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_zeros_and_the_range_ends() {
        assert_eq!(parse_int("0"), Some(0));
        assert_eq!(parse_int("-0"), Some(0));
        assert_eq!(parse_int("+7"), Some(7));
        assert_eq!(parse_int("-00012"), Some(-12));
        assert_eq!(parse_int("2147483647"), Some(i32::MAX));
        assert_eq!(parse_int("2147483648"), None);
        assert_eq!(parse_int("-2147483648"), Some(i32::MIN));
        assert_eq!(parse_int("-2147483649"), None);
        assert_eq!(parse_long("2147483648"), Some(2_147_483_648));
        assert_eq!(parse_long("9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_long("9223372036854775808"), None);
        assert_eq!(parse_long("-9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_long("-9223372036854775809"), None);
        assert_eq!(parse_long("99999999999999999999"), None);
    }

    #[test]
    fn what_is_no_integer_is_refused() {
        for text in ["", "+", "-", "--5", "+-5", "5-", " 5", "5 ", "1a", "a", "1.0", "1e3", "0x10", "5\0"] {
            assert_eq!(parse_long(text), None, "{text:?}");
            assert_eq!(parse_int(text), None, "{text:?}");
        }
        // Signs, fractions and numerals of other scripts are no digits.
        for text in ["\u{2212}5", "\u{ff0d}5", "\u{ff0b}5", "\u{b2}", "\u{bd}", "\u{2460}", "\u{4e00}", "12\u{e9}"] {
            assert_eq!(parse_long(text), None, "{text:?}");
        }
    }

    #[test]
    fn digits_of_other_scripts_read_inside_the_basic_multilingual_plane_only() {
        assert_eq!(parse_int("\u{661}\u{662}\u{663}"), Some(123));
        assert_eq!(parse_int("-\u{663}"), Some(-3));
        assert_eq!(parse_int("+\u{ff11}\u{ff12}"), Some(12));
        assert_eq!(parse_int("\u{966}\u{967}\u{968}"), Some(12));
        assert_eq!(parse_int("\u{1d7cf}\u{1d7d0}"), None);
        assert_eq!(parse_long("1\u{1d7d0}"), None);
    }

    #[test]
    fn a_number_passes_from_ascii_digits_to_another_script_and_back() {
        assert_eq!(parse_int("1\u{663}2"), Some(132));
        assert_eq!(parse_int("\u{663}1"), Some(31));
        assert_eq!(parse_int("-1\u{663}"), Some(-13));
        assert_eq!(parse_int("+1\u{663}"), Some(13));
        assert_eq!(parse_int("214748364\u{667}"), Some(i32::MAX));
        assert_eq!(parse_int("214748364\u{668}"), None);
        assert_eq!(parse_int("-214748364\u{668}"), Some(i32::MIN));
        assert_eq!(parse_long("922337203685477580\u{667}"), Some(i64::MAX));
        assert_eq!(parse_long("922337203685477580\u{668}"), None);
        assert_eq!(parse_long("-922337203685477580\u{668}"), Some(i64::MIN));
        assert_eq!(parse_long("-922337203685477580\u{669}"), None);
        assert_eq!(parse_long("99999999999999999999\u{663}"), None);
        assert_eq!(parse_long("1a\u{663}"), None);
    }
}
