//! The number parsing of the dictionary readers: integers in radix 10
//! and 16, read after the Unicode `White_Space` around a field is
//! trimmed.

use turbo_unicode::integer::parse_i32_ascii;

/// An integer in radix 10 or 16: an optional `+` or `-` (not alone), then
/// one or more ASCII digits of the radix, within the range of an `i32`.
/// In radix 16 the letters `a` to `f` count in either case. The digits
/// and letters of other scripts, fullwidth ones included, are refused.
pub(crate) fn parse_int(s: &str, radix: u32) -> Option<i32> {
    debug_assert!(radix == 10 || radix == 16);
    if radix == 10 {
        return parse_i32_ascii(s.as_bytes());
    }
    let (negative, digits) = match s.as_bytes().split_first()? {
        (b'-', rest) => (true, rest),
        (b'+', rest) => (false, rest),
        _ => (false, s.as_bytes()),
    };
    if digits.is_empty() {
        return None;
    }
    // Accumulate negatively, so that the most negative value is reachable.
    let mut value: i32 = 0;
    for &byte in digits {
        // A byte above 0x7F is a Latin-1 letter or sign as a `char`, never
        // a digit.
        let digit = char::from(byte).to_digit(16)?;
        value = value.checked_mul(16)?.checked_sub(digit as i32)?;
    }
    if negative { Some(value) } else { value.checked_neg() }
}

/// `s.substring(2)` of a Java string: what is left after the first two
/// UTF-16 code units, or `None` when `s` has fewer than two units or the
/// second unit is the first half of a surrogate pair (the rest would then
/// start with a lone low surrogate, which no number holds).
pub(crate) fn after_two_units(s: &str) -> Option<&str> {
    let mut units = 0;
    for (i, c) in s.char_indices() {
        if units == 2 {
            return Some(&s[i..]);
        }
        units += c.len_utf16();
        if units > 2 {
            return None;
        }
    }
    (units == 2).then_some("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal() {
        assert_eq!(parse_int("42", 10), Some(42));
        assert_eq!(parse_int("+42", 10), Some(42));
        assert_eq!(parse_int("-42", 10), Some(-42));
        assert_eq!(parse_int("007", 10), Some(7));
        assert_eq!(parse_int("2147483647", 10), Some(i32::MAX));
        assert_eq!(parse_int("-2147483648", 10), Some(i32::MIN));
        assert_eq!(parse_int("2147483648", 10), None);
        assert_eq!(parse_int("-2147483649", 10), None);
        for bad in ["", "+", "-", "1a", "a", "1.0", "++1", " 1", "1 ", "0x10"] {
            assert_eq!(parse_int(bad, 10), None, "{bad:?}");
        }
        // The digits of other scripts are not digits here.
        for bad in ["\u{ff11}\u{ff12}", "\u{663}\u{660}", "1\u{ff12}", "\u{1d7cf}"] {
            assert_eq!(parse_int(bad, 10), None, "{bad:?}");
        }
        // Letters are not decimal digits, fullwidth or not.
        assert_eq!(parse_int("a", 10), None);
        assert_eq!(parse_int("\u{ff21}", 10), None);
    }

    #[test]
    fn hexadecimal() {
        assert_eq!(parse_int("3041", 16), Some(0x3041));
        assert_eq!(parse_int("fFaA", 16), Some(0xFFAA));
        assert_eq!(parse_int("+10", 16), Some(16));
        assert_eq!(parse_int("-1", 16), Some(-1));
        assert_eq!(parse_int("7fffffff", 16), Some(i32::MAX));
        assert_eq!(parse_int("80000000", 16), None);
        assert_eq!(parse_int("-80000000", 16), Some(i32::MIN));
        assert_eq!(parse_int("-80000001", 16), None);
        // Fullwidth letters and digits, and the digits of other scripts,
        // are refused, alone or after an ASCII digit.
        for bad in ["\u{ff21}\u{ff46}", "\u{ff10}\u{ff11}", "1\u{ff11}", "a\u{663}", "\u{ff27}", "\u{e9}"] {
            assert_eq!(parse_int(bad, 16), None, "{bad:?}");
        }
        for bad in ["", "+", "-", "g", "1g", "0x10", " 1", "1 ", "1.0"] {
            assert_eq!(parse_int(bad, 16), None, "{bad:?}");
        }
    }

    #[test]
    fn substring_two() {
        assert_eq!(after_two_units("0x41"), Some("41"));
        assert_eq!(after_two_units("0x"), Some(""));
        assert_eq!(after_two_units("0"), None);
        assert_eq!(after_two_units(""), None);
        // A supplementary character is the two units.
        assert_eq!(after_two_units("\u{1f600}41"), Some("41"));
        // The cut falls inside a pair.
        assert_eq!(after_two_units("a\u{1f600}41"), None);
        assert_eq!(after_two_units("ab\u{1f600}"), Some("\u{1f600}"));
    }
}
