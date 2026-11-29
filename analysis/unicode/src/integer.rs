//! Decimal integers read from the bytes of a text.

/// An `i32` written as an optional `+` or `-` and one or more ASCII
/// digits, with nothing before or after. `None` for anything else, a
/// value outside the range of an `i32` included. Leading zeros are
/// allowed.
#[inline]
pub fn parse_i32_ascii(bytes: &[u8]) -> Option<i32> {
    i32::try_from(parse_i64_ascii(bytes)?).ok()
}

/// As [`parse_i32_ascii`], for the range of an `i64`.
#[inline]
pub fn parse_i64_ascii(bytes: &[u8]) -> Option<i64> {
    let (negative, digits) = match bytes.split_first()? {
        (b'-', rest) => (true, rest),
        (b'+', rest) => (false, rest),
        _ => (false, bytes),
    };
    if digits.is_empty() {
        return None;
    }
    // Accumulate negatively, so that the most negative value parses.
    let mut value: i64 = 0;
    for &byte in digits {
        // A byte below `0` wraps far above 9, as does every byte above `9`.
        let digit = byte.wrapping_sub(b'0');
        if digit > 9 {
            return None;
        }
        value = value.checked_mul(10)?.checked_sub(i64::from(digit))?;
    }
    if negative { Some(value) } else { value.checked_neg() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sign_and_ascii_digits_in_range_read() {
        assert_eq!(parse_i32_ascii(b"0"), Some(0));
        assert_eq!(parse_i32_ascii(b"-0"), Some(0));
        assert_eq!(parse_i32_ascii(b"+7"), Some(7));
        assert_eq!(parse_i32_ascii(b"-12"), Some(-12));
        assert_eq!(parse_i32_ascii(b"00012"), Some(12));
        assert_eq!(parse_i32_ascii(b"2147483647"), Some(i32::MAX));
        assert_eq!(parse_i32_ascii(b"-2147483648"), Some(i32::MIN));
        assert_eq!(parse_i32_ascii(b"0000000000000000000000002147483647"), Some(i32::MAX));
    }

    #[test]
    fn anything_else_is_refused() {
        for text in ["", "+", "-", "--5", "+-5", "5-", " 5", "5 ", "1a", "a1", "1.0", "1e3", "0x10", "1_000"] {
            assert_eq!(parse_i32_ascii(text.as_bytes()), None, "{text:?}");
        }
        // The characters beside the digits in ASCII: `/` before `0`, `:` after `9`.
        for text in ["/", "1/", ":", "1:", ":1"] {
            assert_eq!(parse_i32_ascii(text.as_bytes()), None, "{text:?}");
        }
        assert_eq!(parse_i32_ascii(b"2147483648"), None);
        assert_eq!(parse_i32_ascii(b"-2147483649"), None);
        assert_eq!(parse_i32_ascii(b"9223372036854775808"), None);
        assert_eq!(parse_i32_ascii(b"99999999999999999999"), None);
        assert_eq!(parse_i32_ascii(b"5\0"), None);
    }

    #[test]
    fn a_digit_of_another_script_is_refused() {
        assert_eq!(parse_i32_ascii("\u{661}\u{662}".as_bytes()), None);
        assert_eq!(parse_i32_ascii("1\u{662}".as_bytes()), None);
        assert_eq!(parse_i32_ascii("\u{ff13}".as_bytes()), None);
        assert_eq!(parse_i32_ascii(&[b'1', 0xC0, 0xB2]), None);
    }

    #[test]
    fn the_wide_parser_reads_the_whole_range_of_an_i64() {
        assert_eq!(parse_i64_ascii(b"2147483648"), Some(2_147_483_648));
        assert_eq!(parse_i64_ascii(b"-00012"), Some(-12));
        assert_eq!(parse_i64_ascii(b"9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_i64_ascii(b"+9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_i64_ascii(b"-9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_i64_ascii(b"9223372036854775808"), None);
        assert_eq!(parse_i64_ascii(b"-9223372036854775809"), None);
        assert_eq!(parse_i64_ascii(b"92233720368547758070"), None);
        for text in ["", "+", "-", "++1", "1 ", "1a", "1.0", "\u{663}\u{660}", "1\u{ff12}", "\u{1d7cf}"] {
            assert_eq!(parse_i64_ascii(text.as_bytes()), None, "{text:?}");
        }
    }
}
