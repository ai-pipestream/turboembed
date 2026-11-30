//! Decimal integers read from the bytes of a text.

/// An `i32` written as an optional `+` or `-` and one or more ASCII
/// digits, with nothing before or after. `None` for anything else, a
/// value outside the range of an `i32` included. Leading zeros are
/// allowed.
#[inline]
pub fn parse_i32_ascii(bytes: &[u8]) -> Option<i32> {
    match ascii(bytes) {
        Ascii::Settled(value) => i32::try_from(value?).ok(),
        Ascii::Beyond { .. } => None,
    }
}

/// How far the ASCII bytes of a text settle the integer it holds.
pub(crate) enum Ascii {
    /// The whole answer: every byte read was ASCII, or the text was
    /// refused on the way.
    Settled(Option<i64>),
    /// The digits before the byte at `at`, the first above 0x7F, make
    /// `value`, held negatively.
    Beyond { negative: bool, value: i64, at: usize },
}

/// Reads the sign and the ASCII digits by the byte. A refusal settles
/// the text whatever follows: no later character undoes a character that
/// is no digit, or a value already out of the range of an `i64`.
#[inline]
pub(crate) fn ascii(bytes: &[u8]) -> Ascii {
    let (negative, start) = match bytes.first() {
        None => return Ascii::Settled(None),
        Some(b'-') => (true, 1),
        Some(b'+') => (false, 1),
        Some(_) => (false, 0),
    };
    if start == bytes.len() {
        return Ascii::Settled(None);
    }
    // Accumulate negatively, so that the most negative value parses.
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
}
