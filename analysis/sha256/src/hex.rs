//! Reading lowercase hex, the form [`to_hex`](crate::to_hex) writes and
//! `sha256sum` prints.

/// The value of one lowercase hex digit. An uppercase digit has none:
/// the readers of digests and of the golden format take one spelling.
pub fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

/// Exactly `2 * N` lowercase hex digits as `N` bytes. A string of another
/// length, an uppercase digit or any other character is refused.
pub fn parse_hex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (o, pair) in out.iter_mut().zip(b.as_chunks::<2>().0) {
        *o = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::to_hex;

    #[test]
    fn the_sixteen_lowercase_digits_have_their_values_and_no_other_byte_has_one() {
        for (value, &c) in b"0123456789abcdef".iter().enumerate() {
            assert_eq!(hex_digit(c), Some(value as u8), "{}", c as char);
        }
        let with_a_value = (0..=u8::MAX).filter(|&c| hex_digit(c).is_some()).count();
        assert_eq!(with_a_value, 16);
        for c in *b"ABCDEFg/:`G x" {
            assert_eq!(hex_digit(c), None, "{}", c as char);
        }
    }

    #[test]
    fn hex_reads_back_what_to_hex_writes() {
        let every_byte: [u8; 256] = std::array::from_fn(|i| i as u8);
        assert_eq!(parse_hex::<256>(&to_hex(every_byte)), Some(every_byte));
        assert_eq!(parse_hex::<4>("000fa5ff"), Some([0x00, 0x0f, 0xa5, 0xff]));
        assert_eq!(parse_hex::<0>(""), Some([]));
    }

    #[test]
    fn hex_of_another_length_or_spelling_is_refused() {
        assert_eq!(parse_hex::<2>("00f"), None);
        assert_eq!(parse_hex::<2>("00fff"), None);
        assert_eq!(parse_hex::<2>("00ff00"), None);
        assert_eq!(parse_hex::<2>(""), None);
        assert_eq!(parse_hex::<2>("00FF"), None);
        assert_eq!(parse_hex::<2>("00fg"), None);
        assert_eq!(parse_hex::<2>("g0ff"), None);
        assert_eq!(parse_hex::<2>("+0ff"), None);
        assert_eq!(parse_hex::<2>("0xff"), None);
        // Four bytes that are two characters: the count is of bytes.
        assert_eq!(parse_hex::<2>("\u{e9}\u{e9}"), None);
    }
}
