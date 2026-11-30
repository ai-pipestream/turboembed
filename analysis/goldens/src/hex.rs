//! Lowercase hex, as the golden format writes commits, digests and the
//! bits of an f64.

/// Bytes as lowercase hex, two digits each.
pub use turbo_sha256::to_hex;

/// Exactly `2 * N` lowercase hex digits as `N` bytes. Uppercase digits are
/// refused: the format writes lowercase only, so a file with uppercase
/// digits was not written by a conforming writer.
pub use turbo_sha256::parse_hex;

/// One lowercase hex digit's value.
pub(crate) use turbo_sha256::hex_digit as digit;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let bytes = [0x00, 0x0f, 0xa5, 0xff];
        assert_eq!(to_hex(bytes), "000fa5ff");
        assert_eq!(parse_hex::<4>("000fa5ff"), Some(bytes));
    }

    #[test]
    fn refuses_uppercase_wrong_length_and_other_characters() {
        assert_eq!(parse_hex::<2>("00FF"), None);
        assert_eq!(parse_hex::<2>("00f"), None);
        assert_eq!(parse_hex::<2>("00fff"), None);
        assert_eq!(parse_hex::<2>("00fg"), None);
        assert_eq!(parse_hex::<2>("+0ff"), None);
    }
}
