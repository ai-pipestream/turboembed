//! Where words part among the letters, digits, blanks, commas and full stops of
//! ASCII. That is most of any text, and needs no table of Unicode.

/// Whether a word ends or starts at byte `at` of `text`, between the characters
/// `p` and `c`, by the rules of UAX #29 that the name of each line gives.
/// `None` leaves it to all of them.
#[inline]
pub(super) fn boundary(text: &[u8], at: usize, p: char, c: char) -> Option<bool> {
    let digit = |at: usize| text.get(at).is_some_and(u8::is_ascii_digit);
    match (p, c) {
        // WB5, WB8 to WB10.
        _ if p.is_ascii_alphanumeric() && c.is_ascii_alphanumeric() => Some(false),
        // WB999.
        (' ', _) if c.is_ascii_alphanumeric() => Some(true),
        (_, ' ') if p.is_ascii_alphanumeric() => Some(true),
        // WB11 and WB12.
        (',' | '.', '0'..='9') if at > 1 && digit(at - 2) => Some(false),
        ('0'..='9', ',' | '.') if digit(at + 1) => Some(false),
        _ => None,
    }
}
