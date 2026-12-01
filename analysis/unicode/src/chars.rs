//! Character helpers: the ASCII classification used by frequency
//! segmentation, and the byte order mark a text file may start with.

/// U+FEFF, which spreadsheet and Windows editors write at the start of a
/// UTF-8 file.
pub const BYTE_ORDER_MARK: char = '\u{feff}';

/// `c` is an ASCII letter or digit.
#[inline]
pub fn is_ascii_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

/// `text` without one leading byte order mark, so a file reads the same
/// with and without it. `str::trim` keeps the mark, since U+FEFF is not
/// whitespace. A mark anywhere else is text and stays.
#[inline]
pub fn strip_byte_order_mark(text: &str) -> &str {
    text.strip_prefix(BYTE_ORDER_MARK).unwrap_or(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_leading_mark_is_stripped() {
        assert_eq!(strip_byte_order_mark("\u{feff}a\tb"), "a\tb");
        assert_eq!(strip_byte_order_mark("a\tb"), "a\tb");
        assert_eq!(strip_byte_order_mark("\u{feff}\u{feff}a"), "\u{feff}a");
        assert_eq!(strip_byte_order_mark("a\u{feff}b"), "a\u{feff}b");
        assert_eq!(strip_byte_order_mark(""), "");
    }
}
