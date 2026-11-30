//! Both ways between UTF-8 byte offsets and UTF-16 unit indices of one
//! text, on the shared checkpoint table ([`OffsetTable`]): no table at all
//! for ASCII text, one checkpoint per 256 bytes otherwise, so converting
//! every span of a golden is linear in the text and a few spans of a large
//! text cost next to nothing.

use turbo_analysis::{OffsetTable, Utf16Offset};

/// A text and its checkpoint table.
#[derive(Clone, Debug)]
pub struct Utf16Offsets<'t> {
    text: &'t str,
    table: OffsetTable,
}

impl<'t> Utf16Offsets<'t> {
    pub fn new(text: &'t str) -> Utf16Offsets<'t> {
        Utf16Offsets { text, table: OffsetTable::build(text) }
    }

    /// The UTF-16 index of byte offset `byte`, or `None` when it is not a
    /// character boundary or is past the end.
    pub fn unit(&self, byte: u32) -> Option<u32> {
        self.text.is_char_boundary(byte as usize).then(|| self.table.to_utf16(self.text, byte).0)
    }

    /// The byte offset of UTF-16 index `unit`, or `None` when it falls
    /// between the halves of a pair or past the end.
    pub fn byte(&self, unit: u32) -> Option<u32> {
        self.table.from_utf16(self.text, Utf16Offset(unit)).ok()
    }

    /// The text's length in UTF-16 units.
    pub fn utf16_len(&self) -> u32 {
        self.table.utf16_len().0
    }

    /// How many checkpoints the table keeps: none for ASCII text.
    pub fn checkpoints(&self) -> usize {
        self.table.checkpoints()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_unicode::utf16::{byte_to_utf16, utf16_len, utf16_to_byte};

    #[test]
    fn the_tables_agree_with_the_walks_at_every_offset() {
        // Long enough to cross several checkpoints, with characters of every
        // width straddling them.
        let text = "a\u{e9}\u{20ac}\u{1f600}b\u{1f600}".repeat(60);
        for text in [text.as_str(), "a\u{e9}\u{20ac}\u{1f600}b\u{1f600}", "plain ascii"] {
            let o = Utf16Offsets::new(text);
            assert_eq!(o.utf16_len() as usize, utf16_len(text));
            for b in 0..=text.len() + 2 {
                assert_eq!(
                    o.unit(b as u32),
                    byte_to_utf16(text, b).filter(|_| b <= text.len()).map(|u| u as u32),
                    "byte {b}"
                );
            }
            for u in 0..=utf16_len(text) + 2 {
                assert_eq!(o.byte(u as u32), utf16_to_byte(text, u).map(|b| b as u32), "unit {u}");
            }
        }
        let empty = Utf16Offsets::new("");
        assert_eq!((empty.unit(0), empty.byte(0), empty.utf16_len()), (Some(0), Some(0), 0));
        assert_eq!(empty.byte(u32::MAX), None);
    }

    #[test]
    fn a_large_text_keeps_no_dense_table() {
        // A dense entry per byte would cost far more memory than the text
        // itself for one span of a large source. ASCII needs no checkpoint,
        // as bytes and units coincide; other text keeps one per 256 bytes,
        // so the count is the length over 256, plus one for a final
        // partial block, and memory stays a small fraction of the text.
        let ascii = "a".repeat(8 << 20);
        let o = Utf16Offsets::new(&ascii);
        assert_eq!((o.checkpoints(), o.unit(1), o.byte(1)), (0, Some(1), Some(1)));
        let wide = "\u{e9}".repeat(1 << 20);
        let o = Utf16Offsets::new(&wide);
        let n = o.checkpoints();
        assert!((wide.len() / 256..=wide.len() / 256 + 1).contains(&n), "{n} checkpoints");
        assert_eq!((o.unit(2), o.byte(1), o.unit(1)), (Some(1), Some(2), None));
    }
}
