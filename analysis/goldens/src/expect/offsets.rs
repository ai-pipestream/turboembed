//! Both ways between UTF-8 byte offsets and UTF-16 unit indices of one
//! text, worked out once, so that converting every span of a golden is
//! linear in the text rather than a walk from its start per span.

/// The UTF-16 index of every character boundary of a text, and the byte
/// offset of every UTF-16 index that starts a character.
#[derive(Clone, Debug)]
pub struct Utf16Offsets {
    /// For each byte offset 0..=len: its UTF-16 index, `None` inside a character.
    unit_of_byte: Vec<Option<u32>>,
    /// For each UTF-16 index 0..=len16: its byte offset, `None` between the
    /// two halves of a pair.
    byte_of_unit: Vec<Option<u32>>,
}

impl Utf16Offsets {
    pub fn new(text: &str) -> Utf16Offsets {
        let mut unit_of_byte = vec![None; text.len() + 1];
        let mut byte_of_unit = Vec::with_capacity(text.len() + 1);
        let mut unit = 0u32;
        for (byte, c) in text.char_indices() {
            unit_of_byte[byte] = Some(unit);
            byte_of_unit.push(Some(byte as u32));
            if c.len_utf16() == 2 {
                byte_of_unit.push(None);
            }
            unit += c.len_utf16() as u32;
        }
        unit_of_byte[text.len()] = Some(unit);
        byte_of_unit.push(Some(text.len() as u32));
        Utf16Offsets { unit_of_byte, byte_of_unit }
    }

    /// The UTF-16 index of byte offset `byte`, or `None` when it is not a
    /// character boundary or is past the end.
    pub fn unit(&self, byte: u32) -> Option<u32> {
        self.unit_of_byte.get(byte as usize).copied().flatten()
    }

    /// The byte offset of UTF-16 index `unit`, or `None` when it falls
    /// between the halves of a pair or past the end.
    pub fn byte(&self, unit: u32) -> Option<u32> {
        self.byte_of_unit.get(unit as usize).copied().flatten()
    }

    /// The text's length in UTF-16 units.
    pub fn utf16_len(&self) -> u32 {
        (self.byte_of_unit.len() - 1) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_unicode::utf16::{byte_to_utf16, utf16_len, utf16_to_byte};

    #[test]
    fn the_tables_agree_with_the_walks_at_every_offset() {
        let text = "a\u{e9}\u{20ac}\u{1f600}b\u{1f600}";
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
        let empty = Utf16Offsets::new("");
        assert_eq!((empty.unit(0), empty.byte(0), empty.utf16_len()), (Some(0), Some(0), 0));
    }
}
