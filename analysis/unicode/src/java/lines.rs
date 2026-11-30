//! The lines `BufferedReader.readLine` returns.

/// The lines of a text as `BufferedReader.readLine` returns them: a line
/// ends at a line feed, a carriage return, or a carriage return followed
/// by a line feed, and the end is not part of the line. The text after
/// the last line end is a line when it is not empty, so a line end at the
/// very end of the text starts no empty line. U+000B, U+000C, U+0085,
/// U+2028 and U+2029 end no line.
///
/// `tests/lines.rs` checks this contract exhaustively over short inputs.
#[derive(Clone, Debug)]
pub struct Lines<'a> {
    text: &'a str,
    at: usize,
    number: usize,
}

impl<'a> Lines<'a> {
    /// The lines of `text`.
    #[inline]
    pub fn new(text: &'a str) -> Lines<'a> {
        Lines { text, at: 0, number: 0 }
    }

    /// The text not yet returned.
    #[inline]
    pub fn rest(&self) -> &'a str {
        &self.text[self.at..]
    }

    /// The byte offset in the text of what is not yet returned: where the
    /// line the next call returns starts.
    #[inline]
    pub fn offset(&self) -> usize {
        self.at
    }

    /// The one-based number of the line returned last, 0 before the first.
    #[inline]
    pub fn line_number(&self) -> usize {
        self.number
    }
}

impl<'a> Iterator for Lines<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        let rest = &self.text.as_bytes()[self.at..];
        if rest.is_empty() {
            return None;
        }
        let start = self.at;
        let (len, end_len) = match rest.iter().position(|&b| b == b'\n' || b == b'\r') {
            None => (rest.len(), 0),
            Some(i) if rest[i] == b'\r' && rest.get(i + 1) == Some(&b'\n') => (i, 2),
            Some(i) => (i, 1),
        };
        self.at = start + len + end_len;
        self.number += 1;
        // A line feed and a carriage return are one byte each and no part
        // of a longer character, so both ends are character boundaries.
        Some(&self.text[start..start + len])
    }
}

/// [`Lines::new`], for a `for` loop.
#[inline]
pub fn lines(text: &str) -> Lines<'_> {
    Lines::new(text)
}
