//! The part of an inline link after its text: `(destination "title")`.
//!
//! The destination is written bare, with balanced parentheses and no
//! spaces, or between angle brackets. The title is optional and sits in
//! single or double quotes. Backslash escapes are read in both.

/// The part of a link after its text: `(destination "title")`.
pub(crate) struct Tail {
    pub destination: String,
    pub title: Option<String>,
    /// Bytes from the `(` through the `)`.
    pub len: usize,
}

pub(crate) fn link_tail(rest: &str) -> Option<Tail> {
    let bytes = rest.as_bytes();
    let mut at = 1 + spaces(&bytes[1..]);
    let mut destination = String::new();
    if bytes.get(at) == Some(&b'<') {
        let end = rest[at + 1..].find(['>', '\n', '<'])?;
        if !rest[at + 1 + end..].starts_with('>') || rest[at + 1..at + 1 + end].contains(char::is_control) {
            return None;
        }
        destination.push_str(&rest[at + 1..at + 1 + end]);
        at += end + 2;
    } else {
        let mut depth = 0usize;
        while let Some(c) = rest[at..].chars().next() {
            match c {
                '\\' if bytes.get(at + 1).is_some_and(u8::is_ascii_punctuation) => {
                    destination.push(bytes[at + 1] as char);
                    at += 2;
                    continue;
                }
                '(' => depth += 1,
                ')' if depth == 0 => break,
                ')' => depth -= 1,
                c if c.is_whitespace() || c.is_control() => break,
                _ => {}
            }
            destination.push(c);
            at += c.len_utf8();
        }
    }
    let gap = spaces(&bytes[at..]);
    let mut title = None;
    if gap > 0 && matches!(bytes.get(at + gap), Some(b'"' | b'\'')) {
        let quote = bytes[at + gap];
        let from = at + gap + 1;
        let mut text = String::new();
        let mut i = from;
        loop {
            match *bytes.get(i)? {
                b'\\' if bytes.get(i + 1).is_some_and(u8::is_ascii_punctuation) => {
                    text.push(bytes[i + 1] as char);
                    i += 2;
                }
                b if b == quote => break,
                _ => {
                    let c = rest[i..].chars().next()?;
                    text.push(c);
                    i += c.len_utf8();
                }
            }
        }
        title = Some(text);
        at = i + 1;
    }
    at += spaces(&bytes[at..]);
    (bytes.get(at) == Some(&b')')).then_some(Tail { destination, title, len: at + 1 })
}

fn spaces(bytes: &[u8]) -> usize {
    bytes.iter().take_while(|&&b| matches!(b, b' ' | b'\t' | b'\n')).count()
}
