//! What a check reports: a file, a line and a sentence.

use std::fmt;

/// One thing wrong with the manual, placed at a file and a line.
///
/// `file` is the path under the manual folder, with forward slashes, such
/// as `start/first-call.md`. `line` counts from 1; it is 0 when the
/// problem is about the file as a whole.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Problem {
    pub file: String,
    pub line: u32,
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}: {}", self.file, self.message)
        } else {
            write!(f, "{}:{}: {}", self.file, self.line, self.message)
        }
    }
}

/// A problem inside one file, before the file's name is attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Fault {
    pub line: u32,
    pub message: String,
}

impl Fault {
    pub(crate) fn new(line: u32, message: impl Into<String>) -> Fault {
        Fault { line, message: message.into() }
    }

    pub(crate) fn in_file(self, file: &str) -> Problem {
        Problem { file: file.to_owned(), line: self.line, message: self.message }
    }
}

/// Text with `&`, `<`, `>` and `"` written as entities, so it is safe as
/// element text and inside a double-quoted attribute.
pub(crate) fn escape(text: &str, out: &mut String) {
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
}

pub(crate) fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    escape(text, &mut out);
    out
}
