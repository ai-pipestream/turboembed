//! Rust and proto source as tokens with their byte offsets, for finding
//! the item an excerpt quotes.
//!
//! Comments and string literals are dropped, so a brace or a keyword
//! inside one is never taken for code. This is not a parser: a number is
//! a word, and every punctuation character is a token of its own. That
//! is enough to find where an item starts and where its body closes.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lang {
    Rust,
    Proto,
}

impl Lang {
    /// The language of a file, by its ending.
    pub(crate) fn of(path: &str) -> Option<Lang> {
        if path.ends_with(".rs") {
            Some(Lang::Rust)
        } else if path.ends_with(".proto") {
            Some(Lang::Proto)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Token<'a> {
    pub text: &'a str,
    /// Byte offset of the token in the source.
    pub at: usize,
    /// An identifier, keyword or number; otherwise one punctuation
    /// character.
    pub word: bool,
}

impl Token<'_> {
    pub(crate) fn is(&self, punct: char) -> bool {
        !self.word && self.text.starts_with(punct)
    }
}

fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

pub(crate) fn tokens(text: &str, lang: Lang) -> Vec<Token<'_>> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        let len = if c.is_whitespace() {
            c.len_utf8()
        } else if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if rest.starts_with("/*") {
            block_comment(rest, lang == Lang::Rust)
        } else if let Some(len) = raw_string(rest).filter(|_| lang == Lang::Rust) {
            len
        } else if c == '"' || (c == '\'' && lang == Lang::Proto) {
            quoted(rest, c)
        } else if c == '\'' {
            character(rest)
        } else if word_char(c) {
            let len = rest.find(|c| !word_char(c)).unwrap_or(rest.len());
            out.push(Token { text: &rest[..len], at, word: true });
            len
        } else {
            out.push(Token { text: &rest[..c.len_utf8()], at, word: false });
            c.len_utf8()
        };
        at += len;
    }
    out
}

/// The length of the block comment `rest` starts with. Rust's nest.
fn block_comment(rest: &str, nests: bool) -> usize {
    let (mut depth, mut at) = (1usize, 2);
    while depth > 0 && at < rest.len() {
        let open = rest[at..].find("/*").filter(|_| nests);
        match (open, rest[at..].find("*/")) {
            (Some(open), Some(close)) if open < close => (depth, at) = (depth + 1, at + open + 2),
            (_, Some(close)) => (depth, at) = (depth - 1, at + close + 2),
            _ => at = rest.len(),
        }
    }
    at
}

/// The length of the raw string `rest` starts with: `r"..."`,
/// `r#"..."#`, and the same after `b` or `c`.
fn raw_string(rest: &str) -> Option<usize> {
    let prefix = ["br", "cr", "r"].into_iter().find(|p| rest.starts_with(p))?;
    let after = &rest[prefix.len()..];
    let hashes = after.len() - after.trim_start_matches('#').len();
    let body = after[hashes..].strip_prefix('"')?;
    let close = format!("\"{}", "#".repeat(hashes));
    let end = body.find(&close).map_or(body.len(), |end| end + close.len());
    Some(prefix.len() + hashes + 1 + end)
}

/// The length of the string `rest` starts with, quotes included.
fn quoted(rest: &str, quote: char) -> usize {
    let mut chars = rest.char_indices().skip(1);
    while let Some((at, c)) = chars.next() {
        if c == '\\' {
            chars.next();
        } else if c == quote {
            return at + 1;
        }
    }
    rest.len()
}

/// The length of what a `'` starts in Rust: a character literal such as
/// `'x'` or `'\n'`, or only the quote of a lifetime, whose name is then
/// read as a word.
fn character(rest: &str) -> usize {
    let mut chars = rest[1..].char_indices();
    match chars.next() {
        Some((_, '\\')) => {
            chars.next();
            chars.find(|&(_, c)| c == '\'').map_or(rest.len(), |(at, _)| at + 2)
        }
        Some(_) => match chars.next() {
            Some((at, '\'')) => at + 2,
            _ => 1,
        },
        None => 1,
    }
}
