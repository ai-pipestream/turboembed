//! Inline Markdown: emphasis, strong, links, images, code spans and line
//! breaks, written as HTML.
//!
//! The subset is strict on purpose. Where CommonMark would quietly fall
//! back to literal text (a `*` that opens emphasis and is never closed, a
//! code span with no closing backticks), this module refuses, and says
//! how to write the literal. A lesson then never renders one way here and
//! another way on GitHub.

use crate::destination::link_tail;
use crate::emphasis::{self, Delim, Item};
use crate::github;
use crate::problem::escape;

/// Something refused, at a byte offset of the text that was given.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Refused {
    pub offset: usize,
    pub message: String,
}

impl Refused {
    pub(crate) fn new(offset: usize, message: impl Into<String>) -> Refused {
        Refused { offset, message: message.into() }
    }
}

/// Turns a link or image destination, as written, into the address the
/// page uses. It is given the byte offset of the link, the destination
/// and whether this is an image. `Err` carries the reason the
/// destination is refused.
pub(crate) type Resolve<'r> = &'r mut dyn FnMut(usize, &str, bool) -> Result<String, String>;

/// One piece of inline content.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Node {
    Text(String),
    Code(String),
    Break,
    Em(Vec<Node>),
    Strong(Vec<Node>),
    Link { href: String, title: Option<String>, kids: Vec<Node> },
    Image { src: String, alt: String, title: Option<String> },
}

/// Rendered inline content: the HTML, and the same content as plain text
/// (what a heading's id and an image's alt text are made from).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Inline {
    pub html: String,
    pub plain: String,
}

/// Renders `text`, the content of one paragraph, heading or table cell.
/// `table` is set for a table cell, where `\|` inside code is a pipe.
pub(crate) fn render(text: &str, table: bool, resolve: Resolve<'_>) -> Result<Inline, Refused> {
    let mut parser = Parser { text, table, resolve, in_link: false, in_alt: false };
    let nodes = parser.parse(0, text.len())?;
    let mut out = Inline::default();
    write(&nodes, &mut out);
    Ok(out)
}

fn write(nodes: &[Node], out: &mut Inline) {
    for node in nodes {
        match node {
            Node::Text(text) => {
                escape(text, &mut out.html);
                out.plain.push_str(text);
            }
            Node::Code(code) => {
                out.html.push_str("<code>");
                escape(code, &mut out.html);
                out.html.push_str("</code>");
                out.plain.push_str(code);
            }
            Node::Break => {
                out.html.push_str("<br>\n");
                out.plain.push(' ');
            }
            Node::Em(kids) => wrap("em", kids, out),
            Node::Strong(kids) => wrap("strong", kids, out),
            Node::Link { href, title, kids } => {
                out.html.push_str("<a href=\"");
                escape(href, &mut out.html);
                out.html.push('"');
                title_attribute(title, &mut out.html);
                out.html.push('>');
                write(kids, out);
                out.html.push_str("</a>");
            }
            Node::Image { src, alt, title } => {
                out.html.push_str("<img src=\"");
                escape(src, &mut out.html);
                out.html.push_str("\" alt=\"");
                escape(alt, &mut out.html);
                out.html.push('"');
                title_attribute(title, &mut out.html);
                out.html.push('>');
                out.plain.push_str(alt);
            }
        }
    }
}

fn wrap(tag: &str, kids: &[Node], out: &mut Inline) {
    out.html.push('<');
    out.html.push_str(tag);
    out.html.push('>');
    write(kids, out);
    out.html.push_str("</");
    out.html.push_str(tag);
    out.html.push('>');
}

fn title_attribute(title: &Option<String>, html: &mut String) {
    if let Some(title) = title {
        html.push_str(" title=\"");
        escape(title, html);
        html.push('"');
    }
}

struct Parser<'a, 'r> {
    text: &'a str,
    table: bool,
    resolve: Resolve<'r>,
    in_link: bool,
    /// Inside an image's text, where GitHub links no bare address.
    in_alt: bool,
}

impl Parser<'_, '_> {
    /// The nodes of `text[from..to]`.
    fn parse(&mut self, from: usize, to: usize) -> Result<Vec<Node>, Refused> {
        let bytes = self.text.as_bytes();
        let mut items: Vec<Item> = Vec::new();
        let mut text = String::new();
        let mut marks = Vec::new();
        let mut at = from;
        while at < to {
            match bytes[at] {
                b'\\' if at + 1 < to && bytes[at + 1].is_ascii_punctuation() => {
                    // GitHub finds an e-mail address after escapes are gone.
                    if bytes[at + 1] == b'@'
                        && !self.in_link
                        && !self.in_alt
                        && let Some(refused) = github::bare_email(&self.text[..to], at)
                    {
                        return Err(refused);
                    }
                    text.push(bytes[at + 1] as char);
                    at += 2;
                }
                b'\\' if at + 1 < to && bytes[at + 1] == b'\n' => {
                    flush(&mut text, &mut items);
                    items.push(Item::Node(Node::Break));
                    at = self.line_start(at + 2, to);
                }
                b'\n' => {
                    let kept = text.trim_end_matches(' ').len();
                    let hard = text.len() - kept >= 2;
                    text.truncate(kept);
                    if hard {
                        flush(&mut text, &mut items);
                        items.push(Item::Node(Node::Break));
                    } else {
                        text.push('\n');
                    }
                    at = self.line_start(at + 1, to);
                }
                b'`' => {
                    flush(&mut text, &mut items);
                    let (code, end) = self.code_span(at, to)?;
                    items.push(Item::Node(Node::Code(code)));
                    at = end;
                }
                c @ (b'*' | b'_') => {
                    flush(&mut text, &mut items);
                    let len = bytes[at..to].iter().take_while(|&&b| b == c).count();
                    items.push(Item::Delim(self.delimiter(c, at, len)));
                    at += len;
                }
                b'!' if at + 1 < to && bytes[at + 1] == b'[' => match self.bracket(at + 1, to, true)? {
                    Some((node, end)) => {
                        flush(&mut text, &mut items);
                        items.push(Item::Node(node));
                        at = end;
                    }
                    None => {
                        text.push('!');
                        at += 1;
                    }
                },
                b'[' => match self.bracket(at, to, false)? {
                    Some((node, end)) => {
                        flush(&mut text, &mut items);
                        items.push(Item::Node(node));
                        at = end;
                    }
                    None => {
                        text.push('[');
                        at += 1;
                    }
                },
                b'<' => match self.angle(at, to)? {
                    Some((node, end)) => {
                        flush(&mut text, &mut items);
                        items.push(Item::Node(node));
                        at = end;
                    }
                    None => {
                        text.push('<');
                        at += 1;
                    }
                },
                c @ (b'~' | b'$') => {
                    let len = bytes[at..to].iter().take_while(|&&b| b == c).count();
                    marks.push(github::mark(self.text, at, len));
                    text.push_str(&self.text[at..at + len]);
                    at += len;
                }
                b'h' | b'w' if !self.in_link && !self.in_alt => {
                    if let Some(refused) = github::bare_link(&self.text[..to], at) {
                        return Err(refused);
                    }
                    text.push(bytes[at] as char);
                    at += 1;
                }
                b'@' if !self.in_link && !self.in_alt => {
                    if let Some(refused) = github::bare_email(&self.text[..to], at) {
                        return Err(refused);
                    }
                    text.push('@');
                    at += 1;
                }
                b':' => {
                    if let Some(refused) = github::shortcode(&self.text[..to], at) {
                        return Err(refused);
                    }
                    text.push(':');
                    at += 1;
                }
                b'&' => {
                    if entity(&self.text[at..to]) {
                        return Err(Refused::new(
                            at,
                            "an entity reference: write the character itself, or `\\&` for a literal ampersand",
                        ));
                    }
                    text.push('&');
                    at += 1;
                }
                _ => {
                    let c = self.text[at..].chars().next().unwrap();
                    text.push(c);
                    at += c.len_utf8();
                }
            }
        }
        flush(&mut text, &mut items);
        github::pairs(&marks)?;
        emphasis::resolve(items)
    }

    /// Where the next line's content starts: its leading spaces and tabs
    /// are not content.
    fn line_start(&self, at: usize, to: usize) -> usize {
        let rest = &self.text.as_bytes()[at..to];
        at + rest.iter().take_while(|&&b| b == b' ' || b == b'\t').count()
    }

    /// A run of `*` or `_` with what it may do, by CommonMark's flanking
    /// rules. The characters on both sides are read from the whole text,
    /// so a run at the start of a link's text sees the bracket before it.
    fn delimiter(&self, ch: u8, at: usize, len: usize) -> Delim {
        let before = self.text[..at].chars().next_back().unwrap_or(' ');
        let after = self.text[at + len..].chars().next().unwrap_or(' ');
        let left = !after.is_whitespace() && (!punctuation(after) || before.is_whitespace() || punctuation(before));
        let right = !before.is_whitespace() && (!punctuation(before) || after.is_whitespace() || punctuation(after));
        let (open, close) = if ch == b'_' {
            (left && (!right || punctuation(before)), right && (!left || punctuation(after)))
        } else {
            (left, right)
        };
        Delim { ch, len, open, close, at }
    }

    /// The code span that opens at `at`: its text and where it ends.
    fn code_span(&self, at: usize, to: usize) -> Result<(String, usize), Refused> {
        let bytes = self.text.as_bytes();
        let width = bytes[at..to].iter().take_while(|&&b| b == b'`').count();
        let from = at + width;
        let Some(close) = closing_ticks(bytes, from, to, width) else {
            return Err(Refused::new(
                at,
                "a code span that is never closed: close it with the same number of backticks, or write `\\`` for a literal backtick",
            ));
        };
        let raw = &self.text[from..close];
        if self.table && unescaped_pipe(raw) {
            return Err(Refused::new(
                from,
                "a `|` inside code in a table cell: write `\\|`, or GitHub splits the cell there",
            ));
        }
        let mut code = String::with_capacity(raw.len());
        for (n, line) in raw.split('\n').enumerate() {
            // A line break inside the span reads as one space, and the
            // indentation of a continued line is the paragraph's.
            if n > 0 {
                code.push(' ');
            }
            code.push_str(if n > 0 { line.trim_start_matches([' ', '\t']) } else { line });
        }
        if self.table {
            code = code.replace("\\|", "|");
        }
        if code.starts_with(' ') && code.ends_with(' ') && code.bytes().any(|b| b != b' ') {
            code = code[1..code.len() - 1].to_owned();
        }
        Ok((code, close + width))
    }

    /// The link or image whose `[` is at `open`, when the bracket is one:
    /// `[text](destination "title")`. A bracket that is not a link is
    /// literal text, and the caller writes it.
    fn bracket(&mut self, open: usize, to: usize, image: bool) -> Result<Option<(Node, usize)>, Refused> {
        let bytes = self.text.as_bytes();
        let Some(close) = self.closing_bracket(open, to) else { return Ok(None) };
        match bytes.get(close + 1).filter(|_| close + 1 < to) {
            Some(b'(') => {}
            Some(b'[') => {
                return Err(Refused::new(
                    open,
                    "a reference link: write the destination inline, as `[text](destination)`",
                ));
            }
            _ => return Ok(None),
        }
        let start = if image { open - 1 } else { open };
        let Some(tail) = link_tail(&self.text[close + 1..to]) else {
            return Err(Refused::new(
                start,
                "a link whose destination does not close: write `[text](destination)`, or `\\[` for a literal bracket",
            ));
        };
        if tail.destination.is_empty() {
            return Err(Refused::new(start, "a link with no destination"));
        }
        let href = (self.resolve)(start, &tail.destination, image).map_err(|why| Refused::new(start, why))?;
        let end = close + 1 + tail.len;
        if image {
            let mut alt = Inline::default();
            let outer = std::mem::replace(&mut self.in_alt, true);
            let nodes = self.parse(open + 1, close);
            self.in_alt = outer;
            write(&nodes?, &mut alt);
            if alt.plain.trim().is_empty() {
                return Err(Refused::new(start, "an image with no text: say in the brackets what the image shows"));
            }
            return Ok(Some((Node::Image { src: href, alt: alt.plain, title: tail.title }, end)));
        }
        if self.in_link {
            return Err(Refused::new(start, "a link inside a link's text"));
        }
        self.in_link = true;
        let kids = self.parse(open + 1, close);
        self.in_link = false;
        Ok(Some((Node::Link { href, title: tail.title, kids: kids? }, end)))
    }

    /// The `]` that closes the `[` at `open`. Escapes and code spans are
    /// stepped over, and brackets inside nest.
    fn closing_bracket(&self, open: usize, to: usize) -> Option<usize> {
        let bytes = self.text.as_bytes();
        let mut depth = 0usize;
        let mut at = open + 1;
        while at < to {
            match bytes[at] {
                b'\\' => at += 1,
                b'`' => {
                    let width = bytes[at..to].iter().take_while(|&&b| b == b'`').count();
                    at = closing_ticks(bytes, at + width, to, width).unwrap_or(at) + width - 1;
                }
                b'[' => depth += 1,
                b']' if depth == 0 => return Some(at),
                b']' => depth -= 1,
                _ => {}
            }
            at += 1;
        }
        None
    }

    /// What a `<` at `at` starts: an autolink, raw HTML (refused), or
    /// nothing, in which case it is a literal `<`.
    fn angle(&mut self, at: usize, to: usize) -> Result<Option<(Node, usize)>, Refused> {
        let rest = &self.text[at + 1..to];
        let end = rest.find(|c: char| c == '>' || c.is_whitespace() || c == '<');
        if let Some(end) = end.filter(|&end| rest[end..].starts_with('>')) {
            let inside = &rest[..end];
            // `<name@example.com>` is a link to the address, as on GitHub.
            let mail = inside.find('@').is_some_and(|sign| github::email(inside, sign) == Some(inside));
            if mail || crate::links::outside(inside).is_some() {
                let destination = if mail { format!("mailto:{inside}") } else { inside.to_owned() };
                let href = (self.resolve)(at, &destination, false).map_err(|why| Refused::new(at, why))?;
                let node = Node::Link { href, title: None, kids: vec![Node::Text(inside.to_owned())] };
                return Ok(Some((node, at + 1 + end + 1)));
            }
        }
        // A tag needs its `>`: without one, GitHub shows the bracket.
        if rest.starts_with(|c: char| c.is_ascii_alphabetic() || matches!(c, '/' | '!' | '?')) && rest.contains('>') {
            return Err(Refused::new(
                at,
                "raw HTML: lessons are Markdown only. Write `\\<` for a literal angle bracket, or put code in backticks",
            ));
        }
        Ok(None)
    }
}

fn flush(text: &mut String, items: &mut Vec<Item>) {
    if !text.is_empty() {
        items.push(Item::Node(Node::Text(std::mem::take(text))));
    }
}

/// Punctuation for the flanking rules: anything that is neither a letter,
/// a digit nor white space.
fn punctuation(c: char) -> bool {
    !c.is_alphanumeric() && !c.is_whitespace()
}

/// Where the run of exactly `width` backticks that closes a code span
/// starts, searching `bytes[from..to]`.
fn closing_ticks(bytes: &[u8], from: usize, to: usize, width: usize) -> Option<usize> {
    let mut at = from;
    while at < to {
        if bytes[at] == b'`' {
            let run = bytes[at..to].iter().take_while(|&&b| b == b'`').count();
            if run == width {
                return Some(at);
            }
            at += run;
        } else {
            at += 1;
        }
    }
    None
}

/// Whether `code` holds a `|` that is not escaped: one after an odd
/// run of backslashes is, as GitHub reads `\\` as one backslash.
fn unescaped_pipe(code: &str) -> bool {
    let bytes = code.as_bytes();
    (0..bytes.len()).any(|i| bytes[i] == b'|' && bytes[..i].iter().rev().take_while(|&&b| b == b'\\').count() % 2 == 0)
}

/// Whether `rest`, which starts with `&`, starts with an entity
/// reference such as `&amp;`, `&#38;` or `&#x26;`.
fn entity(rest: &str) -> bool {
    let body = &rest[1..];
    let Some(end) = body.find(';') else { return false };
    let name = &body[..end];
    let name = name.strip_prefix('#').unwrap_or(name);
    !name.is_empty() && name.len() <= 32 && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

#[cfg(test)]
mod tests {
    /// GitHub reads `\\` as one escaped backslash, so the pipe after it
    /// splits the cell.
    #[test]
    fn a_pipe_is_escaped_only_by_an_odd_run_of_backslashes() {
        assert!(!super::unescaped_pipe(r"a \| b"));
        assert!(super::unescaped_pipe(r"a \\| b"));
        assert!(!super::unescaped_pipe(r"a \\\| b"));
        assert!(super::unescaped_pipe("|"));
    }
}
