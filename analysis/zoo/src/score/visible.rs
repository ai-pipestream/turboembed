//! A card's text as a reader sees it, without its inline markup.

/// How far a tag or a link target is read for its quotes and brackets. One
/// that is longer ends at the first mark that can close it.
const MAX_MARKUP: usize = 1024;

/// Where the last mark that can close a comment, a tag, a link target or a
/// link name stands in a text. A search behind it would find none, so none
/// is made, and each search that is made ends at a mark.
struct Closes {
    comment: usize,
    tag: usize,
    target: usize,
    name: usize,
}

impl Closes {
    fn of(text: &str) -> Self {
        let last = |mark: &str| text.rfind(mark).unwrap_or(0);
        Self { comment: last("-->"), tag: last(">"), target: last(")"), name: last("]") }
    }
}

/// `text` as a reader sees it: without comments, tags, link targets and the
/// marks of emphasis and code, and with its character references read. A
/// comment that never closes is text.
pub(super) fn as_read(text: &str) -> String {
    let closes = Closes::of(text);
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    let mut before = ' ';
    while let Some(c) = text[at..].chars().next() {
        let rest = &text[at..];
        let plain = (Some(c), c.len_utf8());
        let (read, len) = match c {
            '<' => hidden_len(text, at, &closes).map_or(plain, |len| (is_line_break(rest).then_some(' '), len)),
            ']' => link_target_len(text, at, &closes).map_or(plain, |len| (None, len)),
            '&' => character_reference(rest).unwrap_or(plain),
            '_' if before.is_alphanumeric() && rest[1..].starts_with(char::is_alphanumeric) => plain,
            '*' | '_' | '~' | '`' | '\\' | '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}' => {
                (None, c.len_utf8())
            }
            _ => plain,
        };
        out.extend(read);
        before = c;
        at += len;
    }
    out
}

/// Whether `s` opens with a `<br>` tag.
fn is_line_break(s: &str) -> bool {
    let name = s[1..].split(|c: char| !c.is_ascii_alphanumeric()).next();
    name.is_some_and(|name| name.eq_ignore_ascii_case("br"))
}

/// The length of the comment or tag that opens with the `<` at `at`. A `>`
/// in a quoted attribute ends no tag.
fn hidden_len(text: &str, at: usize, closes: &Closes) -> Option<usize> {
    let s = &text[at..];
    if s.starts_with("<!--") {
        return (at + 4 <= closes.comment).then(|| s[4..].find("-->")).flatten().map(|end| end + 7);
    }
    if at >= closes.tag || !s[1..].starts_with(|c: char| c.is_ascii_alphabetic() || c == '/') {
        return None;
    }
    let mut quote = None;
    for (i, c) in s.char_indices().take_while(|&(i, _)| i < MAX_MARKUP) {
        match quote {
            Some(open) if c == open => quote = None,
            Some(_) => {}
            None if c == '>' => return Some(i + 1),
            None if matches!(c, '"' | '\'') => quote = Some(c),
            None => {}
        }
    }
    s.find('>').map(|end| end + 1)
}

/// The length of the `](target)` or `][name]` that opens with the `]` at
/// `at`. A target may hold brackets in pairs, and any in `<...>` or a title.
fn link_target_len(text: &str, at: usize, closes: &Closes) -> Option<usize> {
    let s = &text[at..];
    match s.as_bytes().get(1)? {
        b'[' if at + 2 <= closes.name => return s[2..].find(']').map(|end| end + 3),
        b'(' if at < closes.target => {}
        _ => return None,
    }
    let mut depth = 0usize;
    let mut quote = None;
    for (i, c) in s.char_indices().skip(1).take_while(|&(i, _)| i < MAX_MARKUP) {
        match (quote, c) {
            (Some(open), _) if c == open => quote = None,
            (Some(_), _) => {}
            (None, '<') => quote = Some('>'),
            (None, '"' | '\'') if s[..i].ends_with([' ', '\t']) => quote = Some(c),
            (None, '(') => depth += 1,
            (None, ')') if depth == 1 => return Some(i + 1),
            (None, ')') => depth -= 1,
            _ => {}
        }
    }
    s.find(')').map(|end| end + 1)
}

/// The character that the reference `s` opens with stands for (`&nbsp;`,
/// `&#110;`, `&#x6e;`), and its length.
fn character_reference(s: &str) -> Option<(Option<char>, usize)> {
    const LONGEST: usize = "ZeroWidthSpace;".len();
    let end = s.bytes().skip(1).take(LONGEST).position(|b| b == b';')?;
    let name = &s[1..=end];
    let code = match name.strip_prefix('#') {
        Some(number) => match number.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => number.parse().ok()?,
        },
        None => match name {
            "nbsp" | "ensp" | "emsp" | "thinsp" => u32::from(' '),
            "quot" => u32::from('"'),
            "shy" | "ZeroWidthSpace" | "zwnj" | "zwj" | "NoBreak" => return Some((None, name.len() + 2)),
            _ => return None,
        },
    };
    Some((Some(char::from_u32(code)?), name.len() + 2))
}

/// What the closed comments in `text` hold.
pub(super) fn comments(text: &str) -> impl Iterator<Item = &str> {
    text.split("<!--").skip(1).filter_map(|rest| rest.split_once("-->")).map(|(comment, _)| comment)
}

/// The quoted titles of the links in `text`: `not shipped` in
/// `[gate](gate.json "not shipped")`.
pub(super) fn link_titles(text: &str) -> Vec<&str> {
    let closes = Closes::of(text);
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(at) = text[from..].find("](").map(|found| from + found) {
        let Some(len) = link_target_len(text, at, &closes) else { break };
        out.extend(link_title(&text[at..at + len]));
        from = at + len;
    }
    out
}

fn link_title(link: &str) -> Option<&str> {
    let (_, title) = link.split_once([' ', '\t'])?;
    title.trim().strip_prefix(['"', '\''])?.strip_suffix(')')?.trim_end().strip_suffix(['"', '\''])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_reads_without_its_marks() {
        for (text, want) in [
            ("does **not** _enumerate_", "does not enumerate"),
            ("_a span_f1_ of __0.9__", "a span_f1 of 0.9"),
            ("does <!-- x\n --> not", "does  not"),
            ("a <!-- open", "a <!-- open"),
            ("un<b>con</b>firmed, 3 < 5", "unconfirmed, 3 < 5"),
            ("[does not](https://e.org/a_b) list [it][ref] [x]", "[does not list [it [x]"),
            ("a&nbsp;b &#110;&#x6F;t &amp; c", "a b not &amp; c"),
            ("source\\ is ~~un~~con\u{ad}firmed \u{2019}", "source is unconfirmed \u{2019}"),
        ] {
            assert_eq!(as_read(text), want, "{text}");
        }
    }
}
