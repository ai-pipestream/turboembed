//! Markdown syntax whose backticks are literal.
use std::{collections::HashSet, ops::Range};

use crate::html;

pub(super) fn angle(text: &str) -> Option<usize> {
    if let Some(rest) = text.strip_prefix("<!--") {
        return if rest.starts_with('>') {
            Some(5)
        } else if rest.starts_with("->") {
            Some(6)
        } else {
            rest.find("-->").map(|at| at + 7)
        };
    }
    for (prefix, closer) in [("<?", "?>"), ("<![CDATA[", "]]>")] {
        if let Some(rest) = text.strip_prefix(prefix) {
            return rest.find(closer).map(|at| prefix.len() + at + closer.len());
        }
    }
    if let Some(rest) = text.strip_prefix("<!")
        && rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
    {
        return rest.find('>').map(|i| i + 3);
    }
    if let Some(n) = html::tag_len(text.as_bytes()) {
        return Some(n);
    }
    let rest = &text[1..];
    let end = rest.find(|c: char| c == '<' || c == '>' || c.is_ascii_control() || c == ' ')?;
    if rest.as_bytes()[end] != b'>' {
        return None;
    }
    let target = &rest[..end];
    let uri = target.split_once(':').is_some_and(|(scheme, _)| {
        (2..=32).contains(&scheme.len())
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && scheme.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
    });
    let mail = target.split_once('@').is_some_and(|(name, host)| {
        !name.is_empty()
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b".!#$%&'*+/=?^_`{|}~-".contains(&b))
            && host.split('.').all(|part| {
                !part.is_empty()
                    && part.len() <= 63
                    && !part.starts_with('-')
                    && !part.ends_with('-')
                    && part.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
            })
    });
    (uri || mail).then_some(end + 2)
}

fn escaped(b: &[u8], i: usize) -> bool {
    b.get(i) == Some(&b'\\') && b.get(i + 1).is_some_and(u8::is_ascii_punctuation)
}

fn destination(b: &[u8], mut i: usize) -> Option<usize> {
    if b.get(i) == Some(&b'<') {
        i += 1;
        while let Some(&c) = b.get(i) {
            if escaped(b, i) {
                i += 2;
                continue;
            }
            if c == b'>' {
                return Some(i + 1);
            }
            if matches!(c, b'<' | b'\n') {
                return None;
            }
            i += 1;
        }
        return None;
    }
    let mut depth = 0usize;
    while let Some(&c) = b.get(i) {
        if escaped(b, i) {
            i += 2;
            continue;
        }
        match c {
            b'(' => depth += 1,
            b')' if depth == 0 => break,
            b')' => depth -= 1,
            0..=32 | 127 => break,
            _ => {}
        }
        i += 1;
    }
    (depth == 0).then_some(i)
}

fn whitespace(b: &[u8], at: usize) -> usize {
    at + b[at..].iter().take_while(|&&c| matches!(c, b' ' | b'\t' | b'\n')).count()
}

fn title(b: &[u8], at: usize) -> Option<usize> {
    let close = match *b.get(at)? {
        b'"' => b'"',
        b'\'' => b'\'',
        b'(' => b')',
        _ => return None,
    };
    let mut i = at + 1;
    while let Some(&c) = b.get(i) {
        if escaped(b, i) {
            i += 2;
            continue;
        }
        if c == close {
            return Some(i + 1);
        }
        if close == b')' && c == b'(' {
            return None;
        }
        i += 1;
    }
    None
}

/// An inline destination and optional title after a closed link label.
pub(super) fn link_tail(text: &str) -> Option<(Range<usize>, usize)> {
    let b = text.as_bytes();
    if !text.starts_with('(') {
        return None;
    }
    let start = whitespace(b, 1);
    let end = destination(b, start)?;
    let mut at = whitespace(b, end);
    if at > end
        && let Some(after) = title(b, at)
    {
        at = whitespace(b, after);
    }
    let destination = if b.get(start) == Some(&b'<') { start + 1..end - 1 } else { start..end };
    (b.get(at) == Some(&b')')).then_some((destination, at + 1))
}

/// Resolve the suffix of a reference link or image.
pub(super) fn reference_end(tail: &str, visible: &str, labels: &HashSet<String>) -> Option<usize> {
    if labels.is_empty() {
        return None;
    }
    let (label, skip) = if tail.starts_with("[]") {
        (visible, 2)
    } else if let Some(label) = reference_label(tail) {
        (label, label.len() + 2)
    } else {
        (visible, 0)
    };
    if label.len() > 4 * 999 {
        return None;
    }
    labels.contains(&label_key(label)).then_some(skip)
}

fn label_key(label: &str) -> String {
    let mut folded = String::new();
    for word in label.split_whitespace() {
        if !folded.is_empty() {
            folded.push(' ');
        }
        turbo_unicode::casefold::fold(word, &mut folded);
    }
    folded
}

fn reference_label(text: &str) -> Option<&str> {
    let b = text.as_bytes();
    if b.first() != Some(&b'[') {
        return None;
    }
    let mut i = 1;
    while i < b.len() && i <= 4 * 999 {
        if escaped(b, i) {
            i += 2;
            continue;
        }
        match b[i] {
            b']' => {
                let label = &text[1..i];
                return (!label.trim().is_empty() && label.chars().count() <= 999).then_some(label);
            }
            b'[' => return None,
            _ => i += 1,
        }
    }
    None
}

/// Definitions occupy the leading lines of a paragraph.
pub(super) fn definitions(block: &str, labels: &mut HashSet<String>) -> usize {
    let mut from = 0;
    while let Some((end, label)) = definition(&block[from..]) {
        from += end;
        labels.insert(label_key(label));
    }
    from
}

fn definition(text: &str) -> Option<(usize, &str)> {
    let b = text.as_bytes();
    let label = reference_label(text)?;
    let i = label.len() + 1;
    if b.get(i + 1) != Some(&b':') {
        return None;
    }
    let start = whitespace(b, i + 2);
    let end = destination(b, start)?;
    if end == start {
        return None;
    }
    let after = whitespace(b, end);
    if after > end
        && let Some(close) = title(b, after)
        && let Some(finish) = line_end(b, close)
    {
        return Some((finish, label));
    }
    line_end(b, end).map(|finish| (finish, label))
}

fn line_end(b: &[u8], at: usize) -> Option<usize> {
    let end = at + b[at..].iter().take_while(|&&c| matches!(c, b' ' | b'\t')).count();
    match b.get(end) {
        None => Some(end),
        Some(b'\n') => Some(end + 1),
        _ => None,
    }
}
