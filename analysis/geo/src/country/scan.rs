//! Finds the names of [`Names`] where a text writes them: with a capital,
//! at the edges of words, and not in an address.

use turbo_analysis::Span;
use turbo_analysis_layers::RegionCode;

use super::CountryWord;
use super::words::{Name, Names};
use crate::fold::Folder;

/// The short names, which a text writes in capitals, the longest first.
const SHORT: [(&str, [u8; 2]); 11] = [
    ("U.S.A.", *b"US"),
    ("U.A.E.", *b"AE"),
    ("U.S.A", *b"US"),
    ("U.S.", *b"US"),
    ("U.K.", *b"GB"),
    ("U.S", *b"US"),
    ("U.K", *b"GB"),
    ("USA", *b"US"),
    ("UAE", *b"AE"),
    ("US", *b"US"),
    ("UK", *b"GB"),
];

/// The bytes of the longest first word of a name, accents included.
const LONGEST_WORD: usize = 24;
/// The most bytes of space inside a name, a line break with the indent of
/// the next line.
const LONGEST_GAP: usize = 64;
/// How far back an address is looked for.
const ADDRESS: usize = 100;

/// One name where the text writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Found {
    pub(super) span: Span,
    pub(super) country: RegionCode,
    pub(super) word: CountryWord,
    /// Whether it is one of [`SHORT`].
    pub(super) short: bool,
}

/// The words of a text as [`Names`] has them, folded into buffers.
#[derive(Default)]
struct Buffers {
    folder: Folder,
    first: String,
    word: String,
}

/// Calls `hit` with the names in `text`, in text order and without
/// overlaps: at each word with a capital the longest name that starts there.
pub(super) fn scan(text: &str, mut hit: impl FnMut(Found)) {
    let names = Names::get();
    let mut buffers = Buffers::default();
    let bytes = text.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let b = bytes[at];
        if b.is_ascii() && !b.is_ascii_alphanumeric() {
            at += 1;
            continue;
        }
        let end = word_end(text, at);
        if end == at {
            at += text[at..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        let found = if text[at..].starts_with(char::is_uppercase) && !in_address(&text[..at]) {
            short_name(text, at).or_else(|| long_name(names, text, at, end, &mut buffers))
        } else {
            None
        };
        match found {
            Some(found) => {
                at = found.span.end as usize;
                if !in_domain(&text[at..]) {
                    hit(found);
                }
            }
            None => at = end,
        }
    }
}

/// The name that is the whole of `name`, a leading `the` aside.
pub(super) fn whole(name: &str) -> Option<Found> {
    let start = name.get(..4).filter(|the| the.eq_ignore_ascii_case("the ")).map_or(0, |_| 4);
    let end = word_end(name, start);
    let found =
        short_name(name, start).or_else(|| long_name(Names::get(), name, start, end, &mut Buffers::default()))?;
    (found.span.end as usize == name.len()).then_some(found)
}

fn short_name(text: &str, at: usize) -> Option<Found> {
    let rest = &text[at..];
    let (name, code) = SHORT.iter().find(|(name, _)| {
        rest.strip_prefix(name).is_some_and(|after| {
            // `US.`, and not `39 U.S.C.`
            !after.strip_prefix('.').unwrap_or(after).starts_with(|c: char| c.is_alphanumeric() || c == '_')
                // `US$50`, `US $50`
                && !after.strip_prefix(' ').unwrap_or(after).starts_with(['$', '£', '€'])
        })
    })?;
    let country = RegionCode::new(*code)?;
    Some(Found {
        span: Span::new(at as u32, (at + name.len()) as u32),
        country,
        word: CountryWord::Country,
        short: true,
    })
}

/// The longest name that starts with the word at `at..end`.
fn long_name(names: &Names, text: &str, at: usize, end: usize, buffers: &mut Buffers) -> Option<Found> {
    if end - at > LONGEST_WORD {
        return None;
    }
    let Buffers { folder, first, word } = buffers;
    fold(&text[at..end], folder, first);
    let found = |name: &Name, end: usize| Found {
        span: Span::new(at as u32, end as u32),
        country: name.country,
        word: name.word,
        short: false,
    };
    for name in names.starting(first) {
        if let Some(end) = rest_end(name, text, at, end, folder, word) {
            return Some(found(name, end));
        }
    }
    let people = names.starting(first.strip_suffix('s')?);
    people.iter().find(|n| n.rest.is_empty() && n.word == CountryWord::Nationality).map(|n| found(n, end))
}

/// The end of `name` when the text goes on with its words after the first
/// one at `at..end`.
fn rest_end(name: &Name, text: &str, at: usize, end: usize, folder: &mut Folder, key: &mut String) -> Option<usize> {
    let (mut at, mut end) = (at, end);
    for (i, word) in name.rest.iter().enumerate() {
        let next = end + gap(&text[end..], &text[at..end])?;
        let last = i + 1 == name.rest.len();
        if &**word == "and" && text[next..].starts_with('&') {
            (at, end) = (next, next + 1);
            continue;
        }
        (at, end) = (next, word_end(text, next));
        fold(&text[at..end], folder, key);
        let plural = last && name.word == CountryWord::Nationality;
        if **key != **word && !(plural && key.strip_suffix('s') == Some(word)) {
            return None;
        }
        if last && !text[at..].starts_with(char::is_uppercase) {
            return None;
        }
    }
    Some(end)
}

/// The bytes between a word of a name, `word`, and the next one: a space or
/// a line break, a hyphen, an apostrophe, or the dot of `St.` with a space.
fn gap(after: &str, word: &str) -> Option<usize> {
    if after.starts_with(['-', '\'', '\u{2019}']) {
        return after.chars().next().map(char::len_utf8);
    }
    let dot = usize::from(word.eq_ignore_ascii_case("st") && after.starts_with('.'));
    let mut lines = 0;
    for (i, c) in after[dot..].char_indices() {
        if !c.is_whitespace() {
            return (i > 0).then_some(dot + i);
        }
        lines += usize::from(c == '\n');
        if lines > 1 || i > LONGEST_GAP {
            return None;
        }
    }
    None
}

/// The end of the word that starts at `at`: letters, digits and the marks on
/// them.
pub(super) fn word_end(text: &str, at: usize) -> usize {
    let bytes = text.as_bytes();
    let mut end = at;
    while end < bytes.len() {
        if bytes[end].is_ascii() {
            if !bytes[end].is_ascii_alphanumeric() {
                break;
            }
            end += 1;
        } else {
            match text[end..].chars().next() {
                Some(c) if c.is_alphanumeric() || end > at && ('\u{300}'..='\u{36F}').contains(&c) => {
                    end += c.len_utf8();
                }
                _ => break,
            }
        }
    }
    end
}

fn fold(word: &str, folder: &mut Folder, key: &mut String) {
    if word.is_ascii() {
        key.clear();
        key.push_str(word);
        key.make_ascii_lowercase();
    } else {
        folder.fold_into(word, key);
    }
}

/// Whether the text up to a name ends inside a user name or the address of
/// a page (`@Australia`, `https://example.org/Australia`).
fn in_address(before: &str) -> bool {
    if before.ends_with(['@', '_']) {
        return true;
    }
    if !before.ends_with(['/', '.', '=', '-', '?', '&', '#', '+']) {
        return false;
    }
    let mut start = before.len().saturating_sub(ADDRESS);
    while !before.is_char_boundary(start) {
        start += 1;
    }
    let part = before[start..].rsplit(char::is_whitespace).next().unwrap_or("");
    part.contains("://") || part.contains('@') || part.contains("www.")
}

/// Whether the text after a name goes on as the name of a site does
/// (`Australia.com`).
fn in_domain(after: &str) -> bool {
    after.strip_prefix('.').is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_lowercase()))
        || after.starts_with(['_', '@'])
}
