//! GLiREL's words: the matches of `\w+(?:[-_]\w+)*|\S` under Python's `re`,
//! where `\w` is a character `str.isalnum()` accepts (a letter or a
//! number) or `_`. Marks, joiners and every other character that is not
//! whitespace are words of their own. Each word keeps its byte range in
//! the text; the text keeps its case.
//!
//! The classes are CPython 3.12's, which carries Unicode 15.0
//! (`turbo_unicode::python`): a letter or number assigned since is a word
//! of its own, as it is for the reference.

use turbo_unicode::python::is_word;
use turbo_unicode::whitespace::is_python_space;

/// One borrowed word and its cached token length.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WordSpan<'a> {
    pub text: &'a str,
    pub start: usize,
    pub end: usize,
    pub subword_len: usize,
}

pub type Word<'a> = WordSpan<'a>;

/// The length in bytes of the run of word characters at the start of `s`.
fn run(s: &str) -> usize {
    s.char_indices().find(|&(_, c)| !is_word(c)).map_or(s.len(), |(i, _)| i)
}

/// The words of `text`, in order.
pub fn split(text: &str) -> Vec<WordSpan<'_>> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(c) = text[at..].chars().next() {
        if is_python_space(c) {
            at += c.len_utf8();
            continue;
        }
        let rest = &text[at..];
        let mut len = run(rest);
        if len == 0 {
            len = c.len_utf8();
        } else {
            // Joined by a single `-` or `_` before more word characters.
            while rest[len..].starts_with(['-', '_']) {
                let more = run(&rest[len + 1..]);
                if more == 0 {
                    break;
                }
                len += 1 + more;
            }
        }
        out.push(WordSpan { text: &rest[..len], start: at, end: at + len, subword_len: 0 });
        at += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(s: &str) -> Vec<&str> {
        split(s).into_iter().map(|w| &s[w.start..w.end]).collect()
    }

    #[test]
    fn words_and_punctuation() {
        assert_eq!(
            texts("Steve Jobs founded Apple, in 1976."),
            ["Steve", "Jobs", "founded", "Apple", ",", "in", "1976", "."]
        );
        assert_eq!(texts("state-of-the-art x--y _z a_"), ["state-of-the-art", "x", "-", "-", "y", "_z", "a_"]);
        assert_eq!(texts("cafe\u{301} a\u{200d}b"), ["cafe", "\u{301}", "a", "\u{200d}", "b"]);
        assert_eq!(texts("\u{1c}x\u{a0}y"), ["x", "y"]);
    }

    /// U+1C89 and U+1C8A are letters since Unicode 16.0, and U+16D70 a
    /// digit. CPython 3.12 knows none of them, so each is `\S`.
    #[test]
    fn letters_and_numbers_newer_than_the_reference_are_single_words() {
        assert_eq!(texts("x\u{1c89}y"), ["x", "\u{1c89}", "y"]);
        assert_eq!(texts("a-\u{1c8a}b \u{16d70}7"), ["a", "-", "\u{1c8a}", "b", "\u{16d70}", "7"]);
    }

    #[test]
    fn word_and_whitespace_classes() {
        // FNV-1a over CPython 3.12 / UCD 15.0 re.fullmatch decisions for `\w` and `\s`,
        // in scalar order. Each byte is word + 2 * space. Surrogates cannot occur in UTF-8.
        let mut hash = turbo_analysis::Fnv1a::new();
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            hash.u8(u8::from(is_word(c)) | (u8::from(is_python_space(c)) << 1));
        }
        assert_eq!(hash.finish(), 0x678e_7c07_1c77_9e07);
    }
}
