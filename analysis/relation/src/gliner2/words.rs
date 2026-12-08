//! GLiNER2's word splitter (`WhitespaceTokenSplitter`), without a regular
//! expression engine. Its pattern, tried in this order at each position:
//!
//! 1. a URL: `https?://` or `www.` and the non-space characters after it;
//! 2. an e-mail address: `[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}`;
//! 3. a handle: `@[a-z0-9_]+`;
//! 4. a word: word characters, joined by single hyphens or underscores,
//!    where a word character is a letter, a number, a mark, `_`, or a
//!    zero-width joiner or non-joiner;
//! 5. any one character that is not whitespace.
//!
//! Each word is lower-cased as by CPython 3.12 and keeps its original byte range.
//!
//! The classes are the reference's under CPython 3.12, which carries
//! Unicode 15.0 (`turbo_unicode::python`): `\w` follows `str.isalnum`, a
//! mark is `unicodedata`'s, and whitespace is `str.isspace`. A letter,
//! number or mark assigned since Unicode 15.0 is a word of its own.
//!
//! The pattern ignores case as `re.IGNORECASE` does on `str`. Besides the
//! ASCII letters of either case, `[a-z]` then matches the four characters
//! Python folds onto them, U+0130, U+0131, U+017F and U+212A, and the `s`
//! of `https` matches U+017F.

use std::borrow::Cow;

use turbo_unicode::python::is_word_or_mark;
use turbo_unicode::whitespace::is_python_space;

pub use turbo_unicode::python::lowercase;

/// Whether an entire word uses the URL branch of the reference splitter.
pub fn is_url(raw: &str) -> bool {
    url(raw, false) == Some(raw.len())
}

pub(super) fn needs_period(text: &str) -> bool {
    !text.ends_with(['.', '!', '?'])
}

/// Apply virtual final punctuation without changing the reference's URL boundary.
pub fn append_period(text: &str, words: &mut Vec<WordSpan<'_>>) {
    if !needs_period(text) {
        return;
    }
    if let Some(last) = words.last_mut()
        && last.end == text.len()
        && url(&last.text, true) == Some(last.text.len())
    {
        last.text.to_mut().push('.');
        last.end += 1;
    } else {
        words.push(WordSpan { text: Cow::Borrowed("."), start: text.len(), end: text.len() + 1, subword_len: 0 });
    }
}

/// One word: lower-cased only when case folding changes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordSpan<'a> {
    pub text: Cow<'a, str>,
    pub start: usize,
    pub end: usize,
    pub subword_len: usize,
}

pub type Word<'a> = WordSpan<'a>;

fn is_word(c: char) -> bool {
    is_word_or_mark(c) || matches!(c, '\u{200c}' | '\u{200d}')
}

/// `[a-z]` when the pattern ignores case.
fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\u{130}' | '\u{131}' | '\u{17f}' | '\u{212a}')
}

/// `[a-z0-9._%+-]`, the local part of an e-mail address.
fn is_local(c: char) -> bool {
    is_letter(c) || c.is_ascii_digit() || matches!(c, '.' | '_' | '%' | '+' | '-')
}

/// `[a-z0-9.-]`, the domain of an e-mail address.
fn is_domain(c: char) -> bool {
    is_letter(c) || c.is_ascii_digit() || matches!(c, '.' | '-')
}

/// `[a-z0-9_]`, a handle after its `@`.
fn is_handle(c: char) -> bool {
    is_letter(c) || c.is_ascii_digit() || c == '_'
}

/// The length in bytes of the longest prefix of `s` whose characters all
/// satisfy `f`.
fn run(s: &str, f: impl Fn(char) -> bool) -> usize {
    s.char_indices().find(|&(_, c)| !f(c)).map_or(s.len(), |(i, _)| i)
}

fn starts_with_ascii_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// The length of `https?://` or `www.` at the start of `s`.
fn url_head(s: &str) -> Option<usize> {
    if starts_with_ascii_ci(s, "www.") {
        return Some(4);
    }
    if !starts_with_ascii_ci(s, "http") {
        return None;
    }
    let after = &s[4..];
    let after = after.strip_prefix(['s', 'S', '\u{17f}']).unwrap_or(after);
    after.starts_with("://").then(|| s.len() - after.len() + 3)
}

fn url(s: &str, final_period: bool) -> Option<usize> {
    let head = url_head(s)?;
    let rest = run(&s[head..], |c| !is_python_space(c));
    // A virtual period supplies the first payload character only right after the prefix.
    (rest > 0 || (final_period && head == s.len())).then_some(head + rest)
}

/// An e-mail address at the start of `s`: `Ok` with its length, or `Err`
/// with the length of the local-part run, since every later start inside
/// that run reaches the same `@` and fails the same way.
fn email(s: &str) -> Result<usize, usize> {
    let local = run(s, is_local);
    if local == 0 || !s[local..].starts_with('@') {
        return Err(local);
    }
    let at = local + 1;
    let domain = &s[at..];
    let all = run(domain, is_domain);
    // The domain is as long as it can be with a dot after it and two or
    // more letters after the dot, those letters as many as there are. One
    // pass from the right: `letters` counts the run of letters after `k`
    // and `len` is its length in bytes. The dot is never the domain's
    // first character.
    let (mut letters, mut len) = (0, 0);
    for (k, c) in domain[..all].char_indices().rev() {
        if k == 0 {
            break;
        }
        if c == '.' && letters >= 2 {
            return Ok(at + k + 1 + len);
        }
        (letters, len) = if is_letter(c) { (letters + 1, len + c.len_utf8()) } else { (0, 0) };
    }
    Err(local)
}

fn handle(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('@')?;
    let n = run(rest, is_handle);
    (n > 0).then_some(1 + n)
}

fn word(s: &str) -> Option<usize> {
    let mut end = run(s, is_word);
    if end == 0 {
        return None;
    }
    while let Some(c) = s[end..].chars().next().filter(|&c| c == '-' || c == '_') {
        let next = run(&s[end + c.len_utf8()..], is_word);
        if next == 0 {
            break;
        }
        end += c.len_utf8() + next;
    }
    Some(end)
}

/// The words of `text`, in order.
pub fn split(text: &str) -> Vec<WordSpan<'_>> {
    split_words(text, false)
}

/// Account for the period in URL matching. The prompt adds it to the words.
pub(super) fn split_for_prompt(text: &str) -> Vec<WordSpan<'_>> {
    split_words(text, needs_period(text))
}

fn split_words(text: &str, final_period: bool) -> Vec<WordSpan<'_>> {
    let mut out = Vec::new();
    let mut at = 0;
    // No e-mail address starts before this: a failed local-part run, so the
    // scan stays linear in the text.
    let mut no_mail = 0;
    while at < text.len() {
        let rest = &text[at..];
        let c = rest.chars().next().expect("not at the end");
        if is_python_space(c) {
            at += c.len_utf8();
            continue;
        }
        let mail = || {
            if at < no_mail {
                return None;
            }
            email(rest).map_err(|local| no_mail = at + local).ok()
        };
        let len = url(rest, final_period)
            .or_else(mail)
            .or_else(|| handle(rest))
            .or_else(|| word(rest))
            .unwrap_or(c.len_utf8());
        let raw = &rest[..len];
        let text = lowercase(raw);
        out.push(WordSpan { text, start: at, end: at + len, subword_len: 0 });
        at += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(s: &str) -> Vec<String> {
        split(s).into_iter().map(|w| w.text.into_owned()).collect()
    }

    /// The words as the text has them, before lower-casing.
    fn ranges(s: &str) -> Vec<&str> {
        split(s).into_iter().map(|w| &s[w.start..w.end]).collect()
    }

    #[test]
    fn words_punctuation_and_offsets() {
        let w = split("Steve Jobs founded Apple, in 1976.");
        let got: Vec<(&str, usize, usize)> = w.iter().map(|w| (w.text.as_ref(), w.start, w.end)).collect();
        assert_eq!(
            got,
            [
                ("steve", 0, 5),
                ("jobs", 6, 10),
                ("founded", 11, 18),
                ("apple", 19, 24),
                (",", 24, 25),
                ("in", 26, 28),
                ("1976", 29, 33),
                (".", 33, 34)
            ]
        );
    }

    #[test]
    fn urls_mail_handles_and_joined_words() {
        assert_eq!(texts("see https://a.b/c?d=1 now"), ["see", "https://a.b/c?d=1", "now"]);
        assert_eq!(texts("WWW.Example.com."), ["www.example.com."]);
        assert_eq!(texts("mail Ann.B@Ex-ample.co.UK, ok"), ["mail", "ann.b@ex-ample.co.uk", ",", "ok"]);
        // No letters after the last dot: the address ends at the dot before.
        assert_eq!(texts("a@b.com.9"), ["a@b.com", ".", "9"]);
        assert_eq!(texts("@user_1 says"), ["@user_1", "says"]);
        assert_eq!(texts("state-of-the-art x--y _z"), ["state-of-the-art", "x", "-", "-", "y", "_z"]);
        // Marks stay inside their word; ZWJ joins.
        assert_eq!(texts("cafe\u{301} a\u{200d}b"), ["cafe\u{301}", "a\u{200d}b"]);
        assert_eq!(texts("\u{1c}x\u{a0}y"), ["x", "y"]);
        // A failed local part does not hide an address after it.
        assert_eq!(texts("a.b c@d.ef"), ["a", ".", "b", "c@d.ef"]);
    }

    /// U+1C89 is a letter and U+0897 a mark since Unicode 16.0. CPython
    /// 3.12 knows neither, so each is `\S`.
    #[test]
    fn letters_and_marks_newer_than_the_reference_are_single_words() {
        assert_eq!(ranges("x\u{1c89}y"), ["x", "\u{1c89}", "y"]);
        assert_eq!(ranges("a\u{897}b c-\u{897}"), ["a", "\u{897}", "b", "c", "-", "\u{897}"]);
        // A mark Unicode 15.0 has still joins.
        assert_eq!(ranges("a\u{898}b"), ["a\u{898}b"]);
    }

    /// `re.IGNORECASE` folds U+0130, U+0131, U+017F and U+212A onto `i`,
    /// `s` and `k`, so they are letters of `[a-z]` and U+017F is the `s`
    /// of `https`. No other character joins them.
    #[test]
    fn the_pattern_ignores_case_as_python_does() {
        assert_eq!(texts("HTTP\u{17f}://A.b c"), ["http\u{17f}://a.b", "c"]);
        // Not the `s` of `https`: U+212A is not, and nothing folds onto `h`, `t`, `p` or `w`.
        assert_eq!(texts("http\u{212a}://a"), ["httpk", ":", "/", "/", "a"]);
        assert_eq!(texts("\u{212a}\u{131}m@\u{17f}ite.\u{130}o!"), ["k\u{131}m@\u{17f}ite.i\u{307}o", "!"]);
        // One letter after the last dot is no address: U+00E9 is not of `[a-z]`.
        assert_eq!(texts("a@b.c\u{e9}"), ["a", "@b", ".", "c\u{e9}"]);
        assert_eq!(texts("@\u{131}d_1\u{e9}"), ["@\u{131}d_1", "\u{e9}"]);
    }

    #[test]
    fn word_whitespace_and_ascii_classes() {
        // FNV-1a over CPython 3.12 / UCD 15.0 re.fullmatch decisions under re.IGNORECASE, in
        // scalar order. Each byte is the word class, + 2 * `\s`, + 4 * `[a-z0-9._%+-]`,
        // + 8 * `[a-z0-9.-]`, + 16 * `[a-z]`, + 32 * `[a-z0-9_]`. Surrogates cannot occur in UTF-8.
        let mut hash = turbo_analysis::Fnv1a::new();
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            let classes = [is_word(c), is_python_space(c), is_local(c), is_domain(c), is_letter(c), is_handle(c)];
            hash.u8(classes.iter().rev().fold(0, |byte, &bit| (byte << 1) | u8::from(bit)));
        }
        assert_eq!(hash.finish(), 0x3b0e_c006_af9b_9e5f);
    }

    /// FNV-1a over CPython 3.12.13 (Unicode 15.0), skipping surrogates. For
    /// each scalar c, hash the UTF-8 byte length (u8) then the bytes of c.lower().
    #[test]
    fn python_lowercase_scalar_mappings() {
        let mut hash = turbo_analysis::Fnv1a::new();
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            let mut buf = [0; 4];
            let lower = lowercase(c.encode_utf8(&mut buf));
            hash.u8(lower.len() as u8).bytes(lower.as_bytes());
        }
        assert_eq!(hash.finish(), 0xfc58_9d17_10c3_d83c);
    }

    /// CPython oracle: (c+'Σ').lower().endswith('ς') + 2*('A'+c+'Σ').lower().endswith('ς').
    /// Together these distinguish a cased neighbor, an ignored one, and a boundary.
    #[test]
    fn python_lowercase_sigma_context() {
        let mut hash = turbo_analysis::Fnv1a::new();
        let mut word = String::with_capacity(8);
        for c in (0..=0x10ffff).filter_map(char::from_u32) {
            word.clear();
            word.push(c);
            word.push('Σ');
            let alone = lowercase(&word).ends_with('ς');
            word.insert(0, 'A');
            let after_letter = lowercase(&word).ends_with('ς');
            hash.u8(u8::from(alone) | (u8::from(after_letter) << 1));
        }
        assert_eq!(hash.finish(), 0xb6ec_572a_8f1d_ba96);
    }

    /// Inputs that rescanned the rest of the text at every position: a
    /// local part with no domain, an `@` with no dot after it, and a long
    /// run of local-part characters. At this length a quadratic scan takes
    /// minutes; a linear one, milliseconds.
    #[test]
    fn failed_addresses_scan_the_text_once() {
        const N: usize = 400_000;
        let at_no_dot = format!("a@{}", "a".repeat(N));
        assert_eq!(texts(&at_no_dot), ["a", &format!("@{}", "a".repeat(N))]);
        let dots = "a.".repeat(N / 2);
        assert_eq!(split(&dots).len(), N);
        let plus = format!("{}@", "a+".repeat(N / 2));
        assert_eq!(split(&plus).len(), N + 1);
    }
}
