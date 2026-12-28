//! The words next to a name, as slices of the text. Every cut is made
//! where a character of the text itself starts or ends.

/// Whether `word` is one of `words`, which are in lower case.
pub(super) fn has(words: &[&str], word: &str) -> bool {
    words.iter().any(|w| w.eq_ignore_ascii_case(word))
}

/// A word after a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Word<'t> {
    /// The word, without a possessive `'s` or a closing quotation mark.
    pub(super) text: &'t str,
    /// Those marks, empty without one.
    pub(super) marks: &'t str,
    /// The text after it.
    pub(super) after: &'t str,
}

/// The word that `after`, the text after a name or a word, goes on with:
/// `None` when a mark, a blank line or the end of the text comes first. A
/// hyphen ends a word and starts none.
pub(super) fn next_word(after: &str) -> Option<Word<'_>> {
    let word = after.trim_start_matches(char::is_whitespace);
    let gap = &after[..after.len() - word.len()];
    if gap.is_empty() || gap.matches('\n').count() > 1 {
        return None;
    }
    word_at(word)
}

/// As [`next_word`], and a part of a word after a hyphen (`largest` in
/// `second-largest`) is a word too.
pub(super) fn next_word_or_part(after: &str) -> Option<Word<'_>> {
    match after.strip_prefix('-') {
        Some(part) => word_at(part),
        None => next_word(after),
    }
}

/// Whether `gap`, the space between two words, is the one space inside a
/// name: a tab or more space parts the fields of a table.
pub(super) fn is_one_space(gap: &str) -> bool {
    let mut gap = gap.chars();
    gap.next().is_some_and(|c| c.is_whitespace() && !matches!(c, '\t' | '\n')) && gap.next().is_none()
}

/// The word that `word` starts with.
fn word_at(word: &str) -> Option<Word<'_>> {
    let end = word.find(|c: char| !(c.is_alphanumeric() || is_apostrophe(c))).unwrap_or(word.len());
    let (word, after) = word.split_at(end);
    let text = word.trim_end_matches(is_apostrophe);
    let text = text.strip_suffix(['s', 'S']).filter(|w| w.ends_with(is_apostrophe)).unwrap_or(text);
    let text = text.trim_end_matches(is_apostrophe);
    text.starts_with(char::is_alphanumeric).then_some(Word { text, marks: &word[text.len()..], after })
}

pub(super) fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '\u{2019}')
}

/// `before`, the text up to a name, without the space at its end: `None`
/// when the name joins on or a blank line stands there.
pub(super) fn words_before(before: &str) -> Option<&str> {
    let words = before.trim_end_matches(char::is_whitespace);
    let gap = &before[words.len()..];
    (!gap.is_empty() && gap.matches('\n').count() < 2).then_some(words)
}

/// The word that `words` ends with, without an opening quotation mark, and
/// empty when it ends with another mark.
pub(super) fn last_word(words: &str) -> &str {
    let mark = words.char_indices().rfind(|&(_, c)| !(c.is_alphanumeric() || is_apostrophe(c)));
    words[mark.map_or(0, |(i, c)| i + c.len_utf8())..].trim_start_matches(is_apostrophe)
}

/// The word before a name, `before` the text up to the name: `None` when
/// a mark, a blank line or the start of the text stands there, as where a
/// sentence starts.
pub(super) fn word_before(before: &str) -> Option<&str> {
    let words = words_before(before)?;
    words.ends_with(char::is_alphanumeric).then(|| last_word(words))
}
