//! The pieces a very long sentence is parsed in. The arc scores of a
//! sentence, and the search for the best tree in them, grow with the square
//! of its words or faster, and a text without sentence breaks (a page of
//! JSON, a log) is one sentence however long it is.

use std::ops::Range;

/// The most words the dependency parser reads as one sentence. A longer
/// one is parsed in pieces of at most this many, so time and memory grow
/// with the number of words and no faster. No treebank sentence the
/// parsers are trained or measured on is that long: the longest of the 28
/// Universal Dependencies treebanks has 618 words, in a training part, and
/// the longest in a dev or test part 306.
pub const MAX_PARSE_WORDS: usize = 640;

/// Marks that end a sentence.
const ENDS: [char; 11] =
    ['.', '!', '?', '\u{2026}', '\u{3002}', '\u{ff01}', '\u{ff1f}', '\u{61f}', '\u{6d4}', '\u{964}', '\u{589}'];

/// Marks that end a part of one. An opening bracket belongs with what comes
/// after it, and a straight quote does not say which side it is on.
const PARTS: [char; 16] = [
    ',', ';', ':', ')', ']', '}', '\u{bb}', '\u{201d}', '\u{2013}', '\u{2014}', '\u{3001}', '\u{ff0c}', '\u{ff1a}',
    '\u{ff1b}', '\u{60c}', '\u{61b}',
];

/// The pieces of a sentence of these words, in order and without a gap: the
/// sentence itself when it has [`MAX_PARSE_WORDS`] words or fewer.
pub(super) fn pieces(words: &[&str]) -> Vec<Range<usize>> {
    let mut out = Vec::with_capacity(1 + words.len() / (MAX_PARSE_WORDS / 2));
    let mut start = 0;
    while words.len() - start > MAX_PARSE_WORDS {
        let end = start + cut(&words[start..]);
        out.push(start..end);
        start = end;
    }
    out.push(start..words.len());
    out
}

/// How many of `words`, more than [`MAX_PARSE_WORDS`], the next piece
/// takes: up to the last mark that ends a sentence, else the last that ends
/// a part of one, else as many as fit. A piece has at least half the words
/// it may have, and leaves at least a quarter for the last one.
fn cut(words: &[&str]) -> usize {
    let most = MAX_PARSE_WORDS.min(words.len() - MAX_PARSE_WORDS / 4);
    let least = MAX_PARSE_WORDS / 2;
    let after_last = |marks: &[char]| {
        let is_mark = |w: &&str| w.ends_with(marks) && !w.contains(char::is_alphanumeric);
        words[least - 1..most].iter().rposition(is_mark).map(|i| least + i)
    };
    after_last(&ENDS).or_else(|| after_last(&PARTS)).unwrap_or(most)
}
