//! Names in a line without a single capital (`i moved to austin, texas`),
//! as many write in chats and search boxes. Nothing there marks a name, so
//! a name of one word needs evidence, and one that is a common word needs
//! evidence that no word has (`in reading` and `from nice` are as often the
//! words). A line with one capital is not one of these: a writer who uses
//! them writes `Nice` for the city.
//!
//! A line inside a paragraph with hard line breaks often has no capital
//! either, so a name of more words needs evidence too when all of them are
//! ordinary words ([`super::ordinary`]).

use super::Verdict;
use super::around::{has, word_before};
use super::evidence::{Evidence, evidence_without_capitals};
use super::ordinary::ordinary;
use super::organisation::organisation_after_without_capitals;

/// The lines of a text, asked in order whether they hold a capital, so
/// that each is read once.
pub(super) struct Lines<'t> {
    text: &'t str,
    end: usize,
    no_capitals: bool,
}

impl<'t> Lines<'t> {
    pub(super) fn new(text: &'t str) -> Lines<'t> {
        Lines { text, end: 0, no_capitals: false }
    }

    /// Whether the line that holds byte `at` has no capital. `at` is the
    /// start of a character, and no smaller than in the last call.
    pub(super) fn no_capitals(&mut self, at: usize) -> bool {
        if at >= self.end {
            let start = self.end + self.text[self.end..at].rfind('\n').map_or(0, |i| i + 1);
            self.end = self.text[at..].find('\n').map_or(self.text.len(), |i| at + i + 1);
            self.no_capitals = !self.text[start..self.end].chars().any(char::is_uppercase);
        }
        self.no_capitals
    }
}

/// The first words of names that are as often words of Spanish, French or
/// Catalan (`la victoria`, `el centro`, `són la`).
const ARTICLES: [&str; 7] = ["el", "la", "las", "le", "les", "los", "son"];

/// The names among those that stand in English texts, too, and are no words
/// of theirs in another language that texts often have.
const NO_ARTICLES: [&str; 2] = ["las vegas", "los angeles"];

/// American cities whose names are ordinary words of another language (`el
/// paso`, the step, in Spanish; `des moines`, of the monks, in French), and
/// so need evidence as `little rock` does.
const FOREIGN_WORDS: [&str; 2] = ["des moines", "el paso"];

/// What the name of match key `key`, of more words than one, is.
pub(super) fn name_of_words(key: &str) -> Name {
    let article = key.split(' ').next().is_some_and(|w| ARTICLES.contains(&w)) && !NO_ARTICLES.contains(&key);
    if FOREIGN_WORDS.contains(&key) {
        Name::Word
    } else if article {
        Name::CommonWord
    } else {
        ordinary(key).unwrap_or(Name::Words)
    }
}

/// What a name is in a line without capitals.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Name {
    /// More than one word that together name nothing but a place.
    Words,
    /// A common word of any language, or more of them.
    CommonWord,
    /// A first name that is common, but for the few that are seldom one.
    Given,
    /// Any other word, or more ordinary words (`little rock`).
    Word,
}

/// What the text around a name in lower case says of it.
pub(super) fn verdict(name: Name, before: &str, after: &str) -> Verdict {
    if organisation_after_without_capitals(before, after) {
        return Verdict::Organisation;
    }
    if name == Name::Words {
        // `a long beach`
        return if word_before(before).is_some_and(|w| has(&["a", "an"], w)) { Verdict::No } else { Verdict::Place };
    }
    match evidence_without_capitals(before, after) {
        Evidence::Sure => Verdict::Place,
        _ if name == Name::CommonWord => Verdict::No,
        Evidence::Strong => Verdict::Place,
        _ if name == Name::Given => Verdict::DoubtfulPerson,
        Evidence::Weak => Verdict::Place,
        Evidence::None => Verdict::Doubtful,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_line_is_asked_for_its_own_capitals() {
        let lines = ["one two", "Three", "", "\u{e9}t\u{e9} \u{c9}", "four \u{6771}"];
        let text = lines.join("\n");
        let mut asked = Lines::new(&text);
        let mut start = 0;
        for line in lines {
            for (i, _) in line.char_indices() {
                let capital = line.contains(['T', '\u{c9}']);
                assert_eq!(asked.no_capitals(start + i), !capital, "{line:?} {i}");
            }
            start += line.len() + 1;
        }
        // The first line asked for is not the first one.
        assert!(Lines::new(&text).no_capitals(text.len() - 3));
        assert!(!Lines::new(&text).no_capitals(8));
        assert!(Lines::new("a").no_capitals(0));
    }
}
