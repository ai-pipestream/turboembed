//! The rules of one language: its terminators, its abbreviations and the
//! words that start a sentence after one.

use super::tables;

/// A list of words sorted by bytes, with where the words that begin with
/// each byte lie in it. A word is looked for among those that begin as it
/// does: most words before a full stop begin with a byte no entry begins
/// with, and are told apart without one comparison.
#[derive(Debug)]
pub struct WordList {
    words: &'static [&'static str],
    /// `words[starts[b]..starts[b + 1]]` are the words whose first byte
    /// is `b`.
    starts: [u16; 257],
}

impl WordList {
    /// The most words a list holds: its bounds are 16 bits wide.
    pub const MAX_WORDS: usize = u16::MAX as usize;

    /// The list of `words`, which are not empty, ascend by bytes with
    /// none twice, and are [`MAX_WORDS`](Self::MAX_WORDS) at most. A list
    /// that is not so is refused: when it is compiled for a list made in
    /// a constant, as every bundled one is, and by a panic otherwise.
    pub const fn new(words: &'static [&'static str]) -> WordList {
        assert!(words.len() <= Self::MAX_WORDS, "the list holds more words than its bounds can count");
        let mut starts = [0u16; 257];
        let mut i = 0;
        while i < words.len() {
            let word = words[i].as_bytes();
            assert!(!word.is_empty(), "a word of the list is empty");
            assert!(i == 0 || ascends(words[i - 1].as_bytes(), word), "the list is not sorted, or holds a word twice");
            starts[word[0] as usize + 1] += 1;
            i += 1;
        }
        let mut b = 0;
        while b < 256 {
            starts[b + 1] += starts[b];
            b += 1;
        }
        WordList { words, starts }
    }

    /// Whether `word` is in the list, as it is written.
    pub fn contains(&self, word: &str) -> bool {
        let Some(&first) = word.as_bytes().first() else { return false };
        let (from, to) = (self.starts[first as usize], self.starts[first as usize + 1]);
        from != to && self.words[from as usize..to as usize].binary_search(&word).is_ok()
    }

    /// The words, sorted by bytes.
    pub fn words(&self) -> &'static [&'static str] {
        self.words
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// Whether `a` sorts before `b` by bytes.
const fn ascends(a: &[u8], b: &[u8]) -> bool {
    let mut i = 0;
    while i < a.len() && i < b.len() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
        i += 1;
    }
    a.len() < b.len()
}

/// What one language changes in the rule splitter.
#[derive(Debug)]
pub struct LanguageRules {
    /// Characters that end a sentence in this language although their
    /// `Sentence_Break` value says otherwise; they are read as `STerm`.
    pub enders: &'static [char],
    /// Characters whose `Sentence_Break` value is `ATerm` or `STerm` but
    /// that do not end a sentence in this language; they are read as
    /// `SContinue`.
    pub not_enders: &'static [char],
    /// Abbreviations as the CLDR sentence break suppressions list them:
    /// case-sensitive, with their final full stop, sorted by bytes.
    pub suppressions: WordList,
    /// Abbreviations without their final full stop, in lower case,
    /// sorted by bytes; a word matches in any case.
    pub abbreviations: WordList,
    /// Words that start a sentence, case-sensitive, sorted by bytes. A
    /// full stop that an abbreviation or an initial would keep inside the
    /// sentence ends it when one of these follows.
    pub starters: WordList,
    /// Whether a full stop after a number of one to three digits marks an
    /// ordinal (`am 12. Juni`) and ends no sentence when a capital letter,
    /// a digit or a dash follows.
    pub ordinal_stop: bool,
    /// The sources of the data, for the documentation and provenance.
    pub sources: &'static [Source],
}

/// Where a language's data comes from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The CLDR 48.2 sentence break suppressions (Unicode License v3).
    Cldr,
    /// The abbreviation lists of Wikimedia sentencex (MIT).
    Sentencex,
    /// The terminators are tailored as sentencex tailors them for this
    /// language.
    Terminators,
}

const fn rules(
    suppressions: &'static [&'static str],
    abbreviations: &'static [&'static str],
    sources: &'static [Source],
) -> LanguageRules {
    LanguageRules {
        enders: &[],
        not_enders: &[],
        suppressions: WordList::new(suppressions),
        abbreviations: WordList::new(abbreviations),
        starters: WordList::new(&[]),
        ordinal_stop: false,
        sources,
    }
}

/// The rules of a language that has none of its own: the defaults of
/// every language and no abbreviations.
pub static ROOT: LanguageRules = rules(&[], &[], &[]);

pub static AM: LanguageRules = rules(&[], tables::SENTENCEX_AM, &[Source::Sentencex]);
pub static AR: LanguageRules = rules(&[], tables::SENTENCEX_AR, &[Source::Sentencex]);
pub static BG: LanguageRules = rules(&[], tables::SENTENCEX_BG, &[Source::Sentencex]);
pub static DA: LanguageRules = rules(&[], tables::SENTENCEX_DA, &[Source::Sentencex]);
/// German: the CLDR suppressions, and ordinals written with a full stop
/// before a capitalized noun (`am 12. Juni`).
pub static DE: LanguageRules = LanguageRules { ordinal_stop: true, ..rules(tables::CLDR_DE, &[], &[Source::Cldr]) };
pub static ES: LanguageRules = rules(tables::CLDR_ES, &[], &[Source::Cldr]);
pub static FR: LanguageRules = rules(tables::CLDR_FR, &[], &[Source::Cldr]);
pub static IT: LanguageRules = rules(tables::CLDR_IT, &[], &[Source::Cldr]);
pub static KK: LanguageRules = rules(&[], tables::SENTENCEX_KK, &[Source::Sentencex]);
pub static PL: LanguageRules = rules(&[], tables::SENTENCEX_PL, &[Source::Sentencex]);
pub static PT: LanguageRules = rules(tables::CLDR_PT, &[], &[Source::Cldr]);
pub static RU: LanguageRules = rules(tables::CLDR_RU, &[], &[Source::Cldr]);
pub static UK: LanguageRules = rules(&[], tables::SENTENCEX_UK, &[Source::Sentencex]);

/// English: the CLDR suppressions and sentencex's sentence starters.
pub static EN: LanguageRules = LanguageRules {
    starters: WordList::new(tables::SENTENCEX_STARTERS_EN),
    sources: &[Source::Cldr, Source::Sentencex],
    ..rules(tables::CLDR_EN, &[], &[])
};

/// Greek: the semicolon and U+037E GREEK QUESTION MARK end a question.
pub static EL: LanguageRules =
    LanguageRules { enders: &[';', '\u{37E}'], sources: &[Source::Terminators], ..rules(&[], &[], &[]) };

/// Armenian: the full stop is `։` (U+0589), which Unicode already makes a
/// terminator, and is often typed as a colon. The ASCII full stop and
/// U+2024 stand for the Armenian `mijaket`, which does not end a sentence.
pub static HY: LanguageRules = LanguageRules {
    enders: &[':'],
    not_enders: &['.', '\u{2024}'],
    sources: &[Source::Terminators],
    ..rules(&[], &[], &[])
};

/// Burmese: U+104F MYANMAR SYMBOL GENITIVE ends a sentence in formal text.
pub static MY: LanguageRules =
    LanguageRules { enders: &['\u{104F}'], sources: &[Source::Terminators], ..rules(&[], &[], &[]) };

impl LanguageRules {
    /// Whether `token`, a word with its final full stop, is a CLDR
    /// suppression.
    pub(crate) fn is_suppression(&self, token: &str) -> bool {
        self.suppressions.contains(token)
    }

    /// Whether `word`, already in lower case and without its final full
    /// stop, is an abbreviation.
    pub(crate) fn is_abbreviation(&self, word: &str) -> bool {
        self.abbreviations.contains(word)
    }

    /// Whether `word` starts sentences.
    pub(crate) fn is_starter(&self, word: &str) -> bool {
        self.starters.contains(word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rules::languages::LANGUAGES;

    /// A list of as many words as its bounds can count finds every one of
    /// them, its first and its last among them, and nothing else. A list
    /// of one word more is refused, and says why.
    #[test]
    fn a_list_holds_as_many_words_as_its_bounds_count_and_no_more() {
        let words: Vec<&'static str> = (0..=WordList::MAX_WORDS).map(|n| &*format!("{n:05}").leak()).collect();
        let words: &'static [&'static str] = words.leak();
        let (full, over) = (&words[..WordList::MAX_WORDS], words[WordList::MAX_WORDS]);
        let list = WordList::new(full);
        assert_eq!((full[0], full[full.len() - 1], over), ("00000", "65534", "65535"));
        assert!(full.iter().all(|word| list.contains(word)));
        assert!(![over, "0000", "000000", "99999", "7"].into_iter().any(|word| list.contains(word)));
        let refused = std::panic::catch_unwind(|| WordList::new(words)).unwrap_err();
        assert_eq!(refused.downcast_ref::<&str>(), Some(&"the list holds more words than its bounds can count"));
    }

    #[test]
    fn lists_are_sorted_and_unique() {
        for l in LANGUAGES.iter().filter_map(|l| l.rules.map(|r| (l.code, r))) {
            let (code, r) = l;
            for list in [&r.suppressions, &r.abbreviations, &r.starters] {
                assert!(list.words().windows(2).all(|w| w[0] < w[1]), "{code}");
            }
            assert!(r.suppressions.words().iter().all(|s| s.ends_with('.')), "{code}");
            assert!(r.abbreviations.words().iter().all(|s| !s.is_empty() && !s.ends_with('.')), "{code}");
            assert!(r.abbreviations.words().iter().all(|s| s.to_lowercase() == *s), "{code}");
            assert!(!r.sources.is_empty(), "{code}");
        }
    }

    /// A list finds what a search of all its words finds, and nothing
    /// else: every word of every language's lists, and each of them with
    /// its first letter in the other case, cut short by a byte, made
    /// longer, and begun with a byte no list begins with.
    #[test]
    fn a_list_finds_a_word_as_a_search_of_all_its_words_does() {
        let lists =
            || LANGUAGES.iter().filter_map(|l| l.rules).flat_map(|r| [&r.suppressions, &r.abbreviations, &r.starters]);
        let mut probes: Vec<String> = vec![String::new(), "\0".into(), "\u{10FFFF}".into()];
        for word in lists().flat_map(|l| l.words()) {
            let mut chars = word.chars();
            let first = chars.next().unwrap();
            let flipped =
                if first.is_lowercase() { first.to_uppercase().to_string() } else { first.to_lowercase().to_string() };
            probes.extend([
                word.to_string(),
                format!("{flipped}{}", chars.as_str()),
                chars.as_str().to_string(),
                word[..word.len() - word.chars().next_back().unwrap().len_utf8()].to_string(),
                format!("{word}a"),
                format!("~{word}"),
            ]);
        }
        let (mut lookups, mut found) = (0, 0);
        for list in lists() {
            for probe in &probes {
                let all = list.words().binary_search(&probe.as_str()).is_ok();
                assert_eq!(list.contains(probe), all, "{probe:?}");
                lookups += 1;
                found += usize::from(all);
            }
        }
        assert!(found > 2000 && lookups > 100 * found, "{found} found in {lookups} lookups");
    }

    #[test]
    fn lookups() {
        assert!(DE.is_suppression("z.B.") || DE.is_suppression("Dr."));
        assert!(EN.is_suppression("Mr."));
        assert!(!EN.is_suppression("mr."));
        assert!(EN.is_starter("The") && !EN.is_starter("the"));
        assert!(PL.is_abbreviation("np"));
        assert!(!ROOT.is_abbreviation("np"));
    }
}
