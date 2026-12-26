//! The signs that a name is a person's: a title (`Lady Warwick`, `Mr.
//! Ogden`) or a first name (`Jack Lawton`) right before it. In texts with
//! labelled names nearly every name after one of either is a person.

use std::sync::OnceLock;

use super::around::{has, is_one_space, last_word, word_before, words_before};
use crate::region::english_country;
use crate::us_states::US_STATES;

/// The titles that a person's name follows, in lower case. `St.` is not
/// among them (`St. Albans`), and neither is `Major` (`Major London
/// airports`).
const TITLES: [&str; 48] = [
    "admiral",
    "baron",
    "baroness",
    "captain",
    "chairman",
    "colonel",
    "commander",
    "congressman",
    "countess",
    "dame",
    "doctor",
    "duchess",
    "emperor",
    "empress",
    "father",
    "frau",
    "general",
    "governor",
    "grandma",
    "herr",
    "inspector",
    "judge",
    "justice",
    "king",
    "lady",
    "lieutenant",
    "lord",
    "madame",
    "mademoiselle",
    "master",
    "minister",
    "miss",
    "mister",
    "monsieur",
    "mother",
    "president",
    "prince",
    "princess",
    "professor",
    "queen",
    "representative",
    "reverend",
    "secretary",
    "senator",
    "sergeant",
    "sir",
    "sister",
    "uncle",
];

/// The titles written short, with a dot or without.
const SHORT_TITLES: [&str; 15] =
    ["capt", "col", "dr", "gen", "gov", "lt", "mme", "mr", "mrs", "ms", "prof", "rep", "rev", "sen", "sgt"];

/// The first names of the list that a capital before a place's name says
/// too little of, one a line in byte order. All those that are stop words
/// of a language of `turbo-stopword` (`Von Bergen`, `Una Toledo`), read out
/// of its lists once, and picked by hand: words that start a sentence, a
/// headline or the name of a street, a church or a company (`Will Warwick
/// win?`, `Park Lane Warwick`, `Trinity Warwick`), months, countries, and
/// words of other languages (`Nya Bergen`). Four of them are first names
/// that many people have, and words of Dutch, Italian and Spanish (`Ben`,
/// `Dan`, `Ed`, `Sean`): `Ben Lawton` is read as a place for that.
static NOT_FIRST_NAMES: &str = include_str!("not_first_names.txt");

/// The words that a sentence starts with before a title or a first name,
/// and the names of days and months (`On Monday Captain Ogden left`).
/// Another word with a capital there makes both of them the end of a longer
/// name (`Burger King`, `Harbor Dr`, `Park Lane`).
pub(super) const STARTERS: [&str; 123] = [
    "a",
    "about",
    "after",
    "again",
    "also",
    "although",
    "and",
    "april",
    "are",
    "as",
    "ask",
    "at",
    "august",
    "aye",
    "because",
    "before",
    "both",
    "but",
    "by",
    "can",
    "could",
    "dear",
    "december",
    "did",
    "do",
    "does",
    "even",
    "february",
    "finally",
    "for",
    "friday",
    "from",
    "had",
    "has",
    "he",
    "hello",
    "her",
    "here",
    "hi",
    "his",
    "how",
    "however",
    "i",
    "if",
    "in",
    "is",
    "it",
    "january",
    "july",
    "june",
    "later",
    "let",
    "like",
    "march",
    "may",
    "maybe",
    "meanwhile",
    "meet",
    "monday",
    "my",
    "no",
    "not",
    "november",
    "now",
    "october",
    "of",
    "old",
    "on",
    "once",
    "only",
    "or",
    "our",
    "perhaps",
    "please",
    "poor",
    "said",
    "saturday",
    "september",
    "she",
    "should",
    "since",
    "so",
    "still",
    "sunday",
    "tell",
    "than",
    "thank",
    "thanks",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "though",
    "thursday",
    "thus",
    "to",
    "today",
    "tuesday",
    "under",
    "unless",
    "until",
    "was",
    "we",
    "wednesday",
    "were",
    "what",
    "when",
    "where",
    "while",
    "who",
    "why",
    "will",
    "with",
    "would",
    "yes",
    "yesterday",
    "yet",
    "young",
    "your",
];

/// The words before a title that belong to it (`Prime Minister Warwick`,
/// `Major General Ogden`).
const RANKS: [&str; 23] = [
    "acting",
    "assistant",
    "associate",
    "attorney",
    "brigadier",
    "chief",
    "crown",
    "defence",
    "defense",
    "democratic",
    "deputy",
    "district",
    "finance",
    "first",
    "foreign",
    "former",
    "interior",
    "major",
    "prime",
    "rear",
    "republican",
    "staff",
    "vice",
];

/// What a person is, before the first name (`Coach Jack Lawton`).
const JOBS: [&str; 29] = [
    "actor",
    "actress",
    "architect",
    "artist",
    "attorney",
    "aunt",
    "author",
    "ceo",
    "coach",
    "comedian",
    "cousin",
    "designer",
    "detective",
    "director",
    "editor",
    "grandpa",
    "journalist",
    "lawyer",
    "manager",
    "mayor",
    "officer",
    "painter",
    "pastor",
    "poet",
    "singer",
    "spokesman",
    "spokeswoman",
    "striker",
    "writer",
];

/// The titles that end no name of a street, an office or a company, so any
/// word may come before them (`Chapter 3 Lady Warwick rose`).
const ONLY_TITLES: [&str; 13] =
    ["frau", "herr", "lady", "madame", "mademoiselle", "miss", "mister", "mme", "monsieur", "mr", "mrs", "ms", "sir"];

/// The names of [`is_common_word_or_name`](crate::is_common_word_or_name)
/// that are family names first of all, and no words of the American or
/// British list of SCOWL: a few are first names too, seldom given (Marion,
/// Shannon, Sidney). None is a city of 500,000 people or more, which a text
/// names more often than the family (Medina, Mendoza). Sorted by bytes.
const FAMILY_NAMES: [&str; 42] = [
    "bowen",
    "buchanan",
    "caldwell",
    "campos",
    "cardenas",
    "castro",
    "conway",
    "dickson",
    "durham",
    "flores",
    "forbes",
    "griffith",
    "hampton",
    "hancock",
    "hardin",
    "harper",
    "hinton",
    "hobbs",
    "holman",
    "hughes",
    "hutchinson",
    "juarez",
    "lancaster",
    "livingston",
    "maldonado",
    "marion",
    "montgomery",
    "newman",
    "padilla",
    "powell",
    "reyes",
    "rivas",
    "rivera",
    "rocha",
    "salinas",
    "shannon",
    "sidney",
    "thompson",
    "trinidad",
    "valdez",
    "woodward",
    "zamora",
];

/// Whether `key`, a match key, is a family name and no word.
pub(super) fn is_family_name(key: &str) -> bool {
    FAMILY_NAMES.binary_search(&key).is_ok()
}

/// The first names given in the United States from 1920 to 2008, one a
/// line in byte order, each with a tab and `m` or `f`. The coreference
/// crate holds the file, and says there where it comes from.
static FIRST_NAMES: &str = include_str!("../../../../coref/src/lexicon/first-names-en.txt");

/// Whether `word` says that a person's name starts: a first name, and none
/// of [`NOT_FIRST_NAMES`].
fn is_clear_first_name(word: &str) -> bool {
    static WORDS: OnceLock<Vec<&'static str>> = OnceLock::new();
    let words = WORDS.get_or_init(|| NOT_FIRST_NAMES.lines().collect());
    is_first_name(word) && words.binary_search(&word.to_ascii_lowercase().as_str()).is_err()
}

/// Whether `word`, in any case, is a first name.
pub(super) fn is_first_name(word: &str) -> bool {
    static NAMES: OnceLock<Vec<&'static str>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let lines = FIRST_NAMES.lines().filter(|l| !l.starts_with('#'));
        lines.filter_map(|l| l.split('\t').next()).collect()
    });
    let lower = word.bytes().map(|b| b.to_ascii_lowercase());
    names.binary_search_by(|name| name.bytes().cmp(lower.clone())).is_ok()
}

/// The text before the last word of `before`, the text up to a name, and
/// that word, when only one space parts it from the name (`Mr. Ogden`):
/// the end of a field ends a name, and so does the end of a line but after
/// `Mr.` and the like.
fn sign_before(before: &str) -> Option<(&str, &str)> {
    /// The titles that never end a line of their own, so the name may be on
    /// the next one.
    const NEVER_LAST: [&str; 3] = ["mr", "mrs", "ms"];
    let words = words_before(before)?;
    let gap = &before[words.len()..];
    let words = words.strip_suffix('.').unwrap_or(words);
    let word = last_word(words);
    if !is_one_space(gap) && !(gap.contains('\n') && has(&NEVER_LAST, word)) {
        return None;
    }
    Some((words.strip_suffix(word)?, word))
}

/// The word that `rest`, the text before a title or a first name, ends
/// with on its line, `None` after a mark other than a hyphen.
fn word_beside(rest: &str) -> Option<&str> {
    let words = rest.trim_end_matches(|c: char| c.is_whitespace() && c != '\n');
    let word = last_word(words.strip_suffix('-').unwrap_or(words));
    (!word.is_empty()).then_some(word)
}

/// Whether a person's name can start after `rest`, the text before a title
/// or a first name: not inside a longer name (`Harbor Dr. Chicago`, `Burger
/// King London`, `Notre-Dame Paris`) or after a number that is no date (`9
/// Dr`).
fn starts_a_person(rest: &str) -> bool {
    let Some(word) = word_beside(rest) else {
        // `St. Mary Oslo`
        return !rest.trim_end().strip_suffix('.').is_some_and(|short| last_word(short).eq_ignore_ascii_case("st"));
    };
    word.starts_with(char::is_lowercase)
        || has(&STARTERS, word)
        || has(&TITLES, word)
        || has(&SHORT_TITLES, word)
        || is_clear_first_name(word)
        || is_date(rest, word)
}

/// Whether `word`, the last one of `rest`, is a number that a month or a
/// word such as `in` makes a date (`In 2019`, `On May 5`).
fn is_date(rest: &str, word: &str) -> bool {
    let before = rest.trim_end().strip_suffix(word).and_then(word_before);
    word.bytes().all(|b| b.is_ascii_digit()) && before.is_some_and(|w| has(&STARTERS, w))
}

/// Whether `rest` and the title `word` after it name an office or what it
/// does (`Office of the Governor Boston`, `Department of Justice Boston`),
/// with a word of [`RANKS`] or without:
/// a title before a name has no `the`, but for a few (`the Emperor`).
fn is_an_office(rest: &str, word: &str) -> bool {
    const OFFICES: [&str; 6] = ["chairman", "governor", "justice", "minister", "president", "secretary"];
    let of = if word.eq_ignore_ascii_case("justice") { "of" } else { "the" };
    // `Office of the Prime Minister Boston`
    let rank = word_before(rest).filter(|w| has(&RANKS, w)).and_then(|w| rest.trim_end().strip_suffix(w));
    has(&OFFICES, word) && word_before(rank.unwrap_or(rest)).is_some_and(|w| w.eq_ignore_ascii_case(of))
}

/// Whether a title is the last word of `before`, the text up to `name`. One
/// in capitals counts for a name in capitals: `MS Oslo` is a ship.
pub(super) fn title_before(before: &str, name: &str) -> bool {
    let Some((rest, word)) = sign_before(before) else { return false };
    let short = before.trim_end().ends_with('.');
    let all = |w: &str| !w.contains(char::is_lowercase);
    word.starts_with(char::is_uppercase)
        && (has(&SHORT_TITLES, word) || !short && has(&TITLES, word))
        && (!all(word) || all(name))
        && (has(&ONLY_TITLES, word) || word_beside(rest).is_some_and(|w| has(&RANKS, w)) || starts_a_person(rest))
        && !is_an_office(rest, word)
}

/// Where the name of a person starts that a title or a first name at the end
/// of `before` says: at the first of the titles, the words of a rank and the
/// first names there (`Prime Minister Eliza Jane`).
pub(super) fn person_start(before: &str) -> usize {
    /// The most words before a name, more than names have.
    const MAX_WORDS: usize = 6;
    let mut start = before.len();
    let mut titled = false;
    for at in 0..MAX_WORDS {
        let Some((rest, word)) = sign_before(&before[..start]) else { break };
        let is_title = has(&TITLES, word) || has(&SHORT_TITLES, word);
        let goes_on = is_title || is_clear_first_name(word) || titled && has(&RANKS, word);
        if at > 0 && !(goes_on && word.starts_with(char::is_uppercase)) {
            break;
        }
        titled = is_title;
        start = rest.len();
    }
    start
}

/// The title before the first name at the end of `before`, or before the
/// first names there (`Dr. Mary Ellen`), `None` without one: `true` for a
/// title that makes them the whole name of a person, since ships, schools
/// and inns have those too (`Queen Mary London`, `Lord Nelson Portsmouth`),
/// and `false` for another (`Sir Walter Raleigh`).
pub(super) fn title_of_first_name(before: &str) -> Option<bool> {
    const WHOLE: [&str; 5] = ["king", "lord", "prince", "princess", "queen"];
    /// The most first names that are looked at.
    const MAX_NAMES: usize = 4;
    let (mut rest, mut first) = sign_before(before)?;
    for _ in 0..MAX_NAMES {
        let (next, word) = sign_before(rest)?;
        if has(&WHOLE, word) {
            return Some(true);
        }
        if title_before(rest, first) {
            return Some(false);
        }
        if !is_clear_first_name(word) {
            return None;
        }
        (rest, first) = (next, word);
    }
    None
}

/// Whether a first name is the last word of `before`, the text up to a name.
pub(super) fn first_name_before(before: &str) -> bool {
    let Some((rest, word)) = sign_before(before).filter(|_| !before.trim_end().ends_with('.')) else {
        return false;
    };
    let is_place =
        |w: &str| US_STATES.iter().any(|(state, _)| state.eq_ignore_ascii_case(w)) || english_country(w).is_some();
    let is_name = word.starts_with(char::is_uppercase) && is_clear_first_name(word);
    let starts = || word_beside(rest).is_some_and(|w| has(&JOBS, w)) || starts_a_person(rest);
    is_name && !is_place(word) && starts()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_names_are_in_the_order_the_search_needs() {
        let names: Vec<&str> =
            FIRST_NAMES.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split('\t').next()).collect();
        assert!(names.len() > 4_000 && names.windows(2).all(|w| w[0] < w[1]));
        for name in ["jack", "Eliza", "JOHN", names[0], names[names.len() - 1]] {
            assert!(is_first_name(name), "{name}");
        }
        for word in ["", "warwick", "Zo\u{eb}", "jac", "jackk", "\u{212a}aren"] {
            assert!(!is_first_name(word), "{word}");
        }
        let words: Vec<&str> = NOT_FIRST_NAMES.lines().collect();
        assert_eq!(words.len(), 205);
        assert!(words.windows(2).all(|w| w[0] < w[1]) && FAMILY_NAMES.windows(2).all(|w| w[0] < w[1]));
        assert!(!FAMILY_NAMES.iter().any(|name| super::super::large::is_large(name)));
        for word in words {
            assert!(is_first_name(word), "{word} is no first name of the list");
        }
    }

    #[test]
    fn a_title_or_a_first_name_stands_right_before_a_name() {
        for before in ["Lady ", "Mr. ", "Mr ", "and Dr. ", "Vice-President ", "(Sir "] {
            assert!(title_before(before, "Ogden"), "{before:?}");
        }
        for before in ["", "Lady", "lady ", "Lady. ", "St. ", "Lady, ", "Mr.\n\n", "My lady ", "\u{e9}Mr ", ". "] {
            assert!(!title_before(before, "Ogden"), "{before:?}");
        }
        assert!(first_name_before("poor Jack "));
        for before in ["", "Jack", "jack ", "Jack\n", "Jack. ", "Jack, ", "Will ", "Georgia ", "India ", "Jack\u{301} "]
        {
            assert!(!first_name_before(before), "{before:?}");
        }
    }
}
