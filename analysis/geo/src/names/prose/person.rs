//! The signs that a name is a person's: a title (`Lady Warwick`, `Mr.
//! Ogden`) or a first name (`Jack Lawton`) right before it. In texts with
//! labelled names nearly every name after one of either is a person.

use std::sync::OnceLock;

use super::around::{has, is_apostrophe, is_one_space, last_word, word_before, words_before};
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
/// words of other languages (`Nya Bergen`).
static NOT_FIRST_NAMES: &str = include_str!("not_first_names.txt");

/// The words that a sentence starts with before a title or a first name.
/// Another word with a capital there makes both of them the end of a longer
/// name (`Burger King`, `Harbor Dr`, `Park Lane`).
const STARTERS: [&str; 69] = [
    "a",
    "after",
    "and",
    "as",
    "aye",
    "because",
    "but",
    "by",
    "dear",
    "did",
    "do",
    "even",
    "for",
    "from",
    "had",
    "has",
    "he",
    "her",
    "his",
    "i",
    "if",
    "in",
    "is",
    "it",
    "let",
    "like",
    "my",
    "no",
    "now",
    "of",
    "old",
    "on",
    "or",
    "our",
    "please",
    "poor",
    "she",
    "should",
    "since",
    "so",
    "than",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "though",
    "to",
    "under",
    "until",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "while",
    "who",
    "why",
    "will",
    "with",
    "yes",
    "yesterday",
    "today",
    "young",
    "your",
];

/// The names of [`is_common_word_or_name`](crate::is_common_word_or_name)
/// that are in its lists of family names only: no first names, and no words
/// of the American or British list of SCOWL. Sorted by bytes.
const FAMILY_NAMES: [&str; 46] = [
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
    "medina",
    "mendoza",
    "montgomery",
    "newman",
    "padilla",
    "powell",
    "reyes",
    "rivas",
    "rivera",
    "rocha",
    "rosario",
    "salinas",
    "shannon",
    "sidney",
    "thompson",
    "trinidad",
    "trujillo",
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
/// the end of a line or of a field ends a name.
fn sign_before(before: &str) -> Option<(&str, &str)> {
    let words = words_before(before)?;
    if !is_one_space(&before[words.len()..]) {
        return None;
    }
    let words = words.strip_suffix('.').unwrap_or(words);
    // `'Jack Warwick!' he said`
    let word = last_word(words).trim_start_matches(is_apostrophe);
    Some((words.strip_suffix(word)?, word))
}

/// Whether a person's name can start after `rest`, the text before a title
/// or a first name: not inside a longer name (`Harbor Dr. Chicago`, `Burger
/// King London`, `Notre-Dame Paris`) or after a number (`9 Dr`).
fn starts_a_person(rest: &str) -> bool {
    let words = rest.trim_end_matches(|c: char| c.is_whitespace() && c != '\n');
    let word = if let Some(part) = words.strip_suffix('-') {
        last_word(part)
    } else if let Some(short) = words.strip_suffix('.') {
        // `St. Mary Oslo`
        return !last_word(short).eq_ignore_ascii_case("st");
    } else {
        last_word(words)
    };
    let word = word.trim_start_matches(is_apostrophe);
    word.chars().next().is_none_or(char::is_lowercase)
        || has(&["vice"], word)
        || has(&STARTERS, word)
        || has(&TITLES, word)
        || has(&SHORT_TITLES, word)
        || is_clear_first_name(word)
}

/// Whether `rest` and the title `word` after it name an office or what it
/// does (`Office of the Governor Boston`, `Department of Justice Boston`):
/// a title before a name has no `the`, but for a few (`the Emperor`).
fn is_an_office(rest: &str, word: &str) -> bool {
    const OFFICES: [&str; 6] = ["chairman", "governor", "justice", "minister", "president", "secretary"];
    let of = if word.eq_ignore_ascii_case("justice") { "of" } else { "the" };
    has(&OFFICES, word) && word_before(rest).is_some_and(|w| w.eq_ignore_ascii_case(of))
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
        && starts_a_person(rest)
        && !is_an_office(rest, word)
}

/// The first name that is the last word of `before`, the text up to a name.
pub(super) fn first_name_before(before: &str) -> Option<&str> {
    let (rest, word) = sign_before(before).filter(|_| !before.trim_end().ends_with('.'))?;
    let is_place =
        |w: &str| US_STATES.iter().any(|(state, _)| state.eq_ignore_ascii_case(w)) || english_country(w).is_some();
    let is_name = word.starts_with(char::is_uppercase) && is_clear_first_name(word);
    (is_name && !is_place(word) && starts_a_person(rest)).then_some(word)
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
        for word in NOT_FIRST_NAMES.lines() {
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
        assert_eq!(first_name_before("poor Jack "), Some("Jack"));
        for before in ["", "Jack", "jack ", "Jack\n", "Jack. ", "Jack, ", "Will ", "Georgia ", "India ", "Jack\u{301} "]
        {
            assert_eq!(first_name_before(before), None, "{before:?}");
        }
    }
}
