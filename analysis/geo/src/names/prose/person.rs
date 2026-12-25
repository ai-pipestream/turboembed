//! The signs that a name is a person's: a title (`Lady Warwick`, `Mr.
//! Ogden`) or a first name (`Jack Lawton`) right before it. In texts with
//! labelled names nearly every name after one of either is a person.

use std::sync::OnceLock;

use super::around::{has, last_word, words_before};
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
/// too little of: words that start a sentence or a headline (`Will London
/// win?`, `Early Boston maps`), months and parts of the world.
const WORDS: [&str; 41] = [
    "al",
    "america",
    "april",
    "art",
    "asia",
    "august",
    "autumn",
    "chance",
    "charity",
    "china",
    "christian",
    "del",
    "don",
    "early",
    "easter",
    "forest",
    "general",
    "german",
    "january",
    "journey",
    "june",
    "liberty",
    "major",
    "may",
    "miles",
    "nova",
    "precious",
    "rich",
    "river",
    "rocky",
    "roman",
    "royal",
    "smith",
    "spring",
    "stone",
    "summer",
    "sunny",
    "sunshine",
    "unique",
    "urban",
    "will",
];

/// The first names given in the United States from 1920 to 2008, one a
/// line in byte order, each with a tab and `m` or `f`. The coreference
/// crate holds the file, and says there where it comes from.
static FIRST_NAMES: &str = include_str!("../../../../coref/src/lexicon/first-names-en.txt");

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

/// Whether a title is the last word of `before`, the text up to a name.
pub(super) fn title_before(before: &str) -> bool {
    let Some(words) = words_before(before) else { return false };
    let (words, short) = words.strip_suffix('.').map_or((words, false), |w| (w, true));
    let word = last_word(words);
    word.starts_with(char::is_uppercase) && (has(&SHORT_TITLES, word) || !short && has(&TITLES, word))
}

/// The first name that is the last word of `before`, the text up to a
/// name, on the line of the name: the lines of a list (`Austin`, `Boston`)
/// are no first and last name.
pub(super) fn first_name_before(before: &str) -> Option<&str> {
    let words = words_before(before)?;
    if before[words.len()..].contains('\n') {
        return None;
    }
    let word = last_word(words);
    let is_place =
        |w: &str| US_STATES.iter().any(|(state, _)| state.eq_ignore_ascii_case(w)) || english_country(w).is_some();
    (word.starts_with(char::is_uppercase) && is_first_name(word) && !has(&WORDS, word) && !is_place(word))
        .then_some(word)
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
        for word in WORDS {
            assert!(is_first_name(word), "{word} is no first name of the list");
        }
    }

    #[test]
    fn a_title_or_a_first_name_stands_right_before_a_name() {
        for before in ["Lady ", "Mr. ", "Mr ", "and DR.\n", "Vice-President ", "(Sir "] {
            assert!(title_before(before), "{before:?}");
        }
        for before in ["", "Lady", "lady ", "Lady. ", "St. ", "Lady, ", "Mr.\n\n", "My lady ", "\u{e9}Mr ", ". "] {
            assert!(!title_before(before), "{before:?}");
        }
        assert_eq!(first_name_before("poor Jack "), Some("Jack"));
        for before in ["", "Jack", "jack ", "Jack\n", "Jack. ", "Jack, ", "Will ", "Georgia ", "India ", "Jack\u{301} "]
        {
            assert_eq!(first_name_before(before), None, "{before:?}");
        }
    }
}
