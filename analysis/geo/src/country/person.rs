//! The signs that the name of a country or a nationality word is a person's:
//! a title (`Judge Holland`) or a first name (`Peter Cuban`) right before it.
//! The lists of the place names in [`names`](crate::names) are read here for
//! names that are no cities.

use std::sync::OnceLock;

/// The titles a family name follows. `President`, `Minister` and `King` are
/// not among them, since a country follows them too in a headline
/// (`President Peru visit`).
const TITLES: [&str; 40] = [
    "capt",
    "captain",
    "coach",
    "col",
    "colonel",
    "congressman",
    "congresswoman",
    "constable",
    "detective",
    "det",
    "doctor",
    "dr",
    "father",
    "inspector",
    "judge",
    "justice",
    "lady",
    "lieutenant",
    "lord",
    "lt",
    "miss",
    "mr",
    "mrs",
    "ms",
    "officer",
    "pastor",
    "pfc",
    "prof",
    "professor",
    "rabbi",
    "rep",
    "rev",
    "reverend",
    "sen",
    "senator",
    "sergeant",
    "sgt",
    "sheriff",
    "sir",
    "sister",
];

/// The first names given in the United States from 1920 to 2008, one a line
/// in byte order, each with a tab and `m` or `f`.
static FIRST_NAMES: &str = include_str!("../../../coref/src/lexicon/first-names-en.txt");
/// Those of them that are words, months or places too, one a line in byte
/// order.
static NOT_FIRST_NAMES: &str = include_str!("../names/prose/not_first_names.txt");
/// Those of [`NOT_FIRST_NAMES`] that are clear before a country or a
/// nationality word: no place `Dawn France`, and no `sean` of Spanish.
const CLEAR_HERE: [&str; 6] = ["ben", "dan", "dawn", "ed", "grant", "sean"];
/// First names that are more often the city a country's name comes after
/// (`Florence Italy`, `Sydney Australia`).
const CITIES: [&str; 14] = [
    "adelaide", "cairo", "chelsea", "florence", "jackson", "kingston", "lima", "london", "lourdes", "madison", "milan",
    "paris", "santiago", "sydney",
];

/// Whether `word`, the text right before a name with one space between
/// them, is a title or a first name. `dot` says that a dot came behind it.
pub(super) fn starts_person(word: &str, dot: bool) -> bool {
    if !word.starts_with(char::is_uppercase) {
        return false;
    }
    let word = word.to_ascii_lowercase();
    TITLES.contains(&word.as_str()) || !dot && is_first_name(&word)
}

/// Whether the name at `at` of `text` stands right behind a title or a first
/// name (`Tony Windsor`).
pub(crate) fn is_behind_first_name(text: &str, at: usize) -> bool {
    let Some(before) = text[..at].strip_suffix(' ') else { return false };
    starts_person(super::context::last_word_of(before), false)
}

fn is_first_name(word: &str) -> bool {
    static NAMES: OnceLock<[Vec<&'static str>; 2]> = OnceLock::new();
    let [names, words] = NAMES.get_or_init(|| {
        let names = FIRST_NAMES.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split('\t').next());
        [names.collect(), NOT_FIRST_NAMES.lines().collect()]
    });
    names.binary_search(&word).is_ok()
        && (words.binary_search(&word).is_err() || CLEAR_HERE.contains(&word))
        && !CITIES.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_title_or_a_first_name_starts_a_person() {
        assert!(NOT_FIRST_NAMES.lines().is_sorted());
        for word in ["Mark", "TOM", "Judge", "Dawn", "Jimmy", "Coach"] {
            assert!(starts_person(word, false), "{word}");
        }
        assert!(starts_person("Mr", true) && starts_person("Sen", true));
        for word in ["mark", "May", "Chad", "Will", "Paris", "The", "President", "", "Zona"] {
            assert!(!starts_person(word, false), "{word}");
        }
        // `He saw Tom. Holland was next.`
        assert!(!starts_person("Tom", true));
    }

    #[test]
    fn a_name_stands_right_behind_a_first_name() {
        let behind = |text: &str| is_behind_first_name(text, text.find("Windsor").unwrap());
        assert!(behind("Tony Windsor") && behind("Judge Windsor") && behind("(Tony Windsor"));
        for text in ["Windsor", " Windsor", "Tony, Windsor", "Tony  Windsor", "Tony. Windsor", "Greater Windsor"] {
            assert!(!behind(text), "{text}");
        }
    }
}
