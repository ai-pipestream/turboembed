//! A place that starts the name of an organisation (`The New York Times`,
//! `Columbia University`) is no place by itself.
//!
//! A capital after a name does not tell: in texts with labelled names the
//! word is as often a part of the place (`New York City`, `Marion
//! County`). So the words themselves are listed, those that end the name
//! of a newspaper, a school, a company or a public body, each class kept
//! because the labels have more organisations than places before its
//! words. The names of teams (`the Chicago Bulls`) have no word in common
//! and are read as places.

use super::around::{Word, has, next_word};

/// The words that end the name of an organisation, or stand near its end
/// (`Times News Service`), in lower case, by class: how many words after
/// the name the last of them stands, and the words. Newspapers have the
/// shortest reach, since `Times` and `Post` are common in headlines.
const HEADS: [(usize, &[&str]); 4] = [
    // `Los Angeles Times`, `Boston Evening Post`.
    (
        2,
        &[
            "chronicle",
            "examiner",
            "gazette",
            "globe",
            "herald",
            "inquirer",
            "journal",
            "observer",
            "post",
            "telegraph",
            "times",
            "tribune",
        ],
    ),
    // `Dover Area High School`.
    (3, &["college", "institute", "polytechnic", "school", "university"]),
    // `New York Stock Exchange`, `Cambridge Energy Research Associates`.
    (3, &["associates", "company", "corp", "corporation", "exchange", "inc", "llc", "ltd", "pictures", "plc"]),
    // `Boston Symphony Orchestra`.
    (3, &["authority", "ballet", "orchestra", "philharmonic", "symphony"]),
];

/// The words that make a place of a name and themselves (`New York City`,
/// `Marion County School Board`), where the search for one of [`HEADS`]
/// ends.
const PLACES: [&str; 5] = ["city", "county", "island", "province", "township"];

/// The words after one of [`HEADS`] that make a building or a street of
/// it (`Boston Post Office`, `London School Road`).
const STREETS: [&str; 6] = ["avenue", "building", "office", "road", "square", "street"];

/// Whether `after`, the text after a name, goes on as the name of an
/// organisation: words with a capital, only space between them, up to one
/// of [`HEADS`].
pub(super) fn organisation_after(after: &str) -> bool {
    let capital = |text| next_word(text).filter(|w: &Word| w.text.starts_with(char::is_uppercase));
    let mut next = capital(after);
    for at in 1.. {
        let Some(word) = next.filter(|w| !has(&PLACES, w.text)) else { break };
        next = capital(word.after);
        if HEADS.iter().any(|(reach, words)| at <= *reach && has(words, word.text)) {
            return !next.is_some_and(|w| has(&STREETS, w.text));
        }
        if HEADS.iter().all(|(reach, _)| at >= *reach) {
            break;
        }
    }
    false
}

/// As [`organisation_after`], in a line without capitals, where nothing but
/// the words themselves shows how far the name goes: one of [`HEADS`] is
/// the next word, or the one after a word such as `high`.
pub(super) fn organisation_after_without_capitals(after: &str) -> bool {
    let Some(mut word) = next_word(after) else { return false };
    if has(&["area", "high", "stock"], word.text) {
        let Some(next) = next_word(word.after) else { return false };
        word = next;
    }
    HEADS.iter().any(|(_, words)| has(words, word.text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_organisation_goes_on_after_its_place() {
        for after in [
            " Times",
            " Times.",
            " Times’s editor",
            " TIMES",
            "\nGlobe and",
            " Area High School",
            " Stock Exchange fell",
            " Journal-Sentinel",
            " Energy Research Associates",
        ] {
            assert!(organisation_after(after), "{after:?}");
        }
        for after in [
            "",
            " ",
            " times",
            ". Times",
            ", Times",
            "\n\nTimes",
            "-Times",
            " City Times",
            " County School Board",
            " Post Office",
            " School Road",
            " Mayor Slams Times",
            " Old Red Big School",
            " Timeſ",
            " É",
            " 😀",
        ] {
            assert!(!organisation_after(after), "{after:?}");
        }
    }

    #[test]
    fn without_capitals_the_words_tell() {
        for after in [" times", " high school.", " area school board", " stock exchange", " university’s"] {
            assert!(organisation_after_without_capitals(after), "{after:?}");
        }
        for after in ["", " ", " high", " area", ", times", " every school", " in school", " é"] {
            assert!(!organisation_after_without_capitals(after), "{after:?}");
        }
    }
}
