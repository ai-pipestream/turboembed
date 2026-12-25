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

/// Those of [`HEADS`] that start a sentence far more often than they end a
/// name right after its place (`He moved to Chicago` and on the next line
/// `School starts on Monday.`), but for one that goes on (`School Board`).
const STARTS: [&str; 2] = ["company", "school"];

/// Whether `after`, the text after a name or a word, has a line break
/// before its next word.
fn breaks(after: &str) -> bool {
    after[..after.len() - after.trim_start().len()].contains('\n')
}

/// The next word of an organisation's name. A word on the next line is
/// none when a colon follows it: it names a field (`City: Boston` and then
/// `Company: Acme Tools`).
fn next_in_name(after: &str) -> Option<Word<'_>> {
    next_word(after).filter(|w| !(breaks(after) && w.after.trim_start_matches([' ', '\t']).starts_with(':')))
}

/// Whether a name, `before` the text up to it, is by itself so far on its
/// line (`12. Madrid`) or in its field of a list or a table (`City: Boston`,
/// not `He went on. New York: Boston`).
fn is_alone(before: &str) -> bool {
    /// The most words before the colon of a field.
    const MAX_WORDS: usize = 3;
    let line = before.rsplit(['\n', '|', '\t']).next().unwrap_or(before);
    let value = match line.rsplit_once(':') {
        Some((label, value)) if label.split_whitespace().nth(MAX_WORDS).is_none() => value,
        _ => line,
    };
    !value.contains(char::is_alphabetic)
}

/// The word after a place's name when the name of an organisation can go on
/// with it. Over a line break it does only in a sentence (`in the New York`
/// and then `Times`): not after a name that [`is_alone`], and not where a
/// new name or sentence starts (`University of Alcala`, [`STARTS`]).
fn first_in_name<'t>(before: &str, after: &'t str) -> Option<Word<'t>> {
    let word = next_in_name(after)?;
    if breaks(after) {
        let next = next_word(word.after).map_or("", |w| w.text);
        let starts = has(&STARTS, word.text) && !next.starts_with(char::is_uppercase);
        if starts || next == "of" || is_alone(before) {
            return None;
        }
    }
    Some(word)
}

/// Whether a name, `before` and `after` the text around it, goes on as the
/// name of an organisation: words with a capital, only space between them,
/// up to one of [`HEADS`].
pub(super) fn organisation_after(before: &str, after: &str) -> bool {
    let is_capital = |w: &Word| w.text.starts_with(char::is_uppercase);
    let mut next = first_in_name(before, after).filter(is_capital);
    for at in 1.. {
        let Some(word) = next.filter(|w| !has(&PLACES, w.text)) else { break };
        next = next_in_name(word.after).filter(is_capital);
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
pub(super) fn organisation_after_without_capitals(before: &str, after: &str) -> bool {
    let Some(mut word) = first_in_name(before, after) else { return false };
    if has(&["area", "high", "stock"], word.text) {
        let Some(next) = next_in_name(word.after) else { return false };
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
            assert!(organisation_after("in the ", after), "{after:?}");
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
            assert!(!organisation_after("in the ", after), "{after:?}");
        }
    }

    #[test]
    fn over_a_line_break_a_sentence_goes_on_and_a_field_or_a_list_does_not() {
        for (before, after) in [
            ("in the ", "\nTimes last week"),
            ("in the ", "\r\n    Times"),
            ("Name:\nat ", "\nUniversity"),
            ("É: at ", " Energy Research\nAssociates"),
            ("", " High\nSchool"),
            ("City: ", " School"),
            ("", " Times: the paper"),
            ("at the ", "\nSchool Board"),
            ("He went on (p. 7). London: ", "\nUniversity Press"),
        ] {
            assert!(organisation_after(before, after), "{before:?} {after:?}");
        }
        for (before, after) in [
            ("", "\nTimes"),
            ("Dear Sir\n  ", "\nUniversity"),
            ("City: ", "\nTimes"),
            ("Place of birth: ", "\nUniversity"),
            ("moved to ", "\nCompany"),
            ("| ", "\nTimes"),
            ("City\t", "\nTimes"),
            ("12. ", "\nUniversity"),
            ("in ", "\nUniversity: Imperial"),
            ("in ", "\nTimes :"),
            ("in ", " High\nSchool: Imperial"),
            ("in ", "\nUniversity of Alcala"),
            ("moved to ", "\nSchool starts"),
            ("moved to ", "\n\nTimes"),
        ] {
            assert!(!organisation_after(before, after), "{before:?} {after:?}");
        }
    }

    #[test]
    fn without_capitals_the_words_tell() {
        for after in [" times", " high school.", " area school board", " stock exchange", " university’s"] {
            assert!(organisation_after_without_capitals("", after), "{after:?}");
        }
        for after in ["", " ", " high", " area", ", times", " every school", " in school", " é"] {
            assert!(!organisation_after_without_capitals("", after), "{after:?}");
        }
    }
}
