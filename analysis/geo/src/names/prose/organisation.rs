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

use super::around::{Word, has, is_one_space, next_word, word_before};
use super::evidence::PLACE_WORDS;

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
/// it, or the name of a field (`Boston Post Office`, `London School Road`,
/// `London Post code W1`), with a capital or not.
const STREETS: [&str; 7] = ["avenue", "building", "code", "office", "road", "square", "street"];

/// Those of [`HEADS`] that start a sentence far more often than they end a
/// name right after its place (`He moved to Chicago` and on the next line
/// `School starts on Monday.`), but for one that goes on (`School Board`)
/// or that ends its sentence there (`at Oxford` and then `University.`).
const STARTS: [&str; 7] = ["authority", "college", "company", "exchange", "institute", "school", "university"];

/// The words after one of [`HEADS`] on a new line that make a heading or a
/// sentence of it (`University of Alcala`, `Times were good.`).
const NO_NAME: [&str; 6] = ["are", "by", "college", "have", "of", "were"];

/// Whether the name after `before` is by itself on its line, in a cell of a
/// table or in a field, after a colon and at most three words (`City:
/// Boston`, not `He went on with it. New York: Boston`). It looks back to
/// the last colon and the few words before it, so a long line takes no more
/// time a name than a short one.
fn is_alone(before: &str) -> bool {
    /// The most words before the colon of a field.
    const MAX_WORDS: usize = 3;
    const ENDS: [char; 4] = ['\n', '|', '\t', ':'];
    let start = before.rfind(ENDS).map_or(0, |i| i + 1);
    if !is_empty(&before[start..]) {
        return false;
    }
    let Some(field) = before[..start].strip_suffix(':') else { return true };
    let mut words = 0;
    let mut in_word = false;
    for c in field.chars().rev().take_while(|c| !ENDS[..3].contains(c)) {
        words += usize::from(!c.is_whitespace() && !in_word);
        in_word = !c.is_whitespace();
        if words > MAX_WORDS {
            return false;
        }
    }
    true
}

/// Whether `value`, the text up to a name on its line or in its field, has
/// no word: at most a number or a letter (`12. Madrid`, `A. Madrid`).
fn is_empty(value: &str) -> bool {
    value.split(|c: char| !c.is_alphabetic()).all(|word| word.chars().nth(1).is_none())
}

/// Whether the name after `before` comes right after a colon, however long
/// the text before that is (`City of birth of the applicant: Boston`).
fn after_colon(before: &str) -> bool {
    before.rfind([':', '\n', '\t', '|']).is_some_and(|i| before[i..].starts_with(':') && is_empty(&before[i + 1..]))
}

/// Whether a colon ends the name of a field that starts before `after`, at
/// most `words` words later on the same line (`name: Acme`).
fn colon_after(mut after: &str, words: usize) -> bool {
    for _ in 0..=words {
        let rest = after.trim_start_matches([' ', '\t']);
        if rest.starts_with(':') {
            return true;
        }
        match next_word(after) {
            Some(word) if !after.starts_with(['\n', '\r']) => after = word.after,
            _ => return false,
        }
    }
    false
}

/// The next word of an organisation's name, one space or a line break away.
/// A word that starts the name of the next field is none: on the next line
/// (`City: Boston` and then `Company: Acme Tools`, `Post code: 02118`), or
/// after a place that follows a colon (`City: Boston Company name: Acme`).
pub(super) fn next_in_name<'t>(before: &str, after: &'t str) -> Option<Word<'t>> {
    let word = next_word(after)?;
    let gap = &after[..after.len() - after.trim_start().len()];
    let breaks = gap.contains('\n');
    if !(breaks || is_one_space(gap)) || gap.contains('\t') {
        return None;
    }
    let names_a_field = breaks && colon_after(word.after, 1) || colon_after(word.after, 3) && after_colon(before);
    (!names_a_field).then_some(word)
}

/// The word after a place's name when the name of an organisation can go on
/// with it. Over a line break it does only in a sentence (`in the New York`
/// and then `Times`): not after a name that is by itself on its line or in
/// its field, and not where a new name or sentence starts ([`STARTS`],
/// [`NO_NAME`]).
fn first_in_name<'t>(before: &str, after: &'t str) -> Option<Word<'t>> {
    let word = next_in_name(before, after)?;
    if !is_one_space(&after[..after.len() - after.trim_start().len()]) {
        let next = next_word(word.after).map_or("", |w| w.text);
        let ends = word.after.starts_with(['.', ',', ';', ')']);
        let starts = has(&STARTS, word.text) && !next.starts_with(char::is_uppercase) && !ends;
        if starts || has(&NO_NAME, next) || is_alone(before) {
            return None;
        }
    }
    Some(word)
}

/// Whether a name, `before` and `after` the text around it, goes on as the
/// name of an organisation: words with a capital, only space between them,
/// up to one of [`HEADS`]. After a word such as `in` the place is most often
/// one, and another name comes after it (`In Detroit Ford Motor Company
/// announced`), so only the next word counts (`in London University`), and
/// not the first part of one (`in London Post-Brexit rules`).
pub(super) fn organisation_after(before: &str, after: &str) -> bool {
    last_word_of_organisation(before, after).is_some()
}

/// The word that ends the organisation's name after a place that starts it,
/// in a line without capitals (`caseless`) or another.
pub(super) fn ends_organisation<'t>(before: &str, after: &'t str, caseless: bool) -> Option<Word<'t>> {
    if caseless { last_word_without_capitals(before, after) } else { last_word_of_organisation(before, after) }
}

/// Whether `word` ends the names of organisations.
pub(super) fn is_head(word: &str) -> bool {
    HEADS.iter().any(|(_, words)| has(words, word))
}

fn last_word_of_organisation<'t>(before: &str, after: &'t str) -> Option<Word<'t>> {
    let is_capital = |w: &Word| w.text.starts_with(char::is_uppercase);
    let after_in = word_before(before).is_some_and(|w| has(&PLACE_WORDS, w));
    let max = if after_in { 1 } else { usize::MAX };
    let mut next = first_in_name(before, after).filter(is_capital).filter(|w| !after_in || !w.after.starts_with('-'));
    for at in 1..=max {
        let Some(word) = next.filter(|w| !has(&PLACES, w.text)) else { break };
        let after_it = next_in_name(before, word.after);
        if HEADS.iter().any(|(reach, words)| at <= *reach && has(words, word.text)) {
            return (!after_it.is_some_and(|w| has(&STREETS, w.text))).then_some(word);
        }
        next = after_it.filter(is_capital);
        if HEADS.iter().all(|(reach, _)| at >= *reach) {
            break;
        }
    }
    None
}

/// As [`organisation_after`], in a line without capitals, where nothing but
/// the words themselves shows how far the name goes: one of [`HEADS`] is
/// the next word, or the one after a word such as `high`.
pub(super) fn organisation_after_without_capitals(before: &str, after: &str) -> bool {
    last_word_without_capitals(before, after).is_some()
}

fn last_word_without_capitals<'t>(before: &str, after: &'t str) -> Option<Word<'t>> {
    let mut word = first_in_name(before, after)?;
    if has(&["area", "high", "stock"], word.text) {
        word = next_in_name(before, word.after)?;
    }
    let is_street = || next_in_name(before, word.after).is_some_and(|w| has(&STREETS, w.text));
    (is_head(word.text) && !is_street()).then_some(word)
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
            ("Name:\nat ", "\nUniversity."),
            ("É: at ", " Energy Research\nAssociates"),
            ("", " High\nSchool"),
            ("City: ", " School"),
            ("", " Times: the paper"),
            ("the Mayor said: in ", " Times: the paper"),
            ("in ", " University"),
            ("in the ", " Ford Motor Company"),
            ("at the ", "\nSchool Board"),
            ("He went on (p. 7). London: ", "\nUniversity Press"),
            ("one two three four: ", "\nTimes"),
        ] {
            assert!(organisation_after(before, after), "{before:?} {after:?}");
        }
        for (before, after) in [
            ("", "\nTimes"),
            ("Dear Sir\n  ", "\nUniversity"),
            ("City: ", "\nTimes"),
            ("Place of birth: ", "\nUniversity"),
            ("one two\u{a0}three  : ", "\nTimes"),
            ("one two three four\n: ", "\nTimes"),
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
            ("lives in ", "\nUniversity fees"),
            ("He walked through ", "\nExchange rates"),
            ("Flying to ", "\nTimes were"),
            // A tab or more space parts fields.
            ("City: ", "   School"),
            ("", "\tCompany"),
            ("", " \tCompany"),
            ("", " High  School"),
            ("City: ", " Company: Acme"),
            // The next name after a place.
            ("In ", " Ford Motor Company"),
            ("Yesterday in ", " Sony Corp."),
            ("In ", " Post-Brexit rules"),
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
