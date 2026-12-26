//! The words around a name that show a place: those before it (`in
//! Reading`, `moved to Austin`, `the city of Denver`) and those after it
//! (`Reading, MA`, `Denver (Colorado)`, `the Phoenix police`, `Sofia is
//! the capital of Bulgaria`). Each form stands before or after far more
//! places than people in texts with labelled names.

use super::around::{has, is_apostrophe, next_word, next_word_or_part, word_before, words_before};
use super::person::is_first_name;
use crate::region::english_country;
use crate::us_states::US_STATES;

/// What the words around a name show.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Evidence {
    None,
    /// A form that people stand in too, though less often (`went to
    /// Shanghai`, `went to Alice`): enough for a name that is no person's.
    Weak,
    /// A form of places.
    Strong,
    /// A form that no common word stands in, in lower case or not (`the
    /// city of reading`).
    Sure,
}

/// The words right before a place: prepositions that a place follows far
/// more often than a person. `at`, `to` and `of` are not among them
/// (`looked at Alice`, `said to Mary`).
pub(super) const PLACE_WORDS: [&str; 13] =
    ["in", "near", "from", "across", "outside", "throughout", "en", "à", "em", "nach", "aus", "naar", "uit"];

/// The words before `to` that make the name after it a place (`moved to
/// Austin`), which `to` alone does not (`said to Austin`).
const TRAVEL: [&str; 19] = [
    "drive",
    "driving",
    "drove",
    "flew",
    "flight",
    "flights",
    "fly",
    "flying",
    "move",
    "moved",
    "moving",
    "relocated",
    "sailed",
    "train",
    "traveled",
    "traveling",
    "travelled",
    "trip",
    "welcome",
];

/// The words before `to` that people follow too.
const GO: [&str; 13] = [
    "came",
    "come",
    "comes",
    "coming",
    "go",
    "goes",
    "going",
    "gone",
    "return",
    "returned",
    "returning",
    "returns",
    "went",
];

/// The words before `at` that make the name after it a place.
const ARRIVE: [&str; 9] = ["arrive", "arrived", "arrives", "arriving", "docked", "land", "landed", "landing", "lands"];

/// The words before `at` that a person follows, or a skill (`good at
/// Reading`).
const LOOK: [&str; 55] = [
    "aimed",
    "anger",
    "angry",
    "bad",
    "barked",
    "beamed",
    "best",
    "better",
    "excellent",
    "fired",
    "frowned",
    "gaze",
    "gazed",
    "gazing",
    "glance",
    "glanced",
    "glancing",
    "glared",
    "glares",
    "good",
    "great",
    "grinned",
    "laugh",
    "laughed",
    "laughing",
    "look",
    "looked",
    "looking",
    "looks",
    "lunged",
    "mad",
    "nodded",
    "nods",
    "peered",
    "point",
    "pointed",
    "pointing",
    "points",
    "screamed",
    "shouted",
    "skilled",
    "smile",
    "smiled",
    "smiling",
    "snapped",
    "sneered",
    "stare",
    "stared",
    "staring",
    "stones",
    "swore",
    "up",
    "waved",
    "winked",
    "yelled",
];

/// The words right before a name that people follow too.
const VISIT: [&str; 4] = ["visit", "visited", "visiting", "visits"];

/// The words before `of` that make the name after it a place.
const PARTS: [&str; 22] = [
    "capital",
    "cities",
    "citizens",
    "city",
    "east",
    "inhabitants",
    "mayor",
    "north",
    "outside",
    "outskirts",
    "people",
    "population",
    "port",
    "residents",
    "south",
    "streets",
    "suburb",
    "suburbs",
    "town",
    "towns",
    "village",
    "west",
];

/// The words after the name of a place that say what of it is meant.
const OF_A_PLACE: [&str; 14] = [
    "airport",
    "area",
    "harbor",
    "harbour",
    "mayor",
    "metro",
    "police",
    "residents",
    "schools",
    "skyline",
    "suburb",
    "suburbs",
    "subway",
    "town",
];

/// What a sentence says a place is (`Alice is a city in Texas`).
const CITIES: [&str; 9] = ["capital", "cities", "city", "port", "seaport", "suburb", "town", "towns", "village"];

/// The words that go on after one of [`CITIES`], unlike a word that it
/// describes (`Alice is a small town girl`).
const GOES_ON: [&str; 17] = [
    "and", "at", "but", "by", "for", "from", "in", "near", "of", "on", "or", "that", "to", "where", "which", "whose",
    "with",
];

/// What the text around a name shows, `before` it and `after` it.
/// `starts` says that it is a word that may start a sentence (`Reading
/// police reports is dull`), so a word after it does not tell there.
pub(super) fn evidence(before: &str, after: &str, starts: bool) -> Evidence {
    if region_after(after, false) || is_a_city(after) {
        return Evidence::Sure;
    }
    let word = word_before(before);
    let form = word.map_or(Evidence::None, |word| before_name(before, word, after));
    if form < Evidence::Strong
        && (word.is_some() || !starts)
        && next_word(after).is_some_and(|w| has(&OF_A_PLACE, w.text))
    {
        return Evidence::Strong;
    }
    form
}

/// As [`evidence`], in a line without capitals, where a name after any
/// `to` is most often a place.
pub(super) fn evidence_without_capitals(before: &str, after: &str) -> Evidence {
    if region_after(after, true) {
        return Evidence::Sure;
    }
    let to = word_before(before).is_some_and(|w| w == "to");
    evidence(before, after, true).max(if to { Evidence::Weak } else { Evidence::None })
}

/// What `word`, the last one of `before`, and the word before it show.
fn before_name(before: &str, word: &str, after: &str) -> Evidence {
    if has(&PLACE_WORDS, word) || word == "À" {
        return Evidence::Strong;
    }
    // `went to Powell's`, `at Nord-Norge`
    let owns = after.starts_with(|c| is_apostrophe(c) || c == '-');
    if has(&VISIT, word) && !owns {
        return Evidence::Weak;
    }
    if !has(&["at", "of", "to"], word) {
        return Evidence::None;
    }
    let words = words_before(before).unwrap_or("");
    let Some(verb) = word_before(&words[..words.len() - word.len()]) else { return Evidence::None };
    let (strong, weak) = match word.as_bytes()[0].to_ascii_lowercase() {
        b'o' if has(&PARTS, verb) => return Evidence::Sure,
        b'o' => (false, false),
        b't' => (has(&TRAVEL, verb), !owns && has(&GO, verb)),
        _ => (!owns && has(&ARRIVE, verb), !owns && !has(&LOOK, verb)),
    };
    match (strong, weak) {
        (true, _) => Evidence::Strong,
        (false, true) => Evidence::Weak,
        (false, false) => Evidence::None,
    }
}

/// Whether `after`, the text after a name, says that it is a city: `is` or
/// `was`, an article, at most three words that describe it and one of
/// [`CITIES`] (`is the second largest city in China`, `was one of the first
/// towns`).
fn is_a_city(after: &str) -> bool {
    /// The most words between the article and the city.
    const MAX_WORDS: usize = 3;
    let word = |text| next_word_or_part(text);
    let one_of = |text, words: &[&str]| word(text).filter(|w| has(words, w.text)).map(|w| w.after);
    let Some(rest) = one_of(after, &["is", "was"]) else { return false };
    let the = |text| one_of(text, &["a", "an", "the"]);
    let rest = the(rest).or_else(|| the(one_of(one_of(rest, &["one"])?, &["of"])?));
    let Some(mut rest) = rest else { return false };
    for _ in 0..=MAX_WORDS {
        let Some(w) = word(rest) else { return false };
        rest = w.after;
        if has(&CITIES, w.text) {
            return word(rest).is_none_or(|w| has(&GOES_ON, w.text));
        }
        if has(&GOES_ON, w.text) {
            return false;
        }
    }
    false
}

/// Whether `after`, the text after a name, starts with a comma or a
/// parenthesis and a US state, its USPS code in capitals, or a country's
/// English name (`, MA 01867`, `, Alabama`, `, Italy`, `, UK`, `
/// (Colorado)`). `any_case` takes the names in lower case, and leaves out
/// the codes, which are words then (`, in`, `, me`).
pub(super) fn region_after(after: &str, any_case: bool) -> bool {
    region(after, any_case).is_some()
}

/// Whether [`region_after`] holds for a name that a title or a first name
/// stands before. A degree is written like a state then (`Jack Ogden, MD,
/// spoke`), so it needs a ZIP Code, and so is the next person of a list
/// (`Eliza Warwick, Georgia and I`).
pub(super) fn region_after_person(after: &str) -> bool {
    const DEGREES: [&str; 4] = ["MA", "MD", "MS", "PA"];
    let Some((name, rest)) = region(after, false) else { return false };
    let zip = || rest.trim_start_matches(' ').bytes().take_while(u8::is_ascii_digit).count() == 5;
    !is_first_name(name) && (!DEGREES.contains(&name) || zip())
}

/// The name that [`region_after`] finds, the longest one, and the text after it.
fn region(after: &str, any_case: bool) -> Option<(&str, &str)> {
    /// The most words a state's or a country's name is read by.
    const MAX_WORDS: usize = 4;
    /// The most bytes looked at, more than those names take.
    const MAX_BYTES: usize = 64;
    let after = after.trim_start_matches(' ');
    let rest = after.strip_prefix(',').or_else(|| after.strip_prefix('('))?;
    let rest = rest.trim_start();
    if !any_case && !rest.starts_with(char::is_uppercase) {
        return None;
    }
    let text = &rest[..rest.floor_char_boundary(MAX_BYTES)];
    let mut ends = [0; MAX_WORDS];
    let mut words = 0;
    for (i, c) in text.char_indices().chain([(text.len(), ' ')]) {
        if c.is_alphanumeric() || is_apostrophe(c) || c == '-' || !c.is_ascii() && !c.is_whitespace() {
            continue;
        }
        ends[words] = i;
        words += 1;
        if c != ' ' || words == MAX_WORDS {
            break;
        }
    }
    let is_region = |name: &str| {
        matches!(name, "UK" | "USA" | "US")
            || any_case && matches!(name, "uk" | "usa")
            || US_STATES.iter().any(|(state, code)| *code == name || state.eq_ignore_ascii_case(name))
            || english_country(name).is_some()
    };
    ends[..words].iter().rev().map(|&end| rest.split_at(end)).find(|(name, _)| is_region(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_follows_a_comma() {
        for after in [
            ", MA",
            ", MA 01867",
            " , Alabama",
            ", New South Wales, Australia",
            ", United States of",
            ", Côte d’Ivoire.",
            " (Colorado)",
            " (Texas, USA)",
            "(Italy)",
        ] {
            assert_eq!(region_after(after, false), !after.contains("Wales"), "{after:?}");
        }
        for after in [
            "",
            ",",
            ", ",
            " MA",
            ", MADE",
            ", Ma",
            ", in Italy",
            "; Italy",
            ", 😀",
            ", M\u{301}A",
            "(",
            " (é)",
            " (St. James)",
        ] {
            assert!(!region_after(after, false), "{after:?}");
        }
    }

    #[test]
    fn a_sentence_says_what_a_city_is() {
        for after in [
            " is a city",
            " is a city in Texas",
            " was the capital of",
            " is the second-largest city in",
            " is one of the oldest towns, and",
            "\nis a small fishing village.",
        ] {
            assert!(is_a_city(after), "{after:?}");
        }
        for after in [
            "",
            " is",
            " is a",
            " is not a city",
            " is a small town girl",
            " is the pride of the city",
            " is a very old and quiet town",
            " is, a city",
            ". Is a city",
            " is a é",
        ] {
            assert!(!is_a_city(after), "{after:?}");
        }
    }

    #[test]
    fn the_word_before_a_name_says_a_place() {
        use Evidence::{None, Strong, Sure, Weak};
        for (before, after, want) in [
            ("in ", "", Strong),
            ("À ", "", Strong),
            ("Welcome to ", "!", Strong),
            ("the port of ", "", Sure),
            ("landed at ", ".", Strong),
            ("landed at ", "’s feet", None),
            ("went to ", ".", Weak),
            ("went to ", "'s", None),
            ("Visiting ", "", Weak),
            ("to ", "", None),
            ("said to ", "", None),
            ("looked at ", "", None),
            ("the hand of ", "", None),
            ("landed. At ", "", None),
            ("é to ", "", None),
        ] {
            assert_eq!(evidence(before, after, true), want, "{before:?} {after:?}");
        }
    }
}
