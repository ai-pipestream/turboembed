//! What the text around a name makes of it: the country, a part of a longer
//! name (`Bank of England`, `Air France`), a word (`French fries`, `in
//! English`), or a person (`Chad laughed`).

use super::CountryWord;
use super::elsewhere::town;
use super::person::starts_person;
use super::scan::{Found, word_end};
use super::score::Use;

/// The words before `America` that make another place of it.
const AMERICAS: [&str; 6] = ["north", "south", "latin", "central", "spanish", "meso"];
/// The words before `American` that say no country, or not that one.
const AMERICANS: [&str; 10] =
    ["african", "asian", "central", "latin", "meso", "native", "north", "pan", "south", "spanish"];
/// The words before `Indian` that say another people.
const INDIANS: [&str; 3] = ["american", "red", "west"];

/// The words after a nationality word that make a thing of the two and say
/// nothing of the country (`French fries`), each with its nationality word.
const THINGS: [(&str, &[&str]); 18] = [
    ("american", &["cheese", "indian", "indians"]),
    ("belgian", &["waffle", "waffles"]),
    ("brazilian", &["wax"]),
    ("canadian", &["bacon", "geese", "goose"]),
    ("chinese", &["checkers", "lantern", "lanterns", "whispers"]),
    ("cuban", &["sandwich", "sandwiches"]),
    ("danish", &["pastries", "pastry"]),
    ("dutch", &["courage", "oven", "ovens", "treat"]),
    ("english", &["breakfast", "horn", "muffin", "muffins"]),
    (
        "french",
        &[
            "bread", "bulldog", "bulldogs", "door", "doors", "fries", "horn", "kiss", "press", "toast", "window",
            "windows",
        ],
    ),
    ("georgian", &["architecture", "facade", "home", "house", "houses", "mansion", "style", "townhouse"]),
    ("german", &["measles", "shepherd", "shepherds"]),
    ("greek", &["salad", "yogurt", "yoghurt"]),
    ("indian", &["chief", "chiefs", "corn", "ink", "ocean", "reservation", "summer", "territory", "tribe", "tribes"]),
    ("irish", &["coffee", "setter", "setters", "stew"]),
    ("russian", &["dressing", "roulette"]),
    ("swiss", &["chard", "cheese", "roll"]),
    ("turkish", &["bath", "baths", "coffee", "delight"]),
];

/// The words after the name of a country or a region that make a thing of
/// the two (`Bermuda shorts`), each with its name.
const NAMED: [(&str, &[&str]); 8] = [
    ("bermuda", &["grass", "shorts", "triangle"]),
    ("brazil", &["nut", "nuts"]),
    ("canada", &["geese", "goose"]),
    ("guinea", &["fowl", "pig", "pigs"]),
    ("panama", &["hat", "hats"]),
    ("tabasco", &["sauce"]),
    ("turkey", &["burger", "dinner", "sandwich", "sandwiches", "soup"]),
    ("yukon", &["gold", "golds"]),
];

/// The nationality words that are also the names of languages many texts
/// speak of.
const LANGUAGES: [&str; 28] = [
    "bulgarian",
    "chinese",
    "croatian",
    "czech",
    "danish",
    "dutch",
    "english",
    "finnish",
    "french",
    "german",
    "greek",
    "hungarian",
    "icelandic",
    "indonesian",
    "irish",
    "italian",
    "japanese",
    "korean",
    "norwegian",
    "polish",
    "portuguese",
    "romanian",
    "russian",
    "spanish",
    "swedish",
    "turkish",
    "vietnamese",
    "welsh",
];
/// The words after one that is a language.
const OF_LANGUAGE: [&str; 26] = [
    "alphabet",
    "class",
    "classes",
    "dictionary",
    "grammar",
    "language",
    "languages",
    "lesson",
    "lessons",
    "noun",
    "nouns",
    "phrase",
    "phrases",
    "speaker",
    "speakers",
    "speaking",
    "teacher",
    "teachers",
    "translation",
    "translations",
    "tutor",
    "tutors",
    "verb",
    "verbs",
    "word",
    "words",
];
/// The words before one that is a language, when no noun follows it.
const SPEAK: [&str; 20] = [
    "fluent",
    "in",
    "into",
    "knows",
    "learn",
    "learned",
    "learning",
    "speak",
    "speaking",
    "speaks",
    "spoke",
    "spoken",
    "studied",
    "study",
    "studying",
    "taught",
    "teach",
    "teaches",
    "teaching",
    "understand",
];
/// The words that end a phrase, so that a word before them has no noun.
const NO_NOUN: [&str; 24] = [
    "and", "are", "as", "at", "because", "but", "by", "for", "from", "if", "is", "of", "on", "or", "so", "than",
    "that", "to", "was", "when", "where", "which", "while", "with",
];

/// The names that are more often the name of a person.
const PERSONS: [&str; 7] = ["alberta", "chad", "jordan", "saint helena", "saint martin", "st helena", "st martin"];
/// The names that are words too, or the names of more than one place.
const WORDS: [&str; 3] = ["guinea", "reunion", "turkey"];
/// The names that are first those of another place, the state and `New
/// Jersey`, so that no word around them shows the country.
const OTHER_PLACES: [&str; 2] = ["georgia", "jersey"];

/// The words before a place that no person stands after.
const PLACE_WORDS: [&str; 11] =
    ["across", "in", "inside", "into", "near", "outside", "throughout", "toward", "towards", "visit", "visited"];
/// Those that a person stands after too, enough for a name that is a word.
const WEAK_WORDS: [&str; 8] = ["against", "between", "for", "from", "of", "to", "via", "with"];
/// What a country has: the words after its possessive.
const STATE_WORDS: [&str; 16] = [
    "army",
    "border",
    "borders",
    "capital",
    "central",
    "constitution",
    "currency",
    "economy",
    "foreign",
    "government",
    "military",
    "parliament",
    "population",
    "president",
    "prime",
    "supreme",
];

/// The words that start an organisation's, a book's or a battle's name with
/// `of` and a country (`Bank of England`, `Prince of Wales`).
const HEADS: [&str; 25] = [
    "academy",
    "archives",
    "association",
    "atlas",
    "bank",
    "battle",
    "church",
    "college",
    "council",
    "duchess",
    "duke",
    "federation",
    "first",
    "institute",
    "library",
    "museum",
    "press",
    "prince",
    "princess",
    "school",
    "society",
    "union",
    "university",
    "voice",
    "workers",
];
/// The words that start the name of a water or a mountain.
const WATERS: [&str; 12] =
    ["bay", "cape", "gulf", "isthmus", "lake", "mount", "mt", "river", "sea", "strait", "straits", "gulfs"];
/// The words that start an organisation's name right before a country, also
/// where a sentence starts.
const STARTS: [&str; 7] = ["air", "beth", "lord", "miss", "radio", "sir", "team"];
/// The words before a country that name a part of it, or its past.
const PARTS: [&str; 28] = [
    "ancient",
    "central",
    "colonial",
    "continental",
    "east",
    "eastern",
    "greater",
    "imperial",
    "inland",
    "mainland",
    "medieval",
    "metropolitan",
    "modern",
    "north",
    "northeast",
    "northeastern",
    "northern",
    "northwest",
    "northwestern",
    "occupied",
    "post",
    "rural",
    "south",
    "southeast",
    "southern",
    "southwest",
    "west",
    "western",
];
/// The words that a text writes with a capital where a sentence starts, or
/// in a headline, and that belong to no name.
const FUNCTION: [&str; 52] = [
    "a", "about", "after", "against", "all", "also", "although", "an", "and", "are", "as", "at", "because", "before",
    "between", "both", "but", "by", "can", "did", "does", "during", "for", "from", "has", "how", "i", "if", "in",
    "into", "is", "it", "its", "like", "near", "not", "now", "of", "on", "or", "since", "that", "the", "to", "under",
    "was", "what", "when", "where", "while", "why", "with",
];
/// The words after a country that name its offices or the time, and not an
/// organisation.
const OFFICES: [&str; 29] = [
    "ambassador",
    "april",
    "august",
    "congress",
    "december",
    "february",
    "foreign",
    "friday",
    "government",
    "governor",
    "january",
    "july",
    "june",
    "march",
    "may",
    "minister",
    "monday",
    "november",
    "october",
    "parliament",
    "president",
    "prime",
    "saturday",
    "senator",
    "september",
    "sunday",
    "thursday",
    "tuesday",
    "wednesday",
];

fn is(words: &[&str], word: &str) -> bool {
    words.iter().any(|w| w.eq_ignore_ascii_case(word))
}

/// What `text` makes of `found` by the words around it, `None` where it
/// says no country.
pub(super) fn read(text: &str, found: &Found) -> Option<Use> {
    let near = Near::new(text, found);
    if found.word == CountryWord::Nationality { nationality(&near) } else { place(&near, found) }
}

/// A name and the words around it.
struct Near<'t> {
    name: &'t str,
    /// The text before the name and after it.
    before: &'t str,
    after: &'t str,
    /// The word before the name with one space, a line break or a hyphen
    /// between them, and the text before that word.
    last: &'t str,
    before_last: &'t str,
    /// The word after the name, with a space or a line break between them.
    next: &'t str,
}

impl<'t> Near<'t> {
    fn new(text: &'t str, found: &Found) -> Near<'t> {
        let (before, after) = (&text[..found.span.start as usize], &text[found.span.end as usize..]);
        let (last, before_last) = last_word(before);
        Near { name: &text[found.span.range()], before, after, last, before_last, next: next_word(after) }
    }

    /// Whether a title or a first name stands right before the name, on its
    /// line.
    fn follows_person(&self) -> bool {
        let words = self.before.strip_suffix(' ').unwrap_or("");
        if !self.last.is_empty() {
            return words.ends_with(self.last) && starts_person(self.last, false);
        }
        words.strip_suffix('.').is_some_and(|words| starts_person(last_word_of(words), true))
    }

    /// Whether the name is in capitals, so that a capital beside it says
    /// nothing.
    fn in_capitals(&self) -> bool {
        self.name.len() > 4 && !self.name.contains(char::is_lowercase)
    }
}

/// The word that `before` ends with, `""` after a mark, and what stands
/// before it.
fn last_word(before: &str) -> (&str, &str) {
    let words = before.strip_suffix('-').unwrap_or_else(|| before.trim_end());
    let space = &before[words.len()..];
    if space.is_empty() || space.len() > MOST_SPACE || space.matches('\n').count() > 1 {
        return ("", before);
    }
    let start = words.char_indices().rev().find(|&(_, c)| !(c.is_alphanumeric() || matches!(c, '\'' | '\u{2019}')));
    let start = start.map_or(0, |(i, c)| i + c.len_utf8());
    (&words[start..], &words[..start])
}

/// The word that `words` ends with.
pub(super) fn last_word_of(words: &str) -> &str {
    words.rsplit(|c: char| !c.is_alphanumeric()).next().unwrap_or("")
}

/// The most bytes of space between two words of a phrase.
const MOST_SPACE: usize = 64;

/// The word after a name, `""` when a mark or a blank line comes first.
fn next_word(after: &str) -> &str {
    let space = after.bytes().take(MOST_SPACE).take_while(u8::is_ascii_whitespace).count();
    if space == 0 || after[..space].matches('\n').count() > 1 {
        return "";
    }
    &after[space..word_end(after, space)]
}

fn starts_upper(word: &str) -> bool {
    word.starts_with(char::is_uppercase)
}

fn place(near: &Near<'_>, found: &Found) -> Option<Use> {
    let key = near.name.to_ascii_lowercase().replace(". ", " ");
    if near.last.eq_ignore_ascii_case("new") && starts_upper(near.last)
        || key == "america" && is(&AMERICAS, near.last)
        || found.short && (is_word_us(near) || near.after.starts_with("-ASCII"))
    {
        return None;
    }
    if let Some(country) = town(near.after, Some(found.country)) {
        return Some(Use::Town(country));
    }
    if NAMED.iter().any(|(first, next)| *first == key && is(next, near.next)) {
        return None;
    }
    // A state after a first name is an address (`Austin Texas`), but for
    // the family name.
    let family_name = match found.word {
        CountryWord::Region => key == "montana",
        _ => !found.short && !key.contains([' ', '\n']),
    };
    if family_name && near.follows_person() {
        return Some(Use::Person);
    }
    if in_longer_name(near) {
        return Some(Use::Inside);
    }
    if is(&OTHER_PLACES, &key) {
        return Some(Use::Bare);
    }
    let person = is(&PERSONS, &key);
    if !person && !is(&WORDS, &key) {
        return Some(Use::Place);
    }
    // `in Jordan`, and not `in Jordan's face`
    let owns = near.after.starts_with(['\'', '\u{2019}']);
    Some(if has_state_word(near.after) || !owns && is(&PLACE_WORDS, near.last) {
        Use::Place
    } else if !person && is(&WEAK_WORDS, near.last) {
        Use::Likely
    } else {
        Use::Bare
    })
}

/// Whether `US` is the word `us` in a line of capitals, or the reporter of
/// a court between two numbers (`446 U.S. 957`).
fn is_word_us(near: &Near<'_>) -> bool {
    /// How much of the line is read on each side.
    const LINE: usize = 80;
    let digit = |word: &str| word.starts_with(|c: char| c.is_ascii_digit());
    if digit(near.last) && digit(near.next) {
        return true;
    }
    if near.name != "US" {
        return false;
    }
    let in_line = |c: &char| *c != '\n';
    let before = near.before.chars().rev().take(LINE).take_while(in_line);
    let after = near.after.chars().take(LINE).take_while(in_line);
    let (mut upper, mut lower) = (0, 0);
    for c in before.chain(after) {
        upper += usize::from(c.is_uppercase());
        lower += usize::from(c.is_lowercase());
    }
    upper > 3 && lower < 3
}

fn in_longer_name(near: &Near<'_>) -> bool {
    // `Bank of England`, `Gulf of Mexico`, `University of the Philippines`
    let mut of = (near.last, near.before_last);
    if of.0.eq_ignore_ascii_case("the") {
        of = last_word(of.1);
    }
    if of.0.eq_ignore_ascii_case("of") {
        let (head, _) = last_word(of.1);
        if starts_upper(head) && (is(&HEADS, head) || is(&WATERS, head)) {
            return true;
        }
    }
    // A line break or more space parts headings and the fields of a table.
    let starts = starts_upper(near.last) && near.before[near.before_last.len() + near.last.len()..] == *" ";
    if starts && (is(&STARTS, near.last) || is(&WATERS, near.last)) {
        return true;
    }
    if near.in_capitals() {
        return false;
    }
    let first = last_word(near.before_last).0.is_empty();
    if starts && !first && !is(&FUNCTION, near.last) && !is(&PARTS, near.last) {
        return true;
    }
    near.after.strip_prefix(' ').is_some_and(starts_upper) && !is(&FUNCTION, near.next) && !is(&OFFICES, near.next)
}

/// Whether a possessive and a word of a state come after the name
/// (`Turkey's parliament`).
fn has_state_word(after: &str) -> bool {
    let rest = after.strip_prefix("'s").or_else(|| after.strip_prefix("\u{2019}s"));
    rest.is_some_and(|rest| is(&STATE_WORDS, next_word(rest)))
}

fn nationality(near: &Near<'_>) -> Option<Use> {
    let word = near.name.to_ascii_lowercase();
    let word = word.as_str();
    let before = |words: &[&str]| is(words, near.last);
    let thing = THINGS.iter().any(|(first, next)| *first == word && is(next, near.next));
    if thing
        || word.starts_with("american") && before(&AMERICANS)
        || word.starts_with("indian") && before(&INDIANS)
        || is(&LANGUAGES, word) && is_language(near)
        || word.starts_with("dane") && before(&["great"])
        // `Polish the table`
        || word == "polish" && near.last.is_empty() && is(&["it", "the", "your"], near.next)
    {
        return None;
    }
    Some(if near.follows_person() { Use::Person } else { Use::Nationality })
}

/// Whether the words beside the name say that it is a place
/// (`in Holland`, `Holland's government`).
pub(super) fn shows_place(text: &str, found: &Found) -> bool {
    let near = Near::new(text, found);
    let owns = near.after.starts_with(['\'', '\u{2019}']);
    found.word != CountryWord::Nationality && (has_state_word(near.after) || !owns && is(&PLACE_WORDS, near.last))
}

/// Whether the name of a language is meant (`in English`, `the French word`,
/// `Spanish-speaking`).
fn is_language(near: &Near<'_>) -> bool {
    let part = near.after.strip_prefix('-').map_or("", |rest| &rest[..word_end(rest, 0)]);
    is(&OF_LANGUAGE, near.next)
        || is(&["language", "speaking"], part)
        || (is(&SPEAK, near.last) || near.last == "from" && last_word(near.before_last).0 == "translated")
            && (near.next.is_empty() || is(&NO_NOUN, near.next))
}
