//! Which of a gazetteer's names in running text are places.
//!
//! A match key folds case and accents, so a gazetteer's names also match
//! words (`nice`, `same`, `reading`), single letters (`s` in `the
//! buyer’s`, `20 C`; the bundled table writes `S` for São Paulo and `C`
//! for Córdoba) and first names (`Alice`, `David`). [`NamePolicy::Prose`]
//! leaves them out by what the text itself shows, with no model:
//!
//! 1. A name is written as one: it does not start in lower case, and its
//!    last word holds a capital (`Coeur d'Alene`).
//! 2. A name of one word has three letters or more.
//! 3. A name of one word that is also a common English word or a common
//!    first or family name ([`is_common_word_or_name`]), or a word of
//!    another language ([`OTHER_LANGUAGES`]), needs evidence that it is a
//!    place: one of [`PLACE_WORDS`] before it (`in Reading`), `to` after
//!    one of [`TRAVEL`] (`moved to Austin`), a comma and a country or a US
//!    state after it (`Reading, MA`), or a place next to it in a list or a
//!    route (`Boston, Austin and Phoenix`, `from Nice to Reading`).
//! 4. So does any other name of one word where a sentence starts, or
//!    after a mark, when the text also writes the word in lower case
//!    (`Medan han sov` beside `medan`). Only sentences give words a
//!    capital, so inside one the capital is enough (`till Medan`).
//!
//! 5. A name that starts the name of an organisation is none by itself,
//!    whatever stands before it (`in the New York Times`, `at Columbia
//!    University`): the words of [`organisation`] tell.
//!
//! 6. A name of one word right after a title or a first name is a
//!    person's (`Lady Warwick`, `Jack Lawton`), and it needs evidence
//!    wherever else the text has it (`Warwick laughed`). A text that shows
//!    it as a place too (`in Paris` beside `Miss Paris`) keeps the others.
//!
//! A name also ends before a possessive `'s` (`Oslo's harbour`).
//!
//! A script without case has no such signs, and its names are read as
//! they stand. A text all in lower case has no place.

use turbo_glossary::Candidate;
use turbo_glossary_layers::EntryIx;

mod around;
mod organisation;
mod person;

use around::word_before;
use organisation::organisation_after;
use person::{first_name_before, title_before};

use super::NameFinder;
use super::common_words::is_common_word_or_name;
use crate::region::english_country;
use crate::us_states::US_STATES;

/// The words before a name that make a doubtful one a place: prepositions
/// that a place follows far more often than a person. `at`, `to` and
/// `of` are not among them (`looked at Alice`, `said to Mary`).
const PLACE_WORDS: [&str; 13] =
    ["in", "near", "from", "across", "outside", "throughout", "en", "à", "em", "nach", "aus", "naar", "uit"];

/// The words before `to` that make the name after it a place (`moved to
/// Austin`), which `to` alone does not (`said to Austin`).
const TRAVEL: [&str; 18] = [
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
];

/// What stands between two places of a list or a route (`Boston, Austin
/// and Phoenix`, `from Nice to Reading`).
const LIST_GAPS: [&str; 8] = [", ", " and ", ", and ", " or ", " to ", " und ", " et ", " y "];

/// The keys of the bundled table that are words of a language other than
/// English and start many sentences in it (the Danish `hun`, the Finnish
/// `jos`, the Spanish `como`), all of them in a list of `turbo-stopword`,
/// or that German, which writes nouns with a capital, uses inside a
/// sentence (`das Essen`, `am Ende`), and the English words of three
/// letters, which the common words leave out. Sorted by bytes.
const OTHER_LANGUAGES: [&str; 17] = [
    "buy", "como", "elk", "ende", "essen", "faro", "gay", "hof", "hue", "hun", "jos", "leo", "man", "nord", "sur",
    "van", "voi",
];

/// Which of the names a [`NameFinder`] finds a step writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NamePolicy {
    /// Every run of words that folds to a key of the gazetteer, whatever
    /// its case: for a list of names, or a gazetteer of a caller's own.
    #[default]
    All,
    /// The names that running text writes and uses as places: capitals,
    /// three letters or more, and evidence for a name that is also a word
    /// or a person's (`Reading`, `Florence`).
    Prose,
}

/// Leaves the candidates that are places in running text. `lower` is a
/// buffer.
pub(super) fn keep_places(
    finder: &NameFinder<'_>,
    text: &str,
    candidates: &mut Vec<Candidate>,
    lower: &mut Vec<EntryIx>,
    verdicts: &mut Vec<Verdict>,
) {
    let one_word = |c: &Candidate| finder.key(c.entry).is_some_and(|key| !key.contains(' '));
    // The finder matches in any case, so the words the text writes in
    // lower case are among the candidates already.
    lower.clear();
    lower.extend(candidates.iter().filter(|c| starts_lower(&text[c.span.range()]) && one_word(c)).map(|c| c.entry));
    lower.sort_unstable();
    lower.dedup();
    candidates.sort_unstable_by_key(|c| (c.span.start, c.span.end));
    verdicts.clear();
    verdicts.extend((0..candidates.len()).map(|i| verdict(finder, text, candidates, i, lower)));
    refuse_inside_organisations(candidates, verdicts);
    settle_persons(candidates, verdicts, lower);
    // A list says what its members are: a doubtful name next to a place
    // is one too, from the front and then from the back.
    let gap = |from: u32, to: u32| from < to && LIST_GAPS.contains(&&text[from as usize..to as usize]);
    let mut end = 0;
    for (c, v) in candidates.iter().zip(verdicts.iter_mut()) {
        let listed = || !text[end as usize..].starts_with(',') || ends_item(&text[c.span.end as usize..]);
        if *v == Verdict::Doubtful && end > 0 && gap(end, c.span.start) && listed() {
            *v = Verdict::Place;
        }
        if *v == Verdict::Place {
            end = c.span.end;
        }
    }
    let mut start = 0;
    for (c, v) in candidates.iter().zip(verdicts.iter_mut()).rev() {
        if *v == Verdict::Doubtful && gap(c.span.end, start) {
            *v = Verdict::Place;
        }
        if *v == Verdict::Place {
            start = c.span.start;
        }
    }
    let mut at = 0;
    candidates.retain(|_| {
        at += 1;
        verdicts[at - 1] == Verdict::Place
    });
}

/// Decides the names with a capital and nothing else: places, but for
/// those the text gives to a person elsewhere (`Lady Warwick`) and shows
/// as a place nowhere (`in Warwick`), which need evidence. `persons` is a
/// buffer.
fn settle_persons(candidates: &[Candidate], verdicts: &mut [Verdict], persons: &mut Vec<EntryIx>) {
    let of = |verdicts: &[Verdict], verdict: Verdict, into: &mut Vec<EntryIx>| {
        let from = into.len();
        into.extend(candidates.iter().zip(verdicts).filter(|(_, v)| **v == verdict).map(|(c, _)| c.entry));
        into[from..].sort_unstable();
    };
    persons.clear();
    of(verdicts, Verdict::Person, persons);
    let split = persons.len();
    if split > 0 {
        of(verdicts, Verdict::Place, persons);
    }
    let (persons, places) = persons.split_at(split);
    for (c, v) in candidates.iter().zip(verdicts).filter(|(_, v)| **v == Verdict::Written) {
        let person = persons.binary_search(&c.entry).is_ok() && places.binary_search(&c.entry).is_err();
        *v = if person { Verdict::Doubtful } else { Verdict::Place };
    }
}

/// Leaves out the names inside one that starts an organisation's (`San` in
/// `San Gabriel Valley Tribune`). `candidates` are in order of their start.
fn refuse_inside_organisations(candidates: &[Candidate], verdicts: &mut [Verdict]) {
    for (i, c) in candidates.iter().enumerate() {
        if verdicts[i] != Verdict::Organisation {
            continue;
        }
        let before = candidates[..i].iter().rev().take_while(|n| n.span.start >= c.span.start).count();
        let after = candidates[i..].iter().take_while(|n| n.span.start < c.span.end).count();
        for (n, v) in candidates[i - before..i + after].iter().zip(&mut verdicts[i - before..i + after]) {
            if n.span.end <= c.span.end {
                *v = Verdict::Organisation;
            }
        }
    }
}

/// What the text around a candidate says of it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    /// A word, a letter or a first name.
    No,
    /// The start of an organisation's name, and so are the names in it.
    Organisation,
    /// A name after a title or a first name.
    Person,
    /// A name that is also a word or a person's, with no evidence.
    Doubtful,
    /// A name of one word with a capital and nothing else, a place unless
    /// the text gives it to a person elsewhere.
    Written,
    /// A name of more words, or one with evidence.
    Place,
}

fn verdict(finder: &NameFinder<'_>, text: &str, candidates: &[Candidate], i: usize, lower: &[EntryIx]) -> Verdict {
    let c = &candidates[i];
    let name = &text[c.span.range()];
    let Some(key) = finder.key(c.entry) else { return Verdict::No };
    if starts_lower(name) || !capital_in_last_word(name, key) {
        return Verdict::No;
    }
    if organisation_after(&text[c.span.end as usize..]) {
        return Verdict::Organisation;
    }
    if key.contains(' ') || !name.starts_with(char::is_uppercase) {
        return Verdict::Place;
    }
    if name.chars().nth(2).is_none() {
        return Verdict::No;
    }
    let text_before = &text[..c.span.start as usize];
    if title_before(text_before)
        || first_name_before(text_before).is_some_and(|_| !place_before(finder, text, candidates, i))
    {
        return Verdict::Person;
    }
    let before = word_before(text_before);
    let doubtful = is_common_word_or_name(key)
        || OTHER_LANGUAGES.binary_search(&key).is_ok()
        || before.is_none() && lower.binary_search(&c.entry).is_ok();
    let is = |words: &[&str], w: &str| words.iter().any(|p| p.eq_ignore_ascii_case(w));
    let evidence = || {
        before.is_some_and(|w| {
            is(&PLACE_WORDS, w)
                || w == "À"
                || w.eq_ignore_ascii_case("to")
                    && word_before(&text_before[..text_before.trim_end().len() - w.len()])
                        .is_some_and(|v| is(&TRAVEL, v))
        }) || region_after(&text[c.span.end as usize..])
    };
    if evidence() {
        Verdict::Place
    } else if doubtful {
        Verdict::Doubtful
    } else {
        Verdict::Written
    }
}

/// Whether the word before candidate `i` is a place's name or the end of
/// one, and no word or person's name as well (`San Diego Boston`).
fn place_before(finder: &NameFinder<'_>, text: &str, candidates: &[Candidate], i: usize) -> bool {
    /// How many candidates before this one are looked at, more than end at
    /// one word.
    const LOOK_BACK: usize = 16;
    let end = text[..candidates[i].span.start as usize].trim_end().len();
    let mut near = candidates[..i].iter().rev().take(LOOK_BACK).filter(|n| n.span.end as usize == end);
    near.any(|n| finder.key(n.entry).is_some_and(|key| !is_common_word_or_name(key)))
}

/// Whether a list goes on or ends at `after`, the text after a name: at
/// a mark, the end of a line or one of [`LIST_GAPS`], and not at the word
/// of a sentence (`In London, Alice went home`).
fn ends_item(after: &str) -> bool {
    LIST_GAPS.iter().any(|gap| after.starts_with(gap))
        || after.chars().next().is_none_or(|c| !(c.is_alphanumeric() || matches!(c, ' ' | '-' | '\'' | '\u{2019}')))
}

fn starts_lower(name: &str) -> bool {
    name.starts_with(char::is_lowercase)
}

/// Whether the last word of `name`, whose match key is `key`, holds a
/// letter that is not in lower case (`Rio de Janeiro`, `Coeur d'Alene`,
/// not `Bath time`).
fn capital_in_last_word(name: &str, key: &str) -> bool {
    if !key.contains(' ') {
        return true;
    }
    let last = name.rsplit(|c: char| c.is_whitespace() || c == '-').next().unwrap_or(name);
    last.chars().any(|c| c.is_alphanumeric() && !c.is_lowercase())
}

/// Whether `after`, the text after a name, starts with a comma and a US
/// state, its USPS code in capitals, or a country's English name (`, MA
/// 01867`, `, Alabama`, `, Italy`, `, UK`).
fn region_after(after: &str) -> bool {
    /// The most words a state's or a country's name is read by.
    const MAX_WORDS: usize = 4;
    /// The most bytes looked at, more than those names take.
    const MAX_BYTES: usize = 64;
    let Some(rest) = after.trim_start_matches(' ').strip_prefix(',') else { return false };
    let rest = rest.trim_start();
    if !rest.starts_with(char::is_uppercase) {
        return false;
    }
    let rest = &rest[..rest.floor_char_boundary(MAX_BYTES)];
    let mut ends = [0; MAX_WORDS];
    let mut words = 0;
    for (i, c) in rest.char_indices().chain([(rest.len(), ' ')]) {
        if c.is_alphanumeric() || matches!(c, '\'' | '\u{2019}' | '-') || !c.is_ascii() && !c.is_whitespace() {
            continue;
        }
        ends[words] = i;
        words += 1;
        if c != ' ' || words == MAX_WORDS {
            break;
        }
    }
    ends[..words].iter().any(|&end| {
        let name = &rest[..end];
        matches!(name, "UK" | "USA" | "US")
            || US_STATES.iter().any(|(state, code)| *code == name || state.eq_ignore_ascii_case(name))
            || english_country(name).is_some()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BUNDLED_TABLE, Folder};

    #[test]
    fn the_words_of_other_languages_are_sorted_keys_of_the_bundled_table() {
        let mut folder = Folder::new();
        let keys: std::collections::HashSet<String> = BUNDLED_TABLE
            .lines()
            .filter(|l| !l.starts_with('#'))
            .flat_map(|l| {
                let f: Vec<&str> = l.split(';').collect();
                std::iter::once(f[2]).chain(f[3].split('|')).map(|n| folder.fold(n)).collect::<Vec<_>>()
            })
            .collect();
        assert!(OTHER_LANGUAGES.windows(2).all(|w| w[0] < w[1]), "sorted and unique");
        for word in OTHER_LANGUAGES {
            assert!(keys.contains(word), "{word:?} is no key");
            assert!(!is_common_word_or_name(word), "{word:?} is a common word already");
        }
    }

    #[test]
    fn the_word_before_a_name_ends_at_a_mark_or_a_blank_line() {
        for (before, want) in [
            ("", None),
            ("in ", Some("in")),
            ("He lived in\n", Some("in")),
            ("He lived in\r\n    ", Some("in")),
            ("Title\n\n", None),
            ("end. ", None),
            ("(", None),
            ("Kowloon-", None),
            ("l’été ", Some("l’été")),
            ("東 ", Some("東")),
        ] {
            assert_eq!(word_before(before), want, "{before:?}");
        }
    }

    #[test]
    fn a_region_follows_a_comma() {
        for after in [
            ", MA",
            ", MA 01867",
            " , Alabama",
            ", New South Wales, Australia",
            ", United States of",
            ", Côte d’Ivoire.",
        ] {
            assert_eq!(region_after(after), !after.contains("Wales"), "{after:?}");
        }
        for after in ["", ",", ", ", " MA", ", MADE", ", Ma", ", in Italy", "; Italy", ", 😀", ", M\u{301}A"] {
            assert!(!region_after(after), "{after:?}");
        }
    }
}
