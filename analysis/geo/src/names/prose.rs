//! Which of a gazetteer's names in running text are places.
//!
//! A match key folds case and accents, so a gazetteer's names also match
//! words (`nice`, `same`, `reading`), single letters (`s` in `the
//! buyer’s`, `20 C`; the bundled table writes `S` for São Paulo and `C`
//! for Córdoba) and first names (`Alice`, `David`). [`NamePolicy::Prose`]
//! leaves them out by what the text itself shows, with no model:
//!
//! 1. A name is written as one: it does not start in lower case, and its
//!    last word holds a capital (`Coeur d'Alene`). A line without any
//!    capital is read by rules of its own ([`no_capitals`]).
//! 2. A name of one word has three letters or more.
//! 3. A name of one word that is also a common English word or a common
//!    first or family name ([`is_common_word_or_name`]), or a word of
//!    another language ([`OTHER_LANGUAGES`]), needs evidence that it is a
//!    place: the words before it (`in Reading`, `moved to Austin`, `the
//!    city of Denver`) or after it (`Reading, MA`, `Denver (Colorado)`,
//!    `the Phoenix police`, `Sofia is the capital of Bulgaria`), as
//!    [`evidence()`] reads them, or a place next to it in a list or a route
//!    (`Boston, Austin and Phoenix`, `from Nice to Reading`). Some forms
//!    hold people too (`went to Alice`), and count for a name that is no
//!    first name (`went to Shanghai`).
//! 4. So does any other name of one word where a sentence starts, or
//!    after a mark, when the text also writes the word in lower case
//!    (`Medan han sov` beside `medan`). Only sentences give words a
//!    capital, so inside one the capital is enough (`till Medan`).
//!
//! 5. A name that starts the name of an organisation is none by itself,
//!    whatever stands before it (`in the New York Times`, `at Columbia
//!    University`): the words of [`organisation`] tell. Such a name goes
//!    on over a line break only inside a sentence, not in a list of fields.
//!
//! 6. A name of one word right after a title or a first name is a
//!    person's (`Lady Warwick`, `Jack Lawton`), and it needs evidence
//!    wherever else the text has it (`Warwick laughed`). A text that shows
//!    it as a place too (`in Paris` beside `Miss Paris`) keeps the others.
//!    A first name that is a place as well (`Sydney`, `Florence`) makes no
//!    person of the name after it (`the Sydney Melbourne route`).
//!
//! A name also ends before a possessive `'s` (`Oslo's harbour`).
//!
//! A script without case has no such signs, and its names are read as
//! they stand.

use turbo_glossary::Candidate;
use turbo_glossary_layers::EntryIx;

mod around;
mod evidence;
mod large;
mod no_capitals;
mod ordinary;
mod organisation;
mod person;

use around::{has, word_before};
use evidence::{Evidence, evidence, region_after_person};
use large::is_large;
use no_capitals::{Lines, Name, foreign_word, name_of_words};
use organisation::organisation_after;
use person::{first_name_before, is_family_name, is_first_name, title_before};

use super::NameFinder;
use super::common_words::is_common_word_or_name;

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

/// The names of [`is_common_word_or_name`] that are first names too, and
/// seldom a person's: texts with labelled names have them 58 times as
/// places, once as a person and three times in an organisation's name.
const SELDOM_PERSONS: [&str; 8] =
    ["cleveland", "dallas", "denver", "geneva", "houston", "richmond", "santiago", "sydney"];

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
    let mut lines = Lines::new(text);
    verdicts.extend((0..candidates.len()).map(|i| {
        let span = candidates[i].span;
        if starts_lower(&text[span.range()]) && lines.no_capitals(span.start as usize) {
            verdict_without_capitals(finder, text, &candidates[i])
        } else {
            verdict(finder, text, candidates, i, lower)
        }
    }));
    refuse_inside_organisations(candidates, verdicts);
    settle_elsewhere(finder, candidates, verdicts, lower);
    // A list says what its members are: a doubtful name next to a place
    // is one too, from the front and then from the back.
    let gap = |from: u32, to: u32| from < to && LIST_GAPS.contains(&&text[from as usize..to as usize]);
    let is_doubtful = |v: Verdict| matches!(v, Verdict::Doubtful | Verdict::DoubtfulPerson);
    let mut end = 0;
    for (c, v) in candidates.iter().zip(verdicts.iter_mut()) {
        // `In London, Alice went home`, `Boston and Alice agree`
        let joined = *v == Verdict::Doubtful && !text[end as usize..].starts_with(',');
        let listed = || joined || ends_item(&text[c.span.end as usize..]);
        if is_doubtful(*v) && end > 0 && gap(end, c.span.start) && listed() {
            *v = Verdict::Place;
        }
        if *v == Verdict::Place {
            end = c.span.end;
        }
    }
    let mut start = 0;
    for (c, v) in candidates.iter().zip(verdicts.iter_mut()).rev() {
        if is_doubtful(*v) && gap(c.span.end, start) {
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

/// Decides two kinds of names by what the text shows elsewhere. A name
/// with a capital and nothing else is a place, but for one that the text
/// gives to a person (`Lady Warwick`) and shows as a place nowhere (`in
/// Warwick`), which needs evidence. One of [`SELDOM_PERSONS`] is a place
/// where the text shows it as one once (`She lives in Houston. Houston is
/// hot.`). `entries` is a buffer.
fn settle_elsewhere(
    finder: &NameFinder<'_>,
    candidates: &[Candidate],
    verdicts: &mut [Verdict],
    entries: &mut Vec<EntryIx>,
) {
    entries.clear();
    let mut ends = [0; 3];
    for (end, verdict) in ends.iter_mut().zip([Verdict::Person, Verdict::FullName, Verdict::Place]) {
        let start = entries.len();
        entries.extend(candidates.iter().zip(&*verdicts).filter(|(_, v)| **v == verdict).map(|(c, _)| c.entry));
        entries[start..].sort_unstable();
        *end = entries.len();
    }
    let (persons, full_names) = entries[..ends[1]].split_at(ends[0]);
    let places = &entries[ends[1]..];
    let shown = |entries: &[EntryIx], c: &Candidate| entries.binary_search(&c.entry).is_ok();
    for (c, v) in candidates.iter().zip(verdicts) {
        *v = match *v {
            Verdict::Written
                if !shown(places, c)
                    && (shown(full_names, c) || shown(persons, c) && !finder.key(c.entry).is_some_and(is_large)) =>
            {
                Verdict::DoubtfulPerson
            }
            Verdict::Written => Verdict::Place,
            Verdict::Doubtful
                if shown(places, c)
                    && !shown(persons, c)
                    && !shown(full_names, c)
                    && finder.key(c.entry).is_some_and(|key| has(&SELDOM_PERSONS, key)) =>
            {
                Verdict::Place
            }
            v => v,
        };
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
    /// A name after both (`Sir Walter Raleigh`), a person's name where the
    /// text has it alone, too, even that of a large city.
    FullName,
    /// A name that is also a word or a family name, with no evidence.
    Doubtful,
    /// A name that is also a first name, with no evidence, or one that the
    /// text gives to a person elsewhere.
    DoubtfulPerson,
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
    if organisation_after(&text[..c.span.start as usize], &text[c.span.end as usize..]) {
        return Verdict::Organisation;
    }
    if key.contains(' ') || !name.starts_with(char::is_uppercase) {
        return Verdict::Place;
    }
    if name.chars().nth(2).is_none() {
        return Verdict::No;
    }
    let (before, after) = (&text[..c.span.start as usize], &text[c.span.end as usize..]);
    let common = is_common_word_or_name(key) || OTHER_LANGUAGES.binary_search(&key).is_ok();
    if !region_after_person(after) {
        if is_full_name(before) {
            return Verdict::FullName;
        }
        if is_person(finder, text, candidates, i, common) {
            return Verdict::Person;
        }
    }
    let first_name = common && is_first_name(key);
    let persons = first_name && !has(&SELDOM_PERSONS, key);
    let doubtful = common || word_before(before).is_none() && lower.binary_search(&c.entry).is_ok();
    match evidence(before, after, !first_name) {
        Evidence::Strong | Evidence::Sure => Verdict::Place,
        Evidence::Weak if !persons && !is_family_name(key) && !goes_on(before, name, after) => Verdict::Place,
        _ if !doubtful => Verdict::Written,
        _ if persons => Verdict::DoubtfulPerson,
        _ => Verdict::Doubtful,
    }
}

/// Whether the name of candidate `i` is a person's by the word before it.
/// A first name says it of a large city only when that is a common name
/// (`Whitney Houston`), which needs evidence anyway: `Jack London` is rarer
/// than a word before the city that is a first name, too.
fn is_person(finder: &NameFinder<'_>, text: &str, candidates: &[Candidate], i: usize, common: bool) -> bool {
    let c = &candidates[i];
    let before = &text[..c.span.start as usize];
    title_before(before, &text[c.span.range()])
        || first_name_before(before).is_some()
            && !place_before(finder, text, candidates, i)
            && (common || !finder.key(c.entry).is_some_and(is_large))
}

/// Whether a title and a first name end `before` (`Sir Walter`), and not
/// the whole name of a person that ships, schools and inns have too (`Queen
/// Mary London`, `Lord Nelson Portsmouth`).
fn is_full_name(before: &str) -> bool {
    const WITH_ONE_NAME: [&str; 5] = ["king", "lord", "prince", "princess", "queen"];
    first_name_before(before).is_some_and(|first| {
        let rest = before.trim_end().strip_suffix(first).unwrap_or("");
        title_before(rest, first) && !word_before(rest).is_some_and(|title| has(&WITH_ONE_NAME, title))
    })
}

/// Whether the name goes on after the gazetteer's (`Mobile World Congress`,
/// `Bath & Body Works`). A capital says so only on the same line, and where
/// not every word has one (`We Visited Phoenix Last Week`, `WE WENT TO
/// PHOENIX LAST WEEK`); `I` has one anywhere.
fn goes_on(before: &str, name: &str, after: &str) -> bool {
    let Some(next) = after.strip_prefix(' ') else { return false };
    if next.starts_with('&') {
        return true;
    }
    let is_i = next.strip_prefix('I').is_some_and(|rest| !rest.starts_with(char::is_alphanumeric));
    next.starts_with(char::is_uppercase) && !is_i && name.contains(char::is_lowercase) && !in_a_title(before)
}

/// Whether a line written with a capital at each word goes on at the end of
/// `before`: its last word has one and is not the first of its sentence.
fn in_a_title(before: &str) -> bool {
    word_before(before).is_some_and(|word| {
        let rest = before.trim_end().strip_suffix(word).unwrap_or("");
        word.starts_with(char::is_uppercase) && word_before(rest).is_some()
    })
}

/// As [`verdict`], for a name in lower case in a line without capitals.
fn verdict_without_capitals(finder: &NameFinder<'_>, text: &str, c: &Candidate) -> Verdict {
    let Some(key) = finder.key(c.entry) else { return Verdict::No };
    let name = if key.contains(' ') {
        name_of_words(key)
    } else if text[c.span.range()].chars().nth(2).is_none() {
        return Verdict::No;
    } else if let Some(name) = foreign_word(key) {
        name
    } else if has(&SELDOM_PERSONS, key) {
        Name::Word
    } else if OTHER_LANGUAGES.binary_search(&key).is_ok() {
        Name::CommonWord
    } else if !is_common_word_or_name(key) {
        Name::Word
    } else if is_first_name(key) {
        Name::Given
    } else {
        Name::CommonWord
    };
    no_capitals::verdict(name, &text[..c.span.start as usize], &text[c.span.end as usize..])
}

/// Whether a name of the gazetteer ends right before candidate `i`: two
/// places in a row (`the Sydney Melbourne route`, `Florence Rome Naples`)
/// are no first and last name, though the first of them is one, too. With
/// a title before them they are (`Mrs. Florence Melbourne`).
fn place_before(finder: &NameFinder<'_>, text: &str, candidates: &[Candidate], i: usize) -> bool {
    /// How many candidates before this one are looked at, more than end at
    /// one word.
    const LOOK_BACK: usize = 16;
    let end = text[..candidates[i].span.start as usize].trim_end().len();
    let mut near = candidates[..i].iter().rev().take(LOOK_BACK);
    near.any(|n| {
        n.span.end as usize == end
            && finder.key(n.entry).is_some()
            && !title_before(&text[..n.span.start as usize], &text[n.span.range()])
    })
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
    fn the_names_inside_an_organisations_go_and_one_that_ends_after_it_stays() {
        let at = |start, end| Candidate { span: turbo_analysis::Span::new(start, end), tokens: 1, entry: EntryIx(0) };
        let candidates = [at(0, 3), at(0, 8), at(0, 12), at(4, 8), at(4, 12), at(9, 12)];
        let mut verdicts = [Verdict::Written; 6];
        verdicts[1] = Verdict::Organisation;
        refuse_inside_organisations(&candidates, &mut verdicts);
        let refused: Vec<bool> = verdicts.iter().map(|v| *v == Verdict::Organisation).collect();
        assert_eq!(refused, [true, true, false, true, false, false]);
    }
}
