//! Street addresses as other countries write them, read from the house
//! number: forward in French (`12 rue de la Paix`) and backward in German
//! and Dutch (`Lindenstraße 5`), Spanish, Portuguese and Italian (`Calle
//! Mayor 15`, `Rua Augusta, 100`, `Via Roma 12`).
//!
//! The same words also name ranks (`Platz 2`), highways (`Bundesstraße
//! 176`) and squares before a time or a count (`Plaza Mayor, 15
//! personas`). So a kind of street that is a plain word too, such as
//! `Platz`, `place` or `Via`, needs more: a postal code after the number,
//! or the words its language puts around an address. The mention ends
//! before the postal code and the city, as in [`super::address`].
//!
//! Two forms have no ending or kind of street to go by. A German name that
//! starts with a preposition (`An der Alster 12`) needs the postal code,
//! because `In der Formel 1` looks the same; only `Unter den Linden` is
//! taken without one. An English name before its number (`Baker Street
//! 221B`) needs a letter or two digits, and the end of the phrase after
//! them, because `Elm Street 2` is a film and `Main Street 11 years ago`
//! counts years.
//!
//! Swedish, Danish, Norwegian and Finnish addresses are in
//! [`super::street_north`], Polish and Czech ones in
//! [`super::street_slavic`]. They are of the second pass ([`find_more`]).

use super::address::{capitalized, space};
use super::{street_north, street_slavic};
use crate::text::{before, letter_or_digit, on_end, on_word_start};
use crate::window::is_one_of;

const MAX_NAME_WORDS: usize = 8;
const MAX_HOUSE_DIGITS: usize = 4;

/// Ends of German and Dutch street names, after which a number is a house.
const ENDS: [&str; 9] = ["stra\u{df}e", "strasse", "str", "gasse", "allee", "chaussee", "straat", "gracht", "laan"];
/// Ends that other words have too (`Listenplatz 3`, `Ausweg 2`).
const LOOSE_ENDS: [&str; 10] = ["platz", "weg", "ring", "damm", "ufer", "plein", "kade", "singel", "dijk", "steeg"];
/// Roads whose number is their name (`Bundesstraße 176`).
const ROADS: [&str; 11] = [
    "bundes",
    "landes",
    "land",
    "staats",
    "kreis",
    "reichs",
    "fern",
    "national",
    "schnell",
    "pr\u{e4}fektur",
    "provinz",
];
/// Capitals before `Straße` that are no part of its name.
const ARTICLES: [&str; 9] = ["die", "der", "diese", "dieser", "eine", "einer", "jede", "jeder", "zur"];
/// Measures after a number that is no house number.
const UNITS: [&str; 14] =
    ["km", "m", "cm", "mm", "kg", "t", "ha", "meter", "minuten", "mal", "mio", "euro", "uur", "keer"];

/// Kinds of street before the name.
const KINDS: [&str; 14] = [
    "calle",
    "avenida",
    "avda",
    "avd",
    "av",
    "carrer",
    "avinguda",
    "rua",
    "travessa",
    "alameda",
    "viale",
    "vicolo",
    "travesia",
    "traves\u{ed}a",
];
/// Kinds that are plain words too, or names in other languages.
const LOOSE_KINDS: [&str; 10] =
    ["plaza", "paseo", "via", "piazza", "corso", "largo", "pra\u{e7}a", "pla\u{e7}a", "carrera", "camino"];
/// Words around an address in those languages, before the kind.
const LEADS: [&str; 14] =
    ["en", "la", "el", "in", "alla", "nella", "della", "dalla", "da", "na", "no", "al", "de", "di"];
/// Words after the number that go on with the sentence and count nothing.
const GOES_ON: [&str; 22] = [
    "en",
    "y",
    "e",
    "em",
    "no",
    "na",
    "a",
    "in",
    "con",
    "com",
    "es",
    "est\u{e1}",
    "\u{e8}",
    "\u{e9}",
    "hasta",
    "para",
    "presso",
    "hoy",
    "o",
    "ou",
    "i",
    "at\u{e9}",
];
/// Small words inside a name.
const LINKS: [&str; 24] = [
    "de", "del", "la", "las", "los", "el", "da", "do", "das", "dos", "di", "dei", "degli", "delle", "della", "dello",
    "y", "e", "du", "des", "le", "les", "et", "dell",
];

/// French kinds of street after the number.
const RUES: [&str; 8] = ["rue", "avenue", "boulevard", "bd", "impasse", "all\u{e9}e", "quai", "faubourg"];
const LOOSE_RUES: [&str; 6] = ["place", "chemin", "route", "square", "passage", "cours"];

/// How a German street name with a preposition starts.
const PREPOSITIONS: [&str; 10] = ["am", "an", "auf", "hinter", "im", "in", "unter", "vor", "zum", "zur"];
const DATIVES: [&str; 3] = ["den", "dem", "der"];

/// English kinds of street that a number may follow. `Drive`, `Way`,
/// `Place` and `Court` have other meanings before one (`Drive 12`).
const ENGLISH: [&str; 4] = ["Street", "Road", "Avenue", "Lane"];
const MAX_ENGLISH_WORDS: usize = 3;
/// Capitals at the start of a sentence that are no part of the name.
const ENGLISH_LEADS: [&str; 9] = ["The", "At", "In", "On", "To", "From", "Near", "Visit", "Our"];

/// Whether the text at `at` goes on with a postal code and a city:
/// `, 10969 Berlin`, ` 1017 GA Amsterdam`.
fn postal_city(text: &str, at: usize) -> bool {
    let b = text.as_bytes();
    let at = if b.get(at) == Some(&b',') { at + 1 } else { at };
    let Some(code) = space(b, at) else { return false };
    let n = b[code..].iter().take_while(|c| c.is_ascii_digit()).count();
    let mut end = code + n;
    // Portuguese codes have three more digits (`1100-053`).
    if b.get(end) == Some(&b'-') {
        end += 1 + b[end + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
    }
    (4..=5).contains(&n) && space(b, end).is_some_and(|city| capitalized(&text[city..]))
}

/// A year is no house number, unless a postal code follows.
pub(super) fn like_a_year(digits: &str) -> bool {
    digits.len() == 4 && (digits.starts_with("19") || digits.starts_with("20"))
}

/// The end of the house number at `start`: up to four digits, a second
/// number after a hyphen (`11-13`) and a letter (`7a`).
fn house(text: &str, start: usize) -> Option<usize> {
    let b = text.as_bytes();
    let run = |at: usize| b[at..].iter().take(MAX_HOUSE_DIGITS + 1).take_while(|c| c.is_ascii_digit()).count();
    let n = run(start);
    if n > MAX_HOUSE_DIGITS || b[start] == b'0' {
        return None;
    }
    let mut end = start + n;
    if b.get(end) == Some(&b'-') && (1..=MAX_HOUSE_DIGITS).contains(&run(end + 1)) {
        end += 1 + run(end + 1);
    }
    if b.get(end).is_some_and(|c| c.is_ascii_alphabetic()) && on_end(text, end + 1) {
        end += 1;
    }
    // Not a time, a decimal or a longer number (`12.30`, `15:00`).
    let goes_on =
        matches!(b.get(end), Some(b'.' | b',' | b':' | b'/' | b'-')) && b.get(end + 1).is_some_and(u8::is_ascii_digit);
    (on_end(text, end) && !goes_on && !matches!(b.get(end), Some(b'%'))).then_some(end)
}

/// The word of letters, digits, `'` and single hyphens at `at`.
pub(super) fn word(text: &str, at: usize) -> Option<&str> {
    let rest = &text[at..];
    let mut end = 0;
    let mut joined = true;
    for (o, c) in rest.char_indices() {
        if letter_or_digit(c) {
            end = o + c.len_utf8();
            joined = false;
        } else if !joined && matches!(c, '\'' | '\u{2019}' | '-') {
            joined = true;
        } else {
            break;
        }
    }
    (end > 0).then(|| &rest[..end])
}

/// Where such a word that ends at `end` starts.
pub(super) fn word_before(text: &str, end: usize) -> Option<usize> {
    let mut from = end;
    while let Some(c) = before(text, from) {
        if !(letter_or_digit(c) || matches!(c, '\'' | '\u{2019}' | '-')) {
            break;
        }
        from -= c.len_utf8();
    }
    (from < end && on_word_start(text, from)).then_some(from)
}

/// The byte where one space that ends at `end` starts.
pub(super) fn space_before(text: &str, end: usize) -> Option<usize> {
    before(text, end).filter(|c| matches!(c, ' ' | '\u{a0}' | '\u{202f}')).map(|c| end - c.len_utf8())
}

/// The address whose house number starts at `start`: where it starts and
/// ends.
pub(super) fn find(text: &str, start: usize) -> Option<(usize, usize)> {
    let end = house(text, start)?;
    let digits = &text[start..end];
    let postal = postal_city(text, end);
    if let Some(end) = french(text, start, end) {
        return Some((start, end));
    }
    let at = space_before(text, start).or_else(|| text[..start].ends_with(['\u{ba}', '#']).then_some(start))?;
    let from = if like_a_year(digits) && !postal {
        None
    } else {
        german(text, at, digits, end, postal)
            .or_else(|| german_preposition(text, at, digits, end, postal))
            .or_else(|| english(text, at, digits, end))
            .or_else(|| romance(text, at, end, postal))
    }?;
    Some((from, end))
}

/// The same in the languages of the second pass.
pub(super) fn find_more(text: &str, start: usize) -> Option<(usize, usize)> {
    let at = space_before(text, start).filter(|&at| !in_running_text(&text[..at]))?;
    let north = house(text, start).and_then(|end| street_north::find(text, start, end, at));
    north.or_else(|| street_slavic::find(text, start, at))
}

/// Whether `before` ends in two words in lower case, in one that starts the
/// line, or in a digit. That is so before most numbers of a text (`the end of
/// 2010`), and every northern or Slavic address has a capital or a full stop
/// there.
fn in_running_text(before: &str) -> bool {
    let lower = |b: &[u8]| b.iter().rev().take_while(|c| c.is_ascii_lowercase()).count();
    let b = before.as_bytes();
    if b.last().is_some_and(u8::is_ascii_digit) {
        return true;
    }
    let (head, word) = b.split_at(b.len() - lower(b));
    match head {
        _ if word.is_empty() => false,
        [] | [.., b'\n'] => true,
        [head @ .., b' '] => {
            let first = lower(head);
            first > 0 && matches!(head[..head.len() - first], [] | [.., b' ' | b'\n'])
        }
        _ => false,
    }
}

/// `12 rue de la Paix`: the end of the name after the number.
fn french(text: &str, start: usize, end: usize) -> Option<usize> {
    let b = text.as_bytes();
    // `18e place de la Coupe`.
    if matches!(b[end - 1], b'e' | b'E') {
        return None;
    }
    let next = |at: usize| space(b, at).and_then(|s| word(text, s).map(|w| (w, s + w.len())));
    let mut at = end;
    if let Some((w, e)) = next(at)
        && is_one_of(w, &["bis", "ter", "quater"])
    {
        at = e;
    }
    if b.get(at) == Some(&b',') {
        at += 1;
    }
    let (kind, mut at) = next(at)?;
    let strict = is_one_of(kind, &RUES);
    if !strict && !is_one_of(kind, &LOOSE_RUES) {
        return None;
    }
    if kind.eq_ignore_ascii_case("bd") && b.get(at) == Some(&b'.') {
        at += 1;
    }
    let (mut name_end, mut article, mut linked) = (None, false, false);
    for _ in 0..MAX_NAME_WORDS {
        let Some((w, e)) = next(at) else { break };
        // `l'Église`, `d'Alésia`.
        let (elided, tail) = w.split_once(['\'', '\u{2019}']).map_or((false, w), |(_, tail)| (true, tail));
        if capitalized(w) || (elided && capitalized(tail)) {
            name_end = Some(e);
        } else if elided || is_one_of(w, &LINKS) {
            article |= elided || is_one_of(w, &["la", "du", "des"]);
            linked = true;
            // `rue de l'église`.
            if elided && strict && name_end.is_none() {
                name_end = Some(e);
                break;
            }
        } else {
            // `rue de la gare`.
            if strict && article && name_end.is_none() && w.len() > 2 {
                name_end = Some(e);
            }
            break;
        }
        at = e;
    }
    let name_end = name_end?;
    let postal = postal_city(text, name_end) || text[name_end..].starts_with("--");
    let year = like_a_year(&text[start..end]);
    // `12 cours de Français` is no address.
    let loose = linked && !kind.eq_ignore_ascii_case("cours");
    (postal || (!year && (strict || loose))).then_some(name_end)
}

/// `Lindenstraße 5`, `Berliner Str. 9`: the start of the name before the
/// space at `at`; `house` is the number, which ends at `end`.
fn german(text: &str, at: usize, house: &str, end: usize, postal: bool) -> Option<usize> {
    let name_end = if text[..at].ends_with('.') { at - 1 } else { at };
    let from = word_before(text, name_end)?;
    let name = &text[from..name_end];
    let ending = |list: &[&str]| {
        list.iter().find_map(|&e| {
            let cut = name.len().checked_sub(e.len()).filter(|&cut| name.is_char_boundary(cut))?;
            name[cut..].eq_ignore_ascii_case(e).then_some(&name[..cut])
        })
    };
    let strict = ending(&ENDS);
    let stem = strict.or_else(|| ending(&LOOSE_ENDS).filter(|_| postal))?;
    if !capitalized(name) || (name_end < at && !name.to_ascii_lowercase().ends_with("str")) {
        return None;
    }
    let from = if stem.is_empty() {
        // `Berliner Straße 22`, not `Die Straße 96`.
        let first = word_before(text, space_before(text, from)?)?;
        let w = &text[first..space_before(text, from)?];
        let names_it =
            capitalized(w) && w.len() > 3 && !is_one_of(w, &ARTICLES) && !w.ends_with(|c: char| c.is_ascii_digit());
        names_it.then_some(first)?
    } else {
        let road = || ROADS.iter().any(|r| stem.to_lowercase() == *r);
        (postal || !(stem.chars().count() < 2 || road())).then_some(from)?
    };
    (postal || counts_nothing(text, house, end)).then_some(from)
}

/// Fewer than four digits, and no noun or measure after them that they
/// count (`Hauptstraße 12 Menschen`).
fn counts_nothing(text: &str, house: &str, end: usize) -> bool {
    let counted = || {
        space(text.as_bytes(), end)
            .and_then(|s| word(text, s))
            .is_some_and(|w| capitalized(w) || is_one_of(w, &UNITS) || w.starts_with(|c: char| c.is_ascii_digit()))
    };
    house.bytes().take_while(u8::is_ascii_digit).count() < MAX_HOUSE_DIGITS && !counted()
}

/// `An der Alster 12, 20099 Hamburg`, `Am Markt 3, 04109 Leipzig` and
/// `Unter den Linden 77`: the start of the preposition before the space at
/// `at`.
fn german_preposition(text: &str, at: usize, house: &str, end: usize, postal: bool) -> Option<usize> {
    let noun = word_before(text, at)?;
    let previous = |from: usize| {
        let to = space_before(text, from)?;
        word_before(text, to).map(|start| (start, &text[start..to]))
    };
    let (mut from, mut w) = previous(noun)?;
    if is_one_of(w, &DATIVES) {
        (from, w) = previous(from)?;
    }
    if !capitalized(&text[noun..at]) || !is_one_of(w, &PREPOSITIONS) {
        return None;
    }
    let named = &text[from..at] == "Unter den Linden" && counts_nothing(text, house, end);
    (named || (postal && capitalized(w))).then_some(from)
}

/// `Baker Street 221B`: the start of the name before the space at `at`.
fn english(text: &str, at: usize, house: &str, end: usize) -> Option<usize> {
    let kind = word_before(text, at)?;
    let lettered = house.ends_with(|c: char| c.is_ascii_alphabetic());
    let digits = house.bytes().take_while(u8::is_ascii_digit).count();
    let rest = &text[end..];
    let phrase_ends = rest.is_empty() || rest.starts_with([',', '.', ';', ')', '\n', '\r']);
    if !ENGLISH.contains(&&text[kind..at]) || digits == MAX_HOUSE_DIGITS || !(lettered || (digits > 1 && phrase_ends)) {
        return None;
    }
    let mut from = None;
    let mut next = kind;
    for _ in 0..MAX_ENGLISH_WORDS {
        let Some(start) = space_before(text, next).and_then(|to| word_before(text, to)) else { break };
        let w = word(text, start)?;
        // `5 Main Street 22` has its number in front.
        if w.starts_with(|c: char| c.is_ascii_digit()) {
            return None;
        }
        if !capitalized(w) || ENGLISH_LEADS.contains(&w) {
            break;
        }
        (from, next) = (Some(start), start);
    }
    from
}

/// `Calle Mayor 15`, `Rua Augusta, n.º 100`: the start of the kind of
/// street before the space at `at`.
fn romance(text: &str, at: usize, end: usize, postal: bool) -> Option<usize> {
    let (mut p, marked) = number_mark(text, at);
    let comma = text[..p].ends_with(',');
    p -= usize::from(comma);
    let mut name = false;
    for _ in 0..MAX_NAME_WORDS {
        let from = word_before(text, p)?;
        let w = &text[from..p];
        // `C/ Mayor 15` and `C/Mayor 15`.
        let slash = space_before(text, from).unwrap_or(from);
        if capitalized(w) && (text[..slash].ends_with("C/") || text[..slash].ends_with("c/")) {
            return (on_word_start(text, slash - 2) && plain_end(text, end, postal)).then_some(slash - 2);
        }
        let tail = w.rsplit(['\'', '\u{2019}']).next().unwrap_or(w);
        if name && is_kind(text, from, w, marked || comma || postal) {
            return plain_end(text, end, postal).then_some(from);
        }
        if capitalized(tail) && !tail.starts_with(|c: char| c.is_ascii_digit()) {
            name = true;
        } else if !(name && is_one_of(w, &LINKS)) {
            return None;
        }
        p = space_before(text, from)?;
        // `Avda. Diagonal`, `Av. Paulista`.
        if text[..p].ends_with('.') {
            p -= 1;
            let from = word_before(text, p)?;
            return (is_one_of(&text[from..p], &["avda", "avd", "av"]) && plain_end(text, end, postal)).then_some(from);
        }
    }
    None
}

/// Whether the word `w` at `from` is a kind of street. A loose one is
/// written with a capital and has a sign of an address: `sign`, or a word
/// such as `en la` before it.
fn is_kind(text: &str, from: usize, w: &str, sign: bool) -> bool {
    if is_one_of(w, &KINDS) {
        return true;
    }
    let led = || {
        space_before(text, from)
            .and_then(|end| word_before(text, end).map(|start| &text[start..end]))
            .is_some_and(|lead| is_one_of(lead, &LEADS))
    };
    capitalized(w) && is_one_of(w, &LOOSE_KINDS) && (sign || led())
}

/// Where a mark such as `n.º`, `nº` or `número` between the name and the
/// number starts, and whether there is one.
fn number_mark(text: &str, at: usize) -> (usize, bool) {
    let head = text[..at].trim_end_matches(['\u{ba}', '\u{b0}', '.', ' ']);
    let mark = ["n\u{fa}mero", "numero", "n\u{fa}m", "num", "n"].iter().find_map(|m| {
        let from = head.len().checked_sub(m.len()).filter(|&from| head.is_char_boundary(from))?;
        (head[from..].eq_ignore_ascii_case(m) && on_word_start(text, from)).then_some(from)
    });
    match mark.and_then(|from| space_before(text, from)) {
        Some(p) => (p, true),
        None => (at, false),
    }
}

/// Whether the text after the number at `end` leaves it a house number: no
/// noun follows that it counts (`Plaza Mayor, 15 personas`).
fn plain_end(text: &str, end: usize, postal: bool) -> bool {
    let next = space(text.as_bytes(), end).and_then(|s| word(text, s));
    postal
        || next
            .is_none_or(|w| (capitalized(w) && !w.starts_with(|c: char| c.is_ascii_digit())) || is_one_of(w, &GOES_ON))
}

#[cfg(test)]
mod tests {
    use super::in_running_text;

    #[test]
    fn two_words_in_lower_case_or_one_that_starts_the_line() {
        for text in ["end", "the end", "At the end of", "first line\nend", "Line\nthe end"] {
            assert!(in_running_text(text), "{text}");
        }
        for text in ["", "End", "The end", "Kungsgatan", "ul. d\u{142}uga", "nr. end", "8 end", "Gatan  end", "line\n"]
        {
            assert!(!in_running_text(text), "{text}");
        }
    }
}
