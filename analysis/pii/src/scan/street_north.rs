//! Street addresses as Sweden, Denmark, Norway and Finland write them: the
//! kind of street ends the name (`Storgatan 5`, `Østergade 12`,
//! `Kirkeveien 3`, `Hämeenkatu 12 A 4`), or stands after a genitive (`Karl
//! Johans gate 22`).
//!
//! An ending that other words have too needs more ([`Need`]): `gate 22` is
//! an airport gate in English, `Vakantie 5` a Dutch holiday, `Stortorget 5`
//! a square before a count. The text after the number has to leave it a
//! house number, and because these languages write nouns in lower case, only
//! a few words may follow it: `Storgatan 12 personer` counts people.

use super::address::{capitalized, space};
use super::street_abroad::{house, like_a_year, space_before, word, word_before};
use crate::text::on_end;
use crate::window::{default_labels, is_one_of, words_before};
use turbo_analysis_layers::PiiKind;

/// What an ending needs besides a name before it and a number after it.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Need {
    Nothing,
    /// A postal code of this layout and a city, or a word for an address.
    Code(Code),
    /// The signs of a Finnish street: see [`finnish_road`].
    FinnishRoad,
    /// The signs of a Norwegian street: see [`norwegian_gate`].
    Gate,
}

/// How a country writes its postal codes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Code {
    /// Denmark and Norway: `1100 København`.
    Four,
    /// Finland: `33100 Tampere`.
    Five,
    /// Sweden, the Czech Republic and Slovakia: `111 23 Stockholm`.
    ThreeTwo,
    /// Poland: `00-590 Warszawa`.
    TwoThree,
}

/// Ends of a name in one word. The longer of two that fit comes first.
const ENDS: [(&str, Need); 35] = [
    // Swedish.
    ("gatan", Need::Nothing),
    ("v\u{e4}gen", Need::Nothing),
    ("gr\u{e4}nden", Need::Nothing),
    ("gr\u{e4}nd", Need::Nothing),
    ("v\u{e4}g", Need::Code(Code::ThreeTwo)),
    ("torget", Need::Code(Code::ThreeTwo)),
    ("torg", Need::Code(Code::ThreeTwo)),
    ("platsen", Need::Code(Code::ThreeTwo)),
    ("plan", Need::Code(Code::ThreeTwo)),
    ("stigen", Need::Code(Code::ThreeTwo)),
    ("backen", Need::Code(Code::ThreeTwo)),
    ("all\u{e9}n", Need::Code(Code::ThreeTwo)),
    // Danish and Norwegian. Swedish shares `gata`.
    ("gade", Need::Nothing),
    ("vejen", Need::Nothing),
    ("vej", Need::Nothing),
    ("str\u{e6}de", Need::Nothing),
    ("gata", Need::Nothing),
    ("gaten", Need::Nothing),
    ("veien", Need::Nothing),
    ("vegen", Need::Nothing),
    ("gate", Need::Code(Code::Four)),
    ("vei", Need::Code(Code::Four)),
    ("plads", Need::Code(Code::Four)),
    ("plass", Need::Code(Code::Four)),
    ("torv", Need::Code(Code::Four)),
    ("torvet", Need::Code(Code::Four)),
    ("bakken", Need::Code(Code::Four)),
    // Finnish.
    ("katu", Need::Nothing),
    ("kuja", Need::Nothing),
    ("polku", Need::Nothing),
    ("esplanadi", Need::Nothing),
    ("tie", Need::FinnishRoad),
    ("tori", Need::Code(Code::Five)),
    ("ranta", Need::Code(Code::Five)),
    ("aukio", Need::Code(Code::Five)),
];

/// What stands before an ending in a word that names no street: numbered
/// roads, railways, and words of other languages (`Brigade`, `Regata`).
const NO_STREETS: [&str; 25] = [
    "riks",
    "l\u{e4}ns",
    "europa",
    "motor",
    "j\u{e4}rn",
    "huvud",
    "hoved",
    "jern",
    "fylkes",
    "omfarts",
    "ud",
    "om",
    "gen",
    "nor",
    "bri",
    "rene",
    "re",
    "fre",
    "fra",
    "dele",
    "mel",
    "moottori",
    "rauta",
    "maan",
    "valta",
];

/// Kinds of street in a word of their own, after a genitive.
const APART: [(&str, Need); 9] = [
    ("gata", Need::Nothing),
    ("v\u{e4}g", Need::Nothing),
    ("vej", Need::Nothing),
    ("vei", Need::Nothing),
    ("veg", Need::Nothing),
    ("gate", Need::Gate),
    ("plads", Need::Code(Code::Four)),
    ("plass", Need::Code(Code::Four)),
    ("all\u{e9}", Need::Code(Code::Four)),
];

/// Words before the name that belong to it (`Norra Hamngatan 5`).
const FIRST_WORDS: [&str; 27] = [
    "norra",
    "s\u{f6}dra",
    "\u{f6}stra",
    "v\u{e4}stra",
    "stora",
    "lilla",
    "gamla",
    "nya",
    "\u{f6}vre",
    "nedre",
    "sankt",
    "nordre",
    "s\u{f8}ndre",
    "\u{f8}stre",
    "vestre",
    "\u{f8}vre",
    "store",
    "lille",
    "gammel",
    "gamle",
    "ny",
    "it\u{e4}inen",
    "l\u{e4}ntinen",
    "pohjoinen",
    "etel\u{e4}inen",
    "iso",
    "vanha",
];

/// Words that a sentence starts with and that are no part of a name.
const OPENERS: [&str; 19] = [
    "i",
    "p\u{e5}",
    "ved",
    "vid",
    "til",
    "till",
    "fra",
    "fr\u{e5}n",
    "langs",
    "l\u{e4}ngs",
    "mellem",
    "mellom",
    "mellan",
    "n\u{e6}r",
    "n\u{e4}ra",
    "mod",
    "mot",
    "bag",
    "bak",
];

/// Words after the number that go on with the sentence and are nothing it
/// counts.
const GOES_ON: [&str; 52] = [
    // Swedish, Danish and Norwegian.
    "i",
    "p\u{e5}",
    "och",
    "og",
    "\u{e4}r",
    "er",
    "var",
    "har",
    "som",
    "till",
    "til",
    "fr\u{e5}n",
    "fra",
    "med",
    "f\u{f6}r",
    "for",
    "vid",
    "ved",
    "eller",
    "d\u{e4}r",
    "der",
    "hvor",
    "samt",
    "den",
    "kl",
    "men",
    "blev",
    "ble",
    "ligger",
    "sedan",
    "siden",
    "om",
    "mot",
    "mod",
    // Finnish.
    "on",
    "oli",
    "ja",
    "tai",
    "sek\u{e4}",
    "eli",
    "sijaitsee",
    "jossa",
    "ei",
    "kun",
    // English.
    "and",
    "or",
    "in",
    "is",
    "was",
    "at",
    "near",
    "with",
];

/// Whether the text at `at` goes on with a postal code and a city, and how
/// the code is written. The country may stand before it (`SE-111 23`).
pub(super) fn postal_code(text: &str, at: usize) -> Option<Code> {
    let b = text.as_bytes();
    let mut p = space(b, if b.get(at) == Some(&b',') { at + 1 } else { at })?;
    let country = b[p..].iter().take(3).take_while(|c| c.is_ascii_uppercase()).count();
    if country > 0 && b.get(p + country) == Some(&b'-') {
        p += country + 1;
    }
    let run = |at: usize| b[at.min(b.len())..].iter().take(6).take_while(|c| c.is_ascii_digit()).count();
    let first = run(p);
    let (code, end) = match (first, b.get(p + first)) {
        (4, _) => (Code::Four, p + 4),
        (5, _) => (Code::Five, p + 5),
        (3, Some(b' ')) if run(p + 4) == 2 => (Code::ThreeTwo, p + 6),
        (2, Some(b'-')) if run(p + 3) == 3 => (Code::TwoThree, p + 6),
        _ => return None,
    };
    space(b, end).is_some_and(|city| capitalized(&text[city..])).then_some(code)
}

/// Whether nothing after the number at `end` takes it for a count: the
/// phrase ends there, or a name or one of `goes_on` follows.
pub(super) fn counts_nothing(text: &str, end: usize, goes_on: &[&str]) -> bool {
    space(text.as_bytes(), end).and_then(|at| word(text, at)).is_none_or(|w| capitalized(w) || is_one_of(w, goes_on))
}

/// Whether a word for an address (`Adress:`, `osoitteessa`) stands right
/// before `from`.
pub(super) fn called_an_address(text: &str, from: usize) -> bool {
    words_before(&text[..from], 1).first().is_some_and(|w| is_one_of(w, default_labels(PiiKind::StreetAddress)))
}

/// `name` without `end`, in any case.
fn without_end<'t>(name: &'t str, end: &str) -> Option<&'t str> {
    let mut rest = name.char_indices().rev();
    let mut cut = name.len();
    for want in end.chars().rev() {
        let (at, c) = rest.next()?;
        if c != want && !c.to_lowercase().eq([want]) {
            return None;
        }
        cut = at;
    }
    Some(&name[..cut])
}

/// The word before the one at `from`, one space between them.
fn previous(text: &str, from: usize) -> Option<(usize, &str)> {
    let to = space_before(text, from)?;
    word_before(text, to).map(|start| (start, &text[start..to]))
}

/// A capital letter alone and what may follow it: `12 B`, for a Finnish
/// street a flat too (`12 A 4`), a Danish floor and side (`14, 2. th`), a
/// Swedish flat (`5 lgh 1102`). Answers the end, and whether the number has
/// a Finnish flat.
fn unit(text: &str, end: usize) -> (usize, bool) {
    let b = text.as_bytes();
    let digits = |at: usize, most: usize| {
        let n = b[at.min(b.len())..].iter().take(most + 1).take_while(|c| c.is_ascii_digit()).count();
        (1..=most).contains(&n).then_some(at + n)
    };
    if let Some(at) = space(b, end)
        && matches!(b.get(at), Some(b'A'..=b'H' | b'J'..=b'Z'))
        && on_end(text, at + 1)
        && !matches!(b.get(at + 1), Some(b'-' | b'\'' | b'&'))
    {
        let flat = space(b, at + 1).and_then(|n| digits(n, 3)).filter(|&e| on_end(text, e));
        let decimal = |e: usize| matches!(b[e..], [b'.' | b',' | b':' | b'-', b'0'..=b'9', ..]);
        return match flat {
            Some(e) if !decimal(e) => (e, true),
            _ => (at + 1, false),
        };
    }
    let rest = |at: usize, words: &[&str]| word(text, at).filter(|w| is_one_of(w, words)).map(|w| at + w.len());
    let comma = end + usize::from(b.get(end) == Some(&b','));
    let Some(at) = space(b, comma) else { return (end, false) };
    if let Some(flat) = rest(at, &["lgh"]).and_then(|e| space(b, e)).and_then(|n| digits(n, 4)) {
        return (flat, false);
    }
    let side = digits(at, 2)
        .or_else(|| rest(at, &["st"]))
        .filter(|&e| b.get(e) == Some(&b'.'))
        .and_then(|e| space(b, e + 1))
        .and_then(|s| rest(s, &["th", "tv", "mf", "sal"]));
    (side.unwrap_or(end), false)
}

/// `Mannerheimintie`: a road in Finnish and the end of many Dutch, German
/// and English words (`Vakantie`, `Partie`, `Auntie`). It needs a genitive
/// in `-in`, an `ä` or `ö`, a flat after the number, a postal code or a word
/// for an address.
fn finnish_road(stem: &str, flat: bool, code: Option<Code>, called: bool) -> bool {
    let name = stem.to_lowercase();
    flat || called || code == Some(Code::Five) || name.ends_with("in") || name.contains(['\u{e4}', '\u{f6}'])
}

/// `Kongens gate 5`: `Dallas gate 5` is at an airport. It needs a word such
/// as `i` or `ved` or a word for an address before the name, or a postal code
/// after the number. Only `Karl Johans gate` is taken without.
fn norwegian_gate(text: &str, from: usize, name: &str, code: Option<Code>, called: bool) -> bool {
    called
        || code == Some(Code::Four)
        || name.starts_with("Karl Johans ")
        || previous(text, from).is_some_and(|(_, w)| is_one_of(w, &OPENERS))
}

/// Where the name before the kind of street at `kind` starts: a capitalized
/// genitive, and the capitalized words and initials before it.
fn genitive(text: &str, kind: usize, any: bool) -> Option<usize> {
    let (mut from, w) = previous(text, kind)?;
    let owner = w.ends_with(['s', 'x', 'z']) && !w.ends_with("'s") && !w.ends_with("\u{2019}s");
    if !capitalized(w) || !(owner || any) || is_one_of(w, &OPENERS) {
        return None;
    }
    for _ in 0..3 {
        // `H.C. Andersens`, `St. Olavs`.
        let head = &text[..from];
        let short = head.strip_suffix(". ").or_else(|| head.strip_suffix('.')).map(str::len);
        let next = match short {
            Some(to) => word_before(text, to).filter(|&start| to - start <= 2),
            None => previous(text, from).filter(|(_, w)| w.chars().count() > 1 && !is_one_of(w, &OPENERS)).map(|p| p.0),
        };
        match next.filter(|&start| capitalized(&text[start..])) {
            Some(start) => from = start,
            None => break,
        }
    }
    Some(from)
}

/// The address whose house number starts at `start`: where it starts and
/// ends.
pub(super) fn find(text: &str, start: usize) -> Option<(usize, usize)> {
    let at = space_before(text, start)?;
    let kind = word_before(text, at)?;
    let name = &text[kind..at];
    let apart = APART.iter().find(|(w, _)| without_end(name, w) == Some(""));
    let (need, stem) = match apart {
        Some(&(_, need)) => (need, ""),
        None if capitalized(name) => ENDS
            .iter()
            .find_map(|&(e, need)| without_end(name, e).filter(|s| !s.is_empty()).map(|stem| (need, stem)))?,
        None => return None,
    };
    let number = house(text, start)?;
    let (end, flat) = unit(text, number);
    let code = postal_code(text, end);
    let from = if apart.is_some() {
        genitive(text, kind, code.is_some())?
    } else {
        let long = stem.chars().count() > 1 && !stem.ends_with('-');
        if code.is_none() && (!long || no_street(name, stem)) {
            return None;
        }
        previous(text, kind)
            .filter(|(_, w)| capitalized(w) && FIRST_WORDS.contains(&w.to_lowercase().as_str()))
            .map_or(kind, |(first, _)| first)
    };
    let called = called_an_address(text, from);
    let enough = match need {
        Need::Nothing => true,
        Need::Code(want) => called || code == Some(want),
        Need::FinnishRoad => finnish_road(stem, flat, code, called),
        Need::Gate => norwegian_gate(text, from, &text[from..at], code, called),
    };
    let counted = || like_a_year(&text[start..number]) || !counts_nothing(text, end, &GOES_ON);
    (enough && (code.is_some() || !counted())).then_some((from, end))
}

/// Whether `name` with `stem` before its ending is a numbered road or a word
/// that ends like a street. `Ringvej 3` is a ring road in Danish, and
/// `Ringvägen 100` a street in Swedish.
fn no_street(name: &str, stem: &str) -> bool {
    let stem = stem.to_lowercase();
    NO_STREETS.contains(&stem.as_str()) || stem.ends_with("bri") || name.eq_ignore_ascii_case("ringvej")
}
