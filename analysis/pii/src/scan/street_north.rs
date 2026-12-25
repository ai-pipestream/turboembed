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

mod words;

use super::address::{capitalized, space};
use super::street_abroad::{like_a_year, space_before, word, word_before};
use crate::text::{on_end, on_word_start};
use crate::window::{default_labels, is_one_of, words_before};
use turbo_analysis_layers::PiiKind;
use words::{FIRST_WORDS, GOES_ON, NO_STREETS, NOT_IN_A_NAME, OPENERS, PERSONS, SHORT_FIRST_WORDS};

/// What an ending needs besides a name before it and a number after it.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Need {
    Nothing,
    /// A postal code of one of these layouts and a city, or a word for an
    /// address.
    Code(&'static [Code]),
    /// The signs of a street in `gata`: see [`nordic_gata`].
    Gata,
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
    /// Finland: `33100 Tampere`, and the Swedish or Czech code with no space.
    Five,
    /// Sweden, the Czech Republic and Slovakia: `111 23 Stockholm`.
    ThreeTwo,
    /// Poland: `00-590 Warszawa`.
    TwoThree,
}

/// The codes of Sweden, of Denmark and Norway, of all three, and of Finland.
const SE: &[Code] = &[Code::ThreeTwo, Code::Five];
const DK_NO: &[Code] = &[Code::Four];
const SE_NO: &[Code] = &[Code::ThreeTwo, Code::Five, Code::Four];
const FI: &[Code] = &[Code::Five];

/// Ends of a name in one word. The longer of two that fit comes first.
const ENDS: [(&str, Need); 36] = [
    // Swedish.
    ("gatan", Need::Nothing),
    ("v\u{e4}gen", Need::Nothing),
    ("gr\u{e4}nden", Need::Nothing),
    ("gr\u{e4}nd", Need::Nothing),
    ("v\u{e4}g", Need::Code(SE)),
    ("torget", Need::Code(SE_NO)),
    ("torg", Need::Code(SE_NO)),
    ("platsen", Need::Code(SE)),
    // Not with five digits together: `Masterplan 5, 10115 Berlin`.
    ("plan", Need::Code(&[Code::ThreeTwo])),
    ("stigen", Need::Code(SE_NO)),
    ("backen", Need::Code(SE)),
    ("all\u{e9}n", Need::Code(SE)),
    // Danish and Norwegian. Swedish shares `gata`.
    ("gade", Need::Nothing),
    ("vejen", Need::Nothing),
    ("vej", Need::Nothing),
    ("str\u{e6}de", Need::Nothing),
    ("gata", Need::Gata),
    ("gaten", Need::Nothing),
    ("veien", Need::Nothing),
    ("vegen", Need::Nothing),
    ("gate", Need::Code(DK_NO)),
    ("vei", Need::Code(DK_NO)),
    ("plads", Need::Code(DK_NO)),
    ("pladsen", Need::Code(DK_NO)),
    ("plass", Need::Code(DK_NO)),
    ("torv", Need::Code(DK_NO)),
    ("torvet", Need::Code(DK_NO)),
    ("bakken", Need::Code(DK_NO)),
    // Finnish.
    ("katu", Need::Nothing),
    ("kuja", Need::Nothing),
    ("polku", Need::Nothing),
    ("esplanadi", Need::Nothing),
    ("tie", Need::FinnishRoad),
    ("tori", Need::Code(FI)),
    ("ranta", Need::Code(FI)),
    ("aukio", Need::Code(FI)),
];

/// Kinds of street in a word of their own, after a genitive.
const APART: [(&str, Need); 9] = [
    // After a genitive, so no `Niigata`.
    ("gata", Need::Nothing),
    ("v\u{e4}g", Need::Nothing),
    ("vej", Need::Nothing),
    ("vei", Need::Nothing),
    ("veg", Need::Gate),
    ("gate", Need::Gate),
    ("plads", Need::Code(DK_NO)),
    ("plass", Need::Code(DK_NO)),
    ("all\u{e9}", Need::Code(DK_NO)),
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
    // Most names differ in the last letter already.
    let (last, want) = (name.bytes().next_back()?, end.bytes().next_back()?);
    if last.is_ascii() && !last.eq_ignore_ascii_case(&want) {
        return None;
    }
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
    /// `Qualitätsgarantie`, `Mobilitätspartie`, `Vakantie 5 A 3`.
    const FOREIGN: [&str; 9] = ["garan", "vakan", "par", "kra", "ploma", "poli", "edi", "sor", "iden"];
    let name = stem.to_lowercase();
    let sign = || flat || name.ends_with("in") || name.contains(['\u{e4}', '\u{f6}']);
    called || code == Some(Code::Five) || (!FOREIGN.iter().any(|w| name.ends_with(w)) && sign())
}

/// `Storgata`: Japanese places and surnames and Italian names end so too
/// (`Niigata`, `Nagata`, `Sant'Agata`), after `a` or `i`.
fn nordic_gata(stem: &str, code: Option<Code>, called: bool) -> bool {
    let name = stem.to_lowercase();
    let nordic = !name.ends_with(['a', 'i']) || ["vasa", "villa"].contains(&name.as_str());
    called || nordic || matches!(code, Some(Code::Four | Code::ThreeTwo))
}

/// `Kongens gate 5`: `Dallas gate 5` is at an airport. It needs a word such
/// as `i` or `ved` or a word for an address before the name, or a postal code
/// after the number. Only `Karl Johans gate` is taken without, and a `veg`
/// named after a person: `Olav Duuns veg 5`, not `Sainsburys veg 3`.
fn norwegian_gate(text: &str, from: usize, name: &str, code: Option<Code>, called: bool) -> bool {
    called
        || code == Some(Code::Four)
        || name.starts_with("Karl Johans ")
        || (name.ends_with("veg") && name.split(' ').count() > 2)
        || previous(text, from).is_some_and(|(_, w)| is_one_of(w, &OPENERS))
}

/// Where the name before the kind of street at `kind` starts: a capitalized
/// genitive, and the capitalized words and initials before it.
fn genitive(text: &str, kind: usize, any: bool) -> Option<usize> {
    let (from, w) = previous(text, kind)?;
    let owner = w.ends_with(['s', 'x', 'z']) && !w.ends_with("'s") && !w.ends_with("\u{2019}s");
    if !capitalized(w) || !(owner || any) || is_one_of(w, &OPENERS) {
        return None;
    }
    Some(names_before(text, from, 3))
}

/// Where up to `most` capitalized words and initials before `from` start.
fn names_before(text: &str, mut from: usize, most: usize) -> usize {
    let name = |w: &str| w.chars().count() > 1 && !is_one_of(w, &OPENERS) && !is_one_of(w, &NOT_IN_A_NAME);
    for _ in 0..most {
        // `H.C. Andersens`, `St. Olavs`.
        let head = &text[..from];
        let short = head.strip_suffix(". ").or_else(|| head.strip_suffix('.')).map(str::len);
        let next = match short {
            Some(to) => word_before(text, to).filter(|&start| to - start <= 2),
            None => previous(text, from).filter(|(_, w)| name(w)).map(|p| p.0),
        };
        match next.filter(|&start| capitalized(&text[start..])) {
            Some(start) => from = start,
            None => break,
        }
    }
    from
}

/// Where the name that ends in the word at `kind` starts: at a word such as
/// `Norra`, `Gl.` or `S:t` before it, or at the first name of a person in
/// [`PERSONS`] (`Birger Jarlsgatan 5`).
fn first_words(text: &str, kind: usize, stem: &str) -> usize {
    let lower = |w: &str| w.to_lowercase();
    if let Some((first, w)) = previous(text, kind)
        && capitalized(w)
        && FIRST_WORDS.contains(&lower(w).as_str())
    {
        return first;
    }
    let head = &text[..space_before(text, kind).unwrap_or(kind)];
    if head.ends_with("S:t") && on_word_start(text, head.len() - 3) {
        return head.len() - 3;
    }
    if let Some(short) = head.strip_suffix('.').and_then(|h| word_before(text, h.len()))
        && capitalized(&text[short..])
        && SHORT_FIRST_WORDS.contains(&lower(&text[short..head.len() - 1]).as_str())
    {
        return short;
    }
    let owner = lower(stem);
    let first = PERSONS.iter().filter(|(name, _)| *name == owner).flat_map(|(_, first)| *first).find_map(|first| {
        let from = head.len().checked_sub(first.len())?;
        let named = head.get(from..)?.eq_ignore_ascii_case(first) && capitalized(&text[from..]);
        (named && on_word_start(text, from)).then_some(from)
    });
    first.unwrap_or(kind)
}

/// The address whose house number is over `start..number`, after a name that
/// ends at `at`: where it starts and ends.
pub(super) fn find(text: &str, start: usize, number: usize, at: usize) -> Option<(usize, usize)> {
    let kind = word_before(text, at)?;
    let name = &text[kind..at];
    // Most words before a number are longer or shorter than any of these.
    let short = (3..=5).contains(&name.len());
    let apart = APART.iter().filter(|_| short).find(|(w, _)| without_end(name, w) == Some(""));
    let (need, stem) = match apart {
        Some(&(_, need)) => (need, ""),
        None if capitalized(name) => ENDS
            .iter()
            .find_map(|&(e, need)| without_end(name, e).filter(|s| !s.is_empty()).map(|stem| (need, stem)))?,
        None => return None,
    };
    let (end, flat) = unit(text, number);
    let code = postal_code(text, end);
    let from = if apart.is_some() {
        genitive(text, kind, code.is_some())?
    } else {
        let long = stem.chars().count() > 1 && !stem.ends_with('-');
        // `Colgate 5, 2010 Edition` has what looks like a postal code.
        if name == "Colgate" || (code.is_none() && (!long || no_street(name, stem))) {
            return None;
        }
        first_words(text, kind, stem)
    };
    let called = called_an_address(text, from);
    let enough = match need {
        Need::Nothing => true,
        Need::Code(want) => called || code.is_some_and(|c| want.contains(&c)),
        Need::Gata => nordic_gata(stem, code, called),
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
    let word = ["bri", "dele"].iter().any(|w| stem.ends_with(w));
    word || NO_STREETS.contains(&stem.as_str()) || name.eq_ignore_ascii_case("ringvej")
}
