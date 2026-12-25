//! Street addresses as Poland and the Czech Republic write them.
//!
//! Polish has the kind of street before the name, mostly shortened: `ul.
//! Marszałkowska 12`, `al. Jerozolimskie 44`, `przy ul. Długiej 7 m. 4`.
//! Czech often leaves it out, and `Vinohradská 12` alone could be anything,
//! so a Czech address needs a postal code after the number or a word for an
//! address before the name; only `ulice` and `ulica` name a street
//! without. A number of a house may have two parts (`1234/12`, `7/9`).

use super::address::{capitalized, space};
use super::street_abroad::{like_a_year, space_before, word, word_before};
use super::street_north::{Code, called_an_address, counts_nothing, postal_code};
use crate::text::on_end;
use crate::window::{is_one_of, words_before};

const MAX_NAME_WORDS: usize = 5;

/// Kinds of street before the name, with a full stop.
const SHORT_KINDS: [&str; 3] = ["ul", "al", "pl"];
/// The same in full, in the cases a sentence uses, and `ulica` and `ulice`
/// in Czech and Slovak.
const KINDS: [&str; 13] = [
    "ulica",
    "ulicy",
    "ulic\u{119}",
    "ulic\u{105}",
    "ulice",
    "ulici",
    "plac",
    "placu",
    "aleja",
    "alei",
    "aleje",
    "alejach",
    "alej\u{119}",
];
/// Titles inside a Polish name (`ul. gen. Andersa 5`).
const TITLES: [&str; 12] =
    ["\u{15b}w", "gen", "ks", "p\u{142}k", "mjr", "kpt", "dr", "prof", "kard", "bp", "abp", "marsz"];
/// Months of streets named after a day (`ul. 3 Maja 5`).
const MONTHS: [&str; 4] = ["Maja", "Listopada", "Stycznia", "Sierpnia"];

/// Czech and Slovak kinds after a name (`Václavské náměstí 1`) or before it
/// (`náměstí Míru 5`).
const PLACES: [&str; 5] =
    ["n\u{e1}m\u{11b}st\u{ed}", "n\u{e1}mestie", "t\u{159}\u{ed}da", "trieda", "n\u{e1}b\u{159}e\u{17e}\u{ed}"];
const SHORT_PLACES: [&str; 2] = ["n\u{e1}m", "t\u{159}"];

/// Words after the number that go on with the sentence.
const GOES_ON: [&str; 24] = [
    // Polish.
    "w", "we", "i", "oraz", "na", "jest", "to", "lub", "do", "od", "z", "przy", "gdzie", "nie", "za",
    // Czech.
    "v", "ve", "a", "je", "nebo", "kde", "se", "byl", "u",
];

/// The end of the house number at `start`: up to four digits, a letter, and
/// a second number after a slash or a hyphen.
fn house(text: &str, start: usize) -> Option<usize> {
    let b = text.as_bytes();
    let part = |at: usize| {
        let n = b[at.min(b.len())..].iter().take(5).take_while(|c| c.is_ascii_digit()).count();
        if !(1..=4).contains(&n) || b[at] == b'0' {
            return None;
        }
        let end = at + n;
        let letter = b.get(end).is_some_and(u8::is_ascii_alphabetic) && on_end(text, end + 1);
        Some(end + usize::from(letter))
    };
    let mut end = part(start)?;
    if matches!(b.get(end), Some(b'/' | b'-'))
        && let Some(second) = part(end + 1)
    {
        end = second;
    }
    let goes_on = matches!(b[end..], [b'.' | b',' | b':' | b'/' | b'-', b'0'..=b'9', ..]);
    (on_end(text, end) && !goes_on && b.get(end) != Some(&b'%')).then_some(end)
}

/// The end of a flat after a Polish house number: `7 m. 4`, `12 lok. 3`.
fn flat(text: &str, end: usize) -> Option<usize> {
    let b = text.as_bytes();
    let at = space(b, end)?;
    let w = word(text, at).filter(|w| ["m", "lok", "lokal", "mieszkanie"].contains(w))?;
    let after = at + w.len();
    let after = after + usize::from(b.get(after) == Some(&b'.'));
    let number = space(b, after).unwrap_or(after);
    let n = b[number..].iter().take(5).take_while(|c| c.is_ascii_digit()).count();
    let stop = number + n;
    ((1..=4).contains(&n) && number > at + w.len() && on_end(text, stop)).then_some(stop)
}

/// Where the kind of street before the name that ends at `at` starts:
/// `ul. gen. Andersa`, `ul. 3 Maja`, `placu Zbawiciela`.
fn polish(text: &str, at: usize) -> Option<usize> {
    let mut p = at;
    // The word to the right of the one read, and whether it is the day of a
    // street like `3 Maja`, which only the kind stands before.
    let (mut next, mut day) = ("", false);
    for _ in 0..MAX_NAME_WORDS {
        let dot = text[..p].ends_with('.');
        let end = p - usize::from(dot);
        let from = word_before(text, end)?;
        let w = &text[from..end];
        if !next.is_empty() && is_one_of(w, if dot { &SHORT_KINDS[..] } else { &KINDS[..] }) {
            // `Smith et al. Nature 5`.
            let cited = words_before(&text[..from], 1).first().is_some_and(|w| w.eq_ignore_ascii_case("et"));
            return (!cited).then_some(from);
        }
        let initial = || w.chars().count() == 1 && capitalized(w);
        let number = w.len() <= 2 && w.bytes().all(|c| c.is_ascii_digit());
        let named = if dot { !next.is_empty() && (TITLES.contains(&w) || initial()) } else { capitalized(w) };
        if day || !(named || (!dot && number && MONTHS.contains(&next))) {
            return None;
        }
        (next, day) = (w, number);
        p = space_before(text, from).or_else(|| text[..from].ends_with('.').then_some(from))?;
    }
    None
}

/// Where a Czech or Slovak name that ends at `at` starts, and whether it
/// has `ulice` or `ulica` in it.
fn czech(text: &str, at: usize) -> Option<(usize, bool)> {
    let last = word_before(text, at)?;
    let w = &text[last..at];
    let lower = w.to_lowercase();
    let previous = space_before(text, last);
    let before = previous.and_then(|to| word_before(text, to).map(|from| (from, &text[from..to])));
    let street = ["ulice", "ulica", "ulici"].contains(&lower.as_str());
    if street || PLACES.contains(&lower.as_str()) {
        return before.filter(|(_, w)| capitalized(w)).map(|(from, _)| (from, street));
    }
    if !capitalized(w) {
        return None;
    }
    if let Some((from, _)) = before.filter(|(_, w)| PLACES.contains(&w.to_lowercase().as_str())) {
        return Some((from, false));
    }
    if let Some(to) = previous.and_then(|p| text[..p].strip_suffix('.').map(str::len))
        && let Some(from) = word_before(text, to)
        && SHORT_PLACES.contains(&text[from..to].to_lowercase().as_str())
    {
        return Some((from, false));
    }
    // The name of a street is an adjective here: `Vinohradská`, `Karlova`.
    ["\u{e1}", "\u{ed}", "ova"].iter().any(|e| lower.ends_with(e)).then_some((last, false))
}

/// The address whose house number starts at `start`: where it starts and
/// ends.
pub(super) fn find(text: &str, start: usize) -> Option<(usize, usize)> {
    let at = space_before(text, start)?;
    if !text[..at].ends_with(char::is_alphabetic) {
        return None;
    }
    let polish = polish(text, at);
    let (from, sure) = polish.map(|from| (from, true)).or_else(|| czech(text, at))?;
    let number = house(text, start)?;
    let end = polish.and_then(|_| flat(text, number)).unwrap_or(number);
    let code = postal_code(text, end);
    let coded = matches!(code, Some(Code::ThreeTwo | Code::TwoThree));
    let counted = || like_a_year(&text[start..number]) || !counts_nothing(text, end, &GOES_ON);
    (coded || ((sure || called_an_address(text, from)) && !counted())).then_some((from, end))
}
