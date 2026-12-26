//! Street addresses as Poland and the Czech Republic write them.
//!
//! Polish has the kind of street before the name, mostly shortened: `ul.
//! Marszałkowska 12`, `al. Jerozolimskie 44`, `przy ul. Długiej 7 m. 4`.
//! `pl.` is a square, and in Hungarian `például`, "for example" (`pl. Boeing
//! 747`), so a square needs a sign of an address next to it.
//! Czech often leaves it out, and `Vinohradská 12` alone could be anything,
//! so a Czech address needs a postal code after the number or a word for an
//! address before the name; only `ulice` and `ulica` name a street
//! without. A number of a house may have two parts (`1234/12`, `7/9`).

use turbo_analysis_layers::PiiKind;

use super::address::{capitalized, space};
use super::street_abroad::{like_a_year, space_before, word, word_before};
use super::street_north::{Code, called_an_address, counts_nothing, postal_code};
use crate::text::on_end;
use crate::window::{default_labels, is_one_of, words_before};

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
/// Words right before a square that is an address: where something is
/// (`przy pl. Zbawiciela 1`), and where somebody lives or has a seat (`Adres
/// zamieszkania: pl. Wolności 7`).
const AT_A_SQUARE: [&str; 23] = [
    "przy",
    "na",
    "w",
    "we",
    "z",
    "ze",
    "do",
    "od",
    "obok",
    "ko\u{142}o",
    "pod",
    "nad",
    "zam",
    "zamieszka\u{142}y",
    "zamieszka\u{142}a",
    "zamieszkania",
    "zameldowania",
    "korespondencyjny",
    "siedziba",
    "siedziby",
    "siedzib\u{105}",
    "mieszka",
    "mieszkam",
];
/// Titles inside a Polish name (`ul. gen. Andersa 5`).
const TITLES: [&str; 12] =
    ["\u{15b}w", "gen", "ks", "p\u{142}k", "mjr", "kpt", "dr", "prof", "kard", "bp", "abp", "marsz"];
/// Months of streets named after a day (`ul. 3 Maja 5`).
const MONTHS: [&str; 12] = [
    "Stycznia",
    "Lutego",
    "Marca",
    "Kwietnia",
    "Maja",
    "Czerwca",
    "Lipca",
    "Sierpnia",
    "Wrze\u{15b}nia",
    "Pa\u{17a}dziernika",
    "Listopada",
    "Grudnia",
];

/// Czech and Slovak kinds after a name (`Václavské náměstí 1`) or before it
/// (`náměstí Míru 5`).
const PLACES: [&str; 5] =
    ["n\u{e1}m\u{11b}st\u{ed}", "n\u{e1}mestie", "t\u{159}\u{ed}da", "trieda", "n\u{e1}b\u{159}e\u{17e}\u{ed}"];
/// The same shortened, with a full stop.
const SHORT_PLACES: [&str; 2] = ["n\u{e1}m", "t\u{159}"];

/// Prepositions a Czech name starts with: `Na Příkopě`.
const LEADS: [&str; 9] = ["Na", "Nad", "Pod", "U", "K", "Ke", "Za", "P\u{159}ed", "Mezi"];
/// Cities and a country in `ova`, the ending of `Karlova` and `Husova`.
const NO_STREETS: [&str; 8] = ["genova", "padova", "mantova", "moldova", "cordova", "casanova", "villanova", "kosova"];

/// Words after the number that go on with the sentence.
const GOES_ON: [&str; 35] = [
    // Polish.
    "w",
    "we",
    "i",
    "oraz",
    "na",
    "jest",
    "to",
    "lub",
    "do",
    "od",
    "z",
    "przy",
    "gdzie",
    "nie",
    "za",
    "o",
    "tel",
    "telefon",
    "kom",
    "godz",
    "obok",
    "ko\u{142}o",
    "mi\u{119}dzy",
    "pi\u{119}tro",
    "klatka",
    "wej\u{15b}cie",
    // Czech.
    "v",
    "ve",
    "a",
    "je",
    "nebo",
    "kde",
    "se",
    "byl",
    "u",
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
            // `Smith et al. Nature 5`, and `se aleja`, moves away in Spanish.
            let other = words_before(&text[..from], 1).first().is_some_and(|w| is_one_of(w, &["et", "se"]));
            return (!other).then(|| official(text, from));
        }
        let initial = || w.chars().count() == 1 && capitalized(w);
        let number = w.len() <= 2 && w.bytes().all(|c| c.is_ascii_digit());
        // `ul. Żwirki i Wigury 5`.
        let and = !dot && w == "i" && !next.is_empty();
        let named = if dot { !next.is_empty() && (TITLES.contains(&w) || initial()) } else { capitalized(w) || and };
        if day || !(named || (!dot && number && MONTHS.contains(&next))) {
            return None;
        }
        (next, day) = (w, number);
        p = space_before(text, from).or_else(|| text[..from].ends_with('.').then_some(from))?;
    }
    None
}

/// `ul. Plac Wolności 5`: where the `ul.` starts that registers write before
/// a square, or else `from`.
fn official(text: &str, from: usize) -> usize {
    let dot = space_before(text, from).filter(|&p| text[..p].ends_with('.')).map(|p| p - 1);
    dot.and_then(|end| word_before(text, end).filter(|&at| text[at..end].eq_ignore_ascii_case("ul"))).unwrap_or(from)
}

/// What stands for a street in a Czech or Slovak name.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Sign {
    /// `ulice` or `ulica`: enough without a postal code.
    Street,
    /// `náměstí`, or the ending of an adjective: `Vinohradská`.
    Name,
    /// The ending `ova` or a preposition: `Karlova`, `Na Příkopě`.
    Loose,
}

/// Where a Czech or Slovak name that ends at `at` starts, and what makes it
/// one.
fn czech(text: &str, at: usize) -> Option<(usize, Sign)> {
    let previous = |from: usize| {
        let to = space_before(text, from)?;
        word_before(text, to).map(|start| (start, &text[start..to]))
    };
    let short = |w: &str| SHORT_PLACES.contains(&w.to_lowercase().as_str());
    // `Václavské nám. 5`.
    if let Some(end) = text[..at].strip_suffix('.').map(str::len) {
        let kind = word_before(text, end).filter(|&from| short(&text[from..end]))?;
        return previous(kind).filter(|(_, w)| capitalized(w)).map(|(from, _)| (from, Sign::Name));
    }
    let last = word_before(text, at)?;
    let w = &text[last..at];
    // Every kind and ending below ends in one of these.
    let ending = |c: char| "aei\u{e1}\u{ed}AEI\u{c1}\u{cd}".contains(c);
    let lower = if (w.len() > 3 || !w.is_ascii()) && w.ends_with(ending) { w.to_lowercase() } else { String::new() };
    let before = previous(last);
    let street = ["ulice", "ulica", "ulici"].contains(&lower.as_str());
    if street || PLACES.contains(&lower.as_str()) {
        let sign = if street { Sign::Street } else { Sign::Name };
        return before.filter(|(_, w)| capitalized(w)).map(|(from, _)| (from, sign));
    }
    // `Na Příkopě`, `U Lužického semináře`.
    let lead = |found: Option<(usize, &str)>| found.filter(|(_, w)| LEADS.contains(w)).map(|(from, _)| from);
    let leads = match before {
        Some((from, first)) if !LEADS.contains(&first) => lead(previous(from)).filter(|_| capitalized(first)),
        _ => lead(before).filter(|_| capitalized(w)),
    };
    if let Some(from) = leads {
        return Some((from, Sign::Loose));
    }
    if !capitalized(w) {
        return None;
    }
    if let Some((from, _)) = before.filter(|(_, w)| PLACES.contains(&w.to_lowercase().as_str())) {
        return Some((from, Sign::Name));
    }
    if let Some(to) = space_before(text, last).and_then(|p| text[..p].strip_suffix('.').map(str::len))
        && let Some(from) = word_before(text, to).filter(|&from| short(&text[from..to]))
    {
        return Some((from, Sign::Name));
    }
    // The name of a street is an adjective here.
    if lower.ends_with(['\u{e1}', '\u{ed}']) {
        return Some((last, Sign::Name));
    }
    (lower.ends_with("ova") && !NO_STREETS.contains(&lower.as_str())).then_some((last, Sign::Loose))
}

/// The address whose house number starts at `start`, after a name that ends at
/// `at`: where it starts and ends.
pub(super) fn find(text: &str, start: usize, at: usize) -> Option<(usize, usize)> {
    if !text[..at].ends_with(|c: char| c.is_alphabetic() || c == '.') {
        return None;
    }
    let number = house(text, start)?;
    let polish = polish(text, at);
    let (from, sign) = polish.map(|from| (from, Sign::Street)).or_else(|| czech(text, at))?;
    let flat = polish.and_then(|_| flat(text, number));
    let end = flat.unwrap_or(number);
    let coded = match postal_code(text, end) {
        Some(Code::ThreeTwo | Code::TwoThree) => true,
        // `120 00` without its space: many countries write five digits.
        Some(Code::Five) => sign == Sign::Name,
        _ => false,
    };
    let counted = || like_a_year(&text[start..number]) || !counts_nothing(text, end, &GOES_ON);
    // `pl. Boeing 747` is an example in Hungarian.
    let square = polish.is_some() && text[from..].get(..3).is_some_and(|kind| kind.eq_ignore_ascii_case("pl."));
    let shown = || {
        // `Adres firmy: pl. Bankowy 3/5` has a word between.
        let before = words_before(&text[..from], 2);
        let called = before.iter().any(|w| is_one_of(w, default_labels(PiiKind::StreetAddress)));
        let at = before.last().is_some_and(|w| is_one_of(w, &AT_A_SQUARE));
        flat.is_some() || at || called || code_near(text, from, end)
    };
    let sure = (sign == Sign::Street && (!square || shown())) || called_an_address(text, from);
    (coded || (sure && !counted())).then_some((from, end))
}

/// Whether a Polish postal code stands on the line before the address from
/// `from` to `end` (`00-950 Warszawa, pl. Bankowy 3/5`) or starts the next
/// line, as an address in lines has it.
fn code_near(text: &str, from: usize, end: usize) -> bool {
    let code = |b: &[u8]| matches!(b, [a, b, b'-', c, d, e, ..] if [a, b, c, d, e].iter().all(|x| x.is_ascii_digit()));
    // A city and a comma stand between, so the code is not far.
    let b = text.as_bytes();
    let line = b[from.saturating_sub(48)..from].rsplit(|c| *c == b'\n').next().unwrap_or_default();
    let alone = |i: usize| !(i > 0 && line[i - 1].is_ascii_digit()) && !line.get(i + 6).is_some_and(u8::is_ascii_digit);
    let before = (0..line.len()).any(|i| code(&line[i..]) && alone(i));
    let below = text[end..].strip_prefix(',').unwrap_or(&text[end..]);
    let below = below.strip_prefix('\r').unwrap_or(below).strip_prefix('\n');
    before || below.is_some_and(|l| code(l.as_bytes()))
}
