//! Whether eight or nine digits written without a `+` are a telephone
//! number: Denmark and Norway write eight, Poland, the Czech Republic,
//! Spain and Portugal nine, and Finland and Sweden eight or nine with a
//! trunk `0`.
//!
//! So few digits are in counts, amounts, dates and serial numbers too, so
//! the text has to call them a phone right before them (`Tlf. 22 55 01 23`),
//! with at most two words such as `number is` between, and they have to
//! stand in the groups of [`PLANS`] or behind a trunk `0`.
//!
//! The scan runs after all others and reads only digits that none of them
//! reports, so a phone never takes in the end of a date, the start of the next
//! number or a company's number. Ten or eleven digits after a phone word of the
//! second pass (`Tfn 0701234567`, `Tlf. 4155 550 123`) are found here too, in
//! the layouts [`super::phone_layout`] takes after the words of the first.

use turbo_analysis_layers::{PiiEvidence, PiiKind};

use super::extension::extension_after;
use super::phone::{Cut, Run};
use super::phone_layout::{self, Written, joined};
use super::{BUILTIN_VERSION, Extractor};
use crate::hits::{Hits, Taken};
use crate::text::{before, letter_or_digit, on_end, on_number_start, whitespace};
use crate::window::{WindowConfig, default_labels, is_one_of, starts_a_date, word_right_before, words_after};

const MIN_DIGITS: usize = 8;
const MAX_DIGITS: usize = 9;
/// Digits of the longest phone that a word of the second pass names.
const LONGEST: usize = 11;

/// Words between a phone label and its number, next to those of
/// [`phone_layout::BETWEEN`].
const BETWEEN: [&str; 21] = [
    // Polish and Czech.
    "numer",
    "to",
    "jest",
    "do",
    "mnie",
    "nas",
    "pod",
    "na",
    "kom",
    "kom\u{f3}rkowy",
    "\u{10d}\u{ed}slo",
    "je",
    "mi",
    // Swedish, Danish, Norwegian and Finnish.
    "\u{e4}r",
    "er",
    "mitt",
    "mig",
    "meg",
    "oss",
    "p\u{e5}",
    "nro",
];

/// The groups those countries write, and the lowest first digit.
const PLANS: [(&[usize], u8); 8] = [
    // Denmark and Norway: `32 55 01 23`, and mobiles `412 34 567`.
    (&[2, 2, 2, 2], b'2'),
    (&[3, 2, 3], b'2'),
    (&[4, 4], b'2'),
    // Mobiles in Poland, the Czech Republic, Spain and Portugal.
    (&[3, 3, 3], b'2'),
    // Polish area codes, Lisbon and Madrid: `22 555 01 23`.
    (&[2, 3, 2, 2], b'1'),
    (&[2, 3, 4], b'1'),
    (&[2, 7], b'1'),
    (&[3, 2, 2, 2], b'2'),
];

/// Words that name eight or nine digits only: a mob is a crowd, and `GSM` a
/// radio network or grams per square metre.
const SHORT_ONLY: [&str; 4] = ["mob", "gsm", "kom\u{f3}rka", "kom\u{f3}rk\u{119}"];

/// Phone words of English, after which nine digits with no separator are a
/// mistyped number of ten.
const ENGLISH: [&str; 11] =
    ["phone", "telephone", "mobile", "cell", "fax", "call", "dial", "hotline", "helpline", "whatsapp", "my"];

/// Words after a number that counts something.
const UNITS: [&str; 28] = [
    "pixel", "pixels", "px", "euro", "euros", "eur", "kr", "nok", "sek", "dkk", "pln", "z\u{142}", "czk", "k\u{10d}",
    "usd", "dollar", "dollars", "kg", "mb", "gb", "mah", "mhz", "km", "percent", "prozent", "procent", "uhr", "people",
];

/// Whether eight digits are a date with its year from 1900 to 2099 in front
/// or at the end (`20240315`, `15032024`, `03152024`), or two such years.
pub(super) fn like_a_date(d: &[u8]) -> bool {
    let two = |at: usize| (d[at] - b'0') * 10 + d[at + 1] - b'0';
    let year = |at: usize| matches!(two(at), 19 | 20);
    let date = |day: usize, month: usize| matches!(two(day), 1..=31) && matches!(two(month), 1..=12);
    d.len() == MIN_DIGITS && ((year(0) && (date(6, 4) || year(4))) || (year(4) && (date(0, 2) || date(2, 0))))
}

/// Whether eight digits are two times of a day, as in opening hours: `08 00
/// 16 00`, `0930-1745`. The minutes are a quarter of an hour.
fn like_hours(d: &[u8]) -> bool {
    let time = |t: &[u8]| &t[..2] < b"25".as_slice() && matches!(&t[2..4], b"00" | b"15" | b"30" | b"45");
    d.len() == MIN_DIGITS && time(&d[..4]) && time(&d[4..]) && d[..4] < d[4..]
}

/// Four pairs with one separator throughout, or with a hyphen after the
/// first only (`08-12 34 56`): `09-12 13-15` are opening hours.
fn pairs(number: &str) -> bool {
    let separators: Vec<u8> = number.bytes().filter(|c| !c.is_ascii_digit()).collect();
    matches!(separators[..], [a, b, c] if b == c && (a == b || a == b'-'))
}

/// The word right before the digits, past words like `number is`, where it says
/// that they are a phone. `contact` is none here.
#[derive(Copy, Clone)]
struct PhoneWord<'t> {
    word: &'t str,
    from: usize,
    /// Whether it is one of [`SHORT_ONLY`].
    short_only: bool,
}

impl<'t> PhoneWord<'t> {
    fn before(text: &'t str, start: usize) -> Option<PhoneWord<'t>> {
        // Most digits follow other digits or a sign. That takes no search.
        let blank = |c: char| whitespace(c) || matches!(c, ':' | '#' | '=' | '(' | '.' | '\u{b0}' | '\u{ba}');
        let near = text[..start].trim_end_matches(|c| blank(c) || matches!(c, '\u{a0}' | '\u{202f}'));
        if !near.ends_with(char::is_alphabetic) {
            return None;
        }
        let between = |w: &str| is_one_of(w, &phone_layout::BETWEEN) || is_one_of(w, &BETWEEN);
        let is_label = |w: &str| !w.eq_ignore_ascii_case("contact") && is_one_of(w, default_labels(PiiKind::Phone));
        // Nor does a word of plain letters between blanks.
        let head = near.trim_end_matches(|c: char| c.is_ascii_alphabetic());
        let word = &near[head.len()..];
        let plain = !word.is_empty() && head.chars().next_back().is_none_or(whitespace);
        if plain && !between(word) && !is_label(word) && !is_one_of(word, &SHORT_ONLY) {
            return None;
        }
        let (word, from) = word_right_before(text, start, between)?;
        let is = |w: &str| word.eq_ignore_ascii_case(w);
        let mine = || {
            let next = words_after(&text[from + word.len()..start], 1);
            is("my") && next.first().is_some_and(|w| w.eq_ignore_ascii_case("number"))
        };
        let label = is_label(word);
        let short_only = is_one_of(word, &SHORT_ONLY);
        (label || short_only || mine()).then_some(PhoneWord { word, from, short_only })
    }

    fn is(&self, word: &str) -> bool {
        self.word.eq_ignore_ascii_case(word)
    }
}

/// The digits of one candidate in their text, and what else stands there.
struct Candidate<'t> {
    text: &'t str,
    start: usize,
    end: usize,
    word: PhoneWord<'t>,
    written: Written<'t>,
    taken: &'t Taken,
}

impl Candidate<'_> {
    fn is_phone(&self) -> bool {
        let d = self.written.digits;
        let together = self.written.breaks & !1 == 0;
        let short = d.len() <= MAX_DIGITS;
        let written = match (short, together) {
            (true, _) if self.is_amount() => false,
            (true, true) => {
                d[0] != b'1' && !d.starts_with(b"00") && !like_a_date(d) && !is_one_of(self.word.word, &ENGLISH)
            }
            (true, false) => self.in_a_plan(),
            (false, _) if self.word.short_only => false,
            (false, true) => self.written.can_be_dialled(),
            (false, false) => self.written.no_single_digits() && !self.written.starts_with_date(),
        };
        written
            && !joined(self.text, self.start, self.end)
            && !self.next_to_a_number()
            && !(short && self.is_another_number())
    }

    /// Whether the groups are those of a plan, and no date and no hours.
    fn in_a_plan(&self) -> bool {
        let d = self.written.digits;
        let sizes = || self.written.groups();
        let planned = PLANS.iter().any(|(plan, first)| d[0] >= *first && sizes().eq(plan.iter().copied()));
        let trunk = d[0] == b'0'
            && d[1] != b'0'
            && self.written.no_single_digits()
            && sizes().next().is_some_and(|area| area > 1);
        let number = &self.text[self.start..self.end];
        let hours = || match d[0] {
            b'0' => sizes().eq([2, 2, 2, 2]) || (sizes().eq([4, 4]) && number.contains('-')),
            // `Telefon 2000-2200`.
            b'2' => sizes().eq([4, 4]),
            _ => false,
        };
        (planned || trunk)
            && !((sizes().eq([4, 4]) || sizes().eq([2, 2, 4])) && like_a_date(d))
            && !(hours() && like_hours(d))
            && !(sizes().eq([2, 2, 2, 2]) && !pairs(number))
            && !d.ends_with(b"000000")
    }

    /// Whether the word is one that these digits do not answer: `TFN 865 414
    /// 089` is a tax file number in Australia, `GSM 2100 1900` names radio bands
    /// and `80 gsm 210 297 420` weights of paper. A Swedish number after `Tfn`
    /// starts with 0.
    fn is_another_number(&self) -> bool {
        let d = self.written.digits;
        let round = || {
            let ends = self.written.groups().scan(0, |end, size| {
                *end += size;
                Some(*end)
            });
            ends.map(|end| d[end - 1]).all(|last| last == b'0')
        };
        (self.word.is("tfn") && d[0] != b'0')
            || (self.word.is("gsm") && (round() || self.weighs(self.word.from)))
            || self.is_counted()
    }

    /// Whether two or three digits stand alone before `from`, and are no part
    /// of an address or a phone (`ul. Długa 15 GSM 601 555 012`).
    fn weighs(&self, from: usize) -> bool {
        let head = self.text[..from].trim_end_matches(' ');
        let digits = head.bytes().rev().take_while(u8::is_ascii_digit).count();
        let start = head.len() - digits;
        let alone = !head[..start].trim_end_matches([' ', '-']).ends_with(|c: char| c.is_ascii_digit());
        matches!(digits, 2 | 3) && alone && self.taken.after(start).0 > start
    }

    /// Whether another number follows on the line, with only blanks between.
    /// One that is something else by itself, or a date, does not count.
    fn next_to_a_number(&self) -> bool {
        let rest = self.text[self.end..].trim_start_matches([' ', '\t']);
        let next = self.text.len() - rest.len();
        rest.starts_with(|c: char| c.is_ascii_digit())
            && self.taken.after(next).0 != next
            && !starts_a_date(self.text, next)
    }

    /// Whether a word right after the digits says what they count: `Telefon 2400
    /// 1080 Pixel`, `Telefon 300 400 500 Euro`. One before an amount belongs to
    /// that: `Tlf. 22 55 01 23 kr 50`, `Tel. 601 555 012 EUR 50`.
    fn is_counted(&self) -> bool {
        let blank = [' ', '\u{a0}', '\u{202f}'];
        let Some(rest) = self.text[self.end..].strip_prefix(blank) else { return false };
        words_after(rest, 1).first().is_some_and(|w| {
            let amount = || rest[w.len()..].trim_start_matches('.').trim_start_matches(blank);
            rest.starts_with(w) && is_one_of(w, &UNITS) && !amount().starts_with(|c: char| c.is_ascii_digit())
        })
    }

    /// A full stop and a digit follow, or a comma and up to three digits:
    /// `601 555 012,50`. After more digits the comma parts the cells of a table.
    fn is_amount(&self) -> bool {
        let b = &self.text.as_bytes()[self.end..];
        let digits = b.iter().skip(1).take_while(|c| c.is_ascii_digit()).count();
        matches!((b.first(), digits), (Some(b'.'), 1..) | (Some(b','), 1..=3))
    }
}

/// Adds the phones of eight and nine digits in `text`, and with `extensions`
/// the extensions after them, where no candidate of `hits` stands.
pub(super) fn scan(text: &str, window: &WindowConfig, extensions: bool, hits: &mut Hits) {
    let b = text.as_bytes();
    let taken = hits.taken();
    let mut run = Run::default();
    let mut found = Vec::new();
    let mut i = 0;
    while let Some(next) = b[i..].iter().position(u8::is_ascii_digit) {
        let digit = i + next;
        let (from, to) = taken.after(digit);
        if from <= digit {
            i = to;
            continue;
        }
        // Past this group, unless a phone ends further on.
        i = digit + b[digit..].iter().take_while(|c| c.is_ascii_digit()).count();
        // Too few digits need no word.
        let near = b[digit..from.min(b.len())].iter().take_while(|c| c.is_ascii_digit() || b" -()".contains(c));
        if near.filter(|c| c.is_ascii_digit()).take(MIN_DIGITS).count() < MIN_DIGITS {
            continue;
        }
        // `a12345678`: no number starts here, whatever the word.
        if before(text, digit).is_some_and(letter_or_digit) {
            continue;
        }
        let Some(word) = PhoneWord::before(text, digit) else { continue };
        let mut phone_from = |start: usize| {
            if !on_number_start(text, start) {
                return None;
            }
            run.read(&b[..from.min(b.len())], start);
            // `Tlf. 22 55 01 23 05/12/24`: a date is no part of it.
            let dated = |cut: &&Cut| b.get(cut.end) == Some(&b' ') && starts_a_date(text, cut.end + 1);
            let last = run.cuts.iter().find(dated).map_or(text.len(), |cut| cut.end);
            let phone = run.cuts.iter().rev().find(|cut| {
                let (end, written) = (cut.end, run.written(cut));
                end <= last
                    && (MIN_DIGITS..=LONGEST).contains(&cut.digits)
                    && cut.balanced()
                    // An area code alone stands in parentheses, and first.
                    && !text[start + 1..end].contains('(')
                    && !text[..end].ends_with(')')
                    && on_end(text, end)
                    && Candidate { text, start, end, word, written, taken: &taken }.is_phone()
            });
            phone.map(|cut| (start, cut.end))
        };
        // `Tel. (22) 555 01 23`, `Tlf. (22 55 01 23)`.
        let area = (before(text, digit) == Some('(')).then(|| digit - 1);
        if let Some(phone) = area.and_then(&mut phone_from).or_else(|| phone_from(digit)) {
            found.push(phone);
            i = phone.1;
        }
    }
    if found.is_empty() {
        return;
    }
    let first = hits.len();
    hits.begin_detector(Extractor::Cursor.id(), BUILTIN_VERSION);
    for &(start, end) in &found {
        hits.add_more(start, end, PiiKind::Phone, PiiEvidence::Shape, |s| {
            s.extend(text[start..end].chars().filter(char::is_ascii_digit));
        });
    }
    if extensions {
        hits.begin_detector(Extractor::PhoneExtension.id(), BUILTIN_VERSION);
        for (start, end) in found.iter().filter_map(|&(_, end)| extension_after(text, end)) {
            hits.add_more(start, end, PiiKind::PhoneExtension, PiiEvidence::Shape, |s| s.push_str(&text[start..end]));
        }
    }
    hits.apply_label_policy(first, text, window);
}
