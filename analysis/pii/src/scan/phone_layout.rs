//! Whether ten or eleven digits written without a `+` are laid out like a
//! telephone number.
//!
//! Digit groups alone do not make a phone: account numbers, parcel
//! numbers, book numbers, hexadecimal hardware addresses and the working of
//! a checksum have ten digits in groups too. So the groups have to be the
//! ones a national numbering plan writes:
//!
//! - North America: an area code, an exchange and four digits, with breaks
//!   only at those three places and after a leading `1`. No area code
//!   starts with 0 or 1, ends in `11` or has a 9 in the middle (reserved
//!   for a longer plan). The exchange is not checked, because Mexican
//!   numbers with a three-digit area code are written the same way and
//!   theirs may start with 1 (`222 123 4567`).
//! - Plans with a trunk `0`: groups of two digits or more after it.
//! - The other plans that write ten or eleven digits, in [`PLANS`] and
//!   [`APART_PLANS`].
//!
//! With a phone label (`tel`, `phone`, `call`, `Telefon`, `móvil`) near it,
//! a number in any groups of two digits or more is taken, and right after
//! one also a number in no groups at all (`Call 2025550143`).

use turbo_analysis::Span;
use turbo_analysis_layers::PiiKind;

use super::persons::is_checked;
use super::reference::is_reference;
use crate::checksum::mod11::uk_nhs;
use crate::window::{
    TenDigits, default_labels, find_any_label, has_kind_label, is_one_of, names_a_person_too, names_ten_digits,
    person_word_in_front, phone_or_nhs, word_in_front, words_after,
};

/// The digits of one candidate and, as bit `n`, whether a separator or a
/// parenthesis stands before digit `n`.
#[derive(Copy, Clone)]
pub(super) struct Written<'a> {
    pub digits: &'a [u8],
    pub breaks: u32,
}

/// Group sizes a plan without a trunk `0` writes, and the test on the
/// digits that goes with them.
type Plan = (&'static [usize], fn(&[u8]) -> bool);

const PLANS: [Plan; 9] = [
    // Italian and Colombian mobiles, whose prefixes may have a 9 in the
    // middle or end in 11: `391 234 5678`, `311 234 5678`.
    (&[3, 3, 4], |d| d[0] == b'3'),
    // Mexico, and Brazilian fixed lines: `55 1234 5678`.
    (&[2, 4, 4], |d| d[0] != b'0'),
    // Brazilian mobiles, whose subscriber number starts with 9.
    (&[2, 5, 4], |d| d[0] != b'0' && d[2] == b'9'),
    (&[2, 1, 4, 4], |d| d[0] != b'0' && d[2] == b'9'),
    // Indian mobiles: `98765 43210`.
    (&[5, 5], |d| d[0] >= b'6'),
    // Chinese mobiles: `138 0013 8000`.
    (&[3, 4, 4], |d| d[0] == b'1' && d[1] >= b'3'),
    // Russia and Turkey: `495 123-45-67`.
    (&[3, 3, 2, 2], |d| d[0] >= b'2'),
    // Russia with its trunk 8.
    (&[1, 3, 3, 2, 2], |d| d[0] == b'8'),
    (&[1, 3, 3, 4], |d| d[0] == b'8'),
];

/// Plans whose groups other numbers have too: the running and total tasks
/// of a load average (`4/6218 159054`), citations, columns of counts. They
/// are taken only where no other number stands next to them.
const APART_PLANS: [Plan; 6] = [
    // Area codes and mobile prefixes with a 9 in the middle, and Athens
    // numbers that start with 211.
    (&[3, 3, 4], |d| nine_in_the_middle(d) || d.starts_with(b"211")),
    // Italian and Colombian mobiles, whose prefixes start with 3
    // (`391 2345678`), and Greek numbers (`694 1234567`).
    (&[3, 7], |d| d[0] == b'3' || greek_mobile(d) || d.starts_with(b"211")),
    // Greek mobiles and lines outside Athens, and Indian mobiles:
    // `2310 123456`, `9876 543210`.
    (&[4, 6], |d| greek_area(d) || d[0] >= b'6'),
    // The same and Australian free and local rate numbers: `1800 123 456`.
    // Three zeros at the end are a rounded count after a year or another
    // number (`In 1800 100 000 people`).
    (&[4, 3, 3], |d| (greek_area(d) || d[0] >= b'6' || australian_service(d)) && !d.ends_with(b"000")),
    (&[2, 2, 2, 2, 2], australian_service),
    // Italian mobiles, `339 12 34 567`; none starts with 30 or 31.
    (&[3, 2, 2, 3], |d| d[0] == b'3' && d[1] >= b'2'),
];

/// `1300` and `1800`, the prefixes with ten digits in schedules 2 and 3 of
/// the Australian Telecommunications Numbering Plan 2025.
fn australian_service(d: &[u8]) -> bool {
    d.starts_with(b"1300") || d.starts_with(b"1800")
}

/// The mobile ranges in the Greek plan (EETT to the ITU, October 2021):
/// 690, 691, 693 to 695 and 697 to 699.
fn greek_mobile(d: &[u8]) -> bool {
    d.starts_with(b"69") && !matches!(d[2], b'2' | b'6')
}

/// A Greek area code of four digits, from 2221 to 2897 in the same plan.
fn greek_area(d: &[u8]) -> bool {
    d[0] == b'2' && matches!(d[1], b'2'..=b'8') && d[2] != b'0'
}

/// Three digits with a 9 in the middle that a plan assigns:
///
/// - Mexico's area codes (ITU, national numbering plans, country code 52),
///   without 891 to 899, which stay out with 990: nothing tells them from
///   a batch or a range number (`899-100-2000`);
/// - Russia's area codes 491 to 496, 498 and 499, Moscow's among them (ITU,
///   country code 7);
/// - Greek mobiles;
/// - Indian mobiles, which have level 9 and parts of 6, 7 and 8 (TRAI
///   recommendations of 29 May 2020, 3.2).
///
/// 999 is assigned too, but the NHS keeps `999 000 0000` to `999 999 9999`
/// for tests.
fn nine_in_the_middle(d: &[u8]) -> bool {
    d[1] == b'9'
        && match d[0] {
            b'4' => matches!(d[2], b'1'..=b'6' | b'8' | b'9'),
            b'5' => matches!(d[2], b'1'..=b'6' | b'9'),
            b'6' => greek_mobile(d) || d[2] == b'6',
            b'7' => true,
            b'9' => matches!(d[2], b'1'..=b'8'),
            _ => false,
        }
}

/// Words between a phone label and a number in no groups.
pub(super) const BETWEEN: [&str; 38] = [
    "number",
    "no",
    "nr",
    "nummer",
    "numero",
    "n\u{fa}mero",
    "num\u{e9}ro",
    "is",
    "ist",
    "est",
    "es",
    "\u{e8}",
    "\u{e9}",
    "me",
    "us",
    "at",
    "on",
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

impl Written<'_> {
    /// The sizes of the digit groups, first to last.
    pub(super) fn groups(&self) -> impl Iterator<Item = usize> + '_ {
        let mut start = 0;
        (1..=self.digits.len())
            .filter(|&at| at == self.digits.len() || self.breaks >> at & 1 == 1)
            .map(move |at| at - std::mem::replace(&mut start, at))
    }

    /// Breaks only after a leading `1`, the area code and the exchange, and
    /// an area code the plan can assign.
    fn north_american(&self) -> bool {
        let trunk = usize::from(self.digits.len() == 11);
        let national = &self.digits[trunk..];
        let allowed = 1 << trunk | 1 << (trunk + 3) | 1 << (trunk + 6);
        (trunk == 0 || self.digits[0] == b'1')
            && (self.breaks & !1) & !allowed == 0
            && matches!(national[0], b'2'..=b'9')
            && national[1] != b'9'
            && national[1..3] != *b"11"
    }

    /// Every group has two digits or more, but for a trunk digit alone in
    /// front.
    pub(super) fn no_single_digits(&self) -> bool {
        self.groups().enumerate().all(|(at, size)| size > 1 || at == 0)
    }

    /// Groups of four and a shorter rest: after more digits, the end of an
    /// IBAN, a card or a parcel number.
    fn in_fours(&self) -> bool {
        self.breaks & 0xffe == 1 << 4 | 1 << 8
    }

    /// `2002-07-31` and more digits.
    fn starts_with_date(&self) -> bool {
        let d = self.digits;
        let two = |at: usize| (d[at] - b'0') * 10 + d[at + 1] - b'0';
        self.breaks & 0x1fe == 1 << 4 | 1 << 6 | 1 << 8
            && matches!(two(0), 19 | 20)
            && matches!(two(4), 1..=12)
            && matches!(two(6), 1..=31)
    }

    pub(super) fn national_plan(&self) -> bool {
        if self.north_american() {
            return true;
        }
        if self.digits[0] == b'0' {
            return self.digits[1] != b'0' && self.no_single_digits();
        }
        self.in_plan(&PLANS)
    }

    fn in_plan(&self, plans: &[Plan]) -> bool {
        plans.iter().any(|(sizes, digits)| self.groups().eq(sizes.iter().copied()) && digits(self.digits))
    }

    /// `(998) 123 4567`: an area code in parentheses. Only a phone is
    /// written this way, so any code that does not start with 0 or 1 is
    /// taken.
    fn area_in_parentheses(&self, text: &str, start: usize) -> bool {
        let b = &text.as_bytes()[start..];
        self.digits.len() == 10
            && self.digits[0] >= b'2'
            && b[0] == b'('
            && b.get(4) == Some(&b')')
            && matches!(self.breaks & !1, 0x48 | 0x08)
    }

    /// Digits in no groups that a phone label right before them names, and
    /// that a plan can have dialled: not a Unix time or a date with an hour.
    fn compact_phone(&self, text: &str, start: usize, end: usize) -> bool {
        let d = self.digits;
        let two = |at: usize| (d[at] - b'0') * 10 + d[at + 1] - b'0';
        let date = two(0) == 20 && matches!(two(4), 1..=12) && matches!(two(6), 1..=31);
        let dialled = match (d.len(), d[0]) {
            (_, b'0') => d[1] != b'0',
            (10, b'1') => australian_service(d),
            (10, _) => !date,
            // North America with its 1, and Chinese mobiles.
            (11, b'1') => self.north_american() || d[1] >= b'3',
            (11, b'8') => true,
            _ => false,
        };
        dialled && !joined(text, start, end) && labelled_in_front(text, start, &[])
    }

    /// A label right before the number names another number of this many
    /// digits, in these groups: `NHS 943 476 5918` is a mistyped NHS
    /// number, while `NHS 0300 123 4567` is a telephone line.
    /// One that passes the NHS check needs `NHS` only in its sentence.
    fn labelled_as_other(&self, text: &str, start: usize, end: usize) -> bool {
        const NHS: u32 = 1 << 3 | 1 << 6;
        const STEUER_ID: u32 = 1 << 2 | 1 << 5 | 1 << 8;
        /// The birth date and the rest of a Nordic or Czech number.
        const BIRTH_DATE: u32 = 1 << 6;
        let labelled = |kind| {
            default_labels(kind).iter().any(|label| find_any_label(text, start, &[label.as_bytes()], true).is_some())
        };
        match (self.digits.len(), self.breaks & !1) {
            (10, NHS) => {
                labelled(PiiKind::UkNhs)
                    || (self.digits.try_into().is_ok_and(uk_nhs)
                        && phone_or_nhs(text, start, end) == Some(TenDigits::Nhs))
            }
            (11, STEUER_ID) => labelled(PiiKind::DeSteuerId),
            // Right after the word a wrong date is a mistyped one.
            (10 | 11, BIRTH_DATE) => {
                person_word_in_front(text, start, self.digits.len(), &BETWEEN)
                    || names_a_person_too(text, start, end)
                    || is_checked(text, start, end)
            }
            _ => false,
        }
    }

    /// Whether the candidate over `start..end` of `text` is a domestic
    /// telephone number.
    pub(super) fn is_phone(&self, text: &str, start: usize, end: usize) -> bool {
        if self.breaks & !1 == 0 {
            return self.compact_phone(text, start, end);
        }
        if joined(text, start, end) || self.labelled_as_other(text, start, end) {
            return false;
        }
        let follows_digits = follows_digits(text, start);
        let laid_out = (self.national_plan() && !(follows_digits && self.in_fours()))
            || self.area_in_parentheses(text, start)
            || (self.in_plan(&APART_PLANS) && apart(text, start, end))
            || (self.no_single_digits()
                && !self.starts_with_date()
                && !follows_digits
                && has_kind_label(text, Span::new(start as u32, end as u32), PiiKind::Phone));
        laid_out && !is_reference(text, start, end)
    }
}

/// Whether the ten digits over `start..end`, grouped 3-3-4 or not at all,
/// are a phone and no NHS number: the text calls them a phone, and the
/// phone scan takes them.
pub(super) fn is_phone_not_nhs(text: &str, start: usize, end: usize) -> bool {
    let b = text.as_bytes();
    let digits: Vec<u8> = b[start..end].iter().copied().filter(u8::is_ascii_digit).collect();
    if end - start == digits.len() {
        let northern = |(word, _): (&str, usize)| !word.eq_ignore_ascii_case("my") && !names_ten_digits(word);
        return Written { digits: &digits, breaks: 0 }.compact_phone(text, start, end)
            && !word_in_front(text, start, &BETWEEN).is_some_and(northern);
    }
    !follows_digits(text, start)
        && phone_or_nhs(text, start, end) == Some(TenDigits::Phone)
        && Written { digits: &digits, breaks: 1 << 3 | 1 << 6 }.is_phone(text, start, end)
}

/// Whether the last word before `start`, past words like `number is`, is a
/// phone label of one word or `my number`. `contact` is none here: it names
/// a record as often (`Contact 2025550143`).
/// Neither is a word in `except`.
pub(super) fn labelled_in_front(text: &str, start: usize, except: &[&str]) -> bool {
    let Some((word, from)) = word_in_front(text, start, &BETWEEN) else { return false };
    let mine = || {
        word.eq_ignore_ascii_case("my")
            && words_after(&text[from + word.len()..], 1).first().is_some_and(|w| w.eq_ignore_ascii_case("number"))
    };
    !is_one_of(word, except)
        && ((!word.eq_ignore_ascii_case("contact") && is_one_of(word, default_labels(PiiKind::Phone))) || mine())
}

/// No other number stands next to `start..end`, on the same line and with
/// only blanks between, and none before a slash (`2/6218 159054`).
pub(super) fn apart(text: &str, start: usize, end: usize) -> bool {
    let blank = [' ', '\t'];
    let digit = |c: char| c.is_ascii_digit();
    let before = text[..start].trim_end_matches(blank);
    let before = before.strip_suffix('/').unwrap_or(before);
    !before.ends_with(digit) && !text[end..].trim_start_matches(blank).starts_with(digit)
}

/// A space and a digit stand before `start`, so the candidate may be the
/// rest of a longer number.
fn follows_digits(text: &str, start: usize) -> bool {
    matches!(text.as_bytes()[..start], [.., b'0'..=b'9', b' '])
}

/// A hyphen joins the candidate to a token with a digit in it, before or
/// after: it is a piece of a longer identifier (`02-00-5E-10-00-00-00-FF`).
pub(super) fn joined(text: &str, start: usize, end: usize) -> bool {
    let b = text.as_bytes();
    let token = |c: &&u8| c.is_ascii_alphanumeric();
    let digit = |c: &u8| c.is_ascii_digit();
    (b[..start].last() == Some(&b'-') && b[..start - 1].iter().rev().take_while(token).any(digit))
        || (b.get(end) == Some(&b'-') && b[end + 1..].iter().take_while(token).any(digit))
}
