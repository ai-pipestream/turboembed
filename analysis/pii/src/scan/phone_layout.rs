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
//! - The other plans that write ten or eleven digits, in [`PLANS`].
//!
//! With a phone label (`tel`, `phone`, `call`, `Telefon`, `móvil`) near it,
//! a number in any groups of two digits or more is taken.

use turbo_analysis::Span;
use turbo_analysis_layers::PiiKind;

use super::reference::is_reference;
use crate::checksum::mod11::uk_nhs;
use crate::window::{TenDigits, default_labels, find_any_label, has_kind_label, phone_or_nhs};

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

impl Written<'_> {
    /// The sizes of the digit groups, first to last.
    fn groups(&self) -> impl Iterator<Item = usize> + '_ {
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
    fn no_single_digits(&self) -> bool {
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
        PLANS.iter().any(|(sizes, digits)| self.groups().eq(sizes.iter().copied()) && digits(self.digits))
    }

    /// A label right before the number names another number of this many
    /// digits, in these groups: `NHS 943 476 5918` is a mistyped NHS
    /// number, while `NHS 0300 123 4567` is a telephone line.
    /// One that passes the NHS check needs `NHS` only in its sentence.
    fn labelled_as_other(&self, text: &str, start: usize, end: usize) -> bool {
        const NHS: u32 = 1 << 3 | 1 << 6;
        const STEUER_ID: u32 = 1 << 2 | 1 << 5 | 1 << 8;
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
            _ => false,
        }
    }

    /// Whether the candidate over `start..end` of `text` is a domestic
    /// telephone number.
    pub(super) fn is_phone(&self, text: &str, start: usize, end: usize) -> bool {
        if joined(text, start, end) || self.labelled_as_other(text, start, end) {
            return false;
        }
        let follows_digits = follows_digits(text, start);
        let laid_out = (self.national_plan() && !(follows_digits && self.in_fours()))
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
    end - start > digits.len()
        && !follows_digits(text, start)
        && phone_or_nhs(text, start, end) == Some(TenDigits::Phone)
        && Written { digits: &digits, breaks: 1 << 3 | 1 << 6 }.is_phone(text, start, end)
}

/// A space and a digit stand before `start`, so the candidate may be the
/// rest of a longer number.
fn follows_digits(text: &str, start: usize) -> bool {
    matches!(text.as_bytes()[..start], [.., b'0'..=b'9', b' '])
}

/// A hyphen joins the candidate to a token with a digit in it, before or
/// after: it is a piece of a longer identifier (`02-00-5E-10-00-00-00-FF`).
fn joined(text: &str, start: usize, end: usize) -> bool {
    let b = text.as_bytes();
    let token = |c: &&u8| c.is_ascii_alphanumeric();
    let digit = |c: &u8| c.is_ascii_digit();
    (b[..start].last() == Some(&b'-') && b[..start - 1].iter().rev().take_while(token).any(digit))
        || (b.get(end) == Some(&b'-') && b[end + 1..].iter().take_while(token).any(digit))
}
