//! Phone numbers: `+` and digits that split into an assigned calling code
//! and a national length used under it, or 10 or 11 digits with a space,
//! hyphen or parenthesis between digits, laid out as a national plan
//! writes them, or the same digits together right after a phone label
//! ([`super::phone_layout`]). Eight and nine digits need such a label too
//! ([`super::phone_short`]). Separator-delimited prefixes are
//! tried longest first. The trunk zero that British and German numbers
//! show in parentheses, `+44 (0)20 7946 0123`, belongs to the mention but
//! is not dialled after a calling code, so it is left out of the digits.

use turbo_analysis_layers::{PiiEvidence, PiiKind};

use super::phone_layout::Written;
use super::phone_short;
use crate::hits::Hits;
use crate::tables::phone_lengths::plausible_international;
use crate::text::{on_end, on_number_start};

const MAX_DIGITS: usize = 15;
const DOMESTIC_MIN: usize = 10;
const DOMESTIC_MAX: usize = 11;

/// One place the candidate may be cut: its end, the digits before it, and
/// the parentheses opened and closed.
#[derive(Copy, Clone)]
struct Cut {
    end: usize,
    digits: usize,
    open: u8,
    close: u8,
}

/// `(0)` at `p` after `code`, a calling code. Italian numbers keep their
/// zero after `+39`, so there it counts as a digit.
fn trunk_zero(b: &[u8], p: usize, code: &[u8]) -> bool {
    b[p..].starts_with(b"(0)") && (1..=3).contains(&code.len()) && code != b"39"
}

pub(crate) fn scan(text: &str, hits: &mut Hits) {
    let b = text.as_bytes();
    let mut last_end = usize::MAX;
    let mut digits = [0u8; MAX_DIGITS + 1];
    let mut cuts: Vec<Cut> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let plus = c == b'+';
        // Adjacent phones may start at the end of the one before.
        if (!plus && !c.is_ascii_digit() && c != b'(')
            || (i != last_end && !on_number_start(text, i))
            || (i > 0 && b[i - 1] == b'+')
        {
            i += 1;
            continue;
        }
        let mut count = 0;
        let mut end = i;
        let (mut open, mut close) = (0u8, 0u8);
        // Bit `n`: a separator or a parenthesis stands before digit `n`.
        let mut breaks = 0u32;
        let mut previous_separator = false;
        cuts.clear();
        let mut p = if plus { i + 1 } else { i };
        while p < b.len() && count <= MAX_DIGITS {
            let ch = b[p];
            if ch.is_ascii_digit() {
                if count > 0 && p > i && !b[p - 1].is_ascii_digit() {
                    breaks |= 1 << count;
                }
                digits[count] = ch;
                count += 1;
                end = p + 1;
                previous_separator = false;
            } else if (ch == b' ' || ch == b'-') && !previous_separator {
                cuts.push(Cut { end, digits: count, open, close });
                previous_separator = true;
            } else if plus && trunk_zero(b, p, &digits[..count]) {
                p += 2;
                previous_separator = false;
            } else if ch == b'(' && open == 0 {
                open += 1;
                previous_separator = false;
            } else if ch == b')' && close == 0 && open == 1 {
                close += 1;
                end = p + 1;
                previous_separator = false;
            } else {
                break;
            }
            p += 1;
        }
        cuts.push(Cut { end, digits: count, open, close });
        let found = cuts.iter().rev().find(|cut| {
            if cut.digits == 0 || cut.open != cut.close {
                return false;
            }
            let run = &digits[..cut.digits];
            let length_ok = if plus {
                cut.digits <= MAX_DIGITS && plausible_international(run)
            } else {
                let breaks = breaks & ((1 << cut.digits) - 1);
                let written = Written { digits: run, breaks };
                match cut.digits {
                    DOMESTIC_MIN..=DOMESTIC_MAX => written.is_phone(text, i, cut.end),
                    _ => phone_short::is_phone(&written, text, i, cut.end),
                }
            };
            length_ok
                && on_end(text, cut.end)
                && !(cut.end + 1 < b.len() && b[cut.end] == b'.' && b[cut.end + 1].is_ascii_digit())
        });
        match found {
            Some(&cut) => {
                hits.add(i, cut.end, PiiKind::Phone, PiiEvidence::Shape, |s| {
                    if plus {
                        s.push('+');
                    }
                    s.extend(digits[..cut.digits].iter().map(|&d| d as char));
                });
                last_end = cut.end;
                i = cut.end;
            }
            None => i += 1,
        }
    }
}
