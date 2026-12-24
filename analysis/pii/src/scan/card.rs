//! Payment card numbers: 13 to 19 digits split by single spaces or
//! hyphens, starting with 2 to 6 or with UnionPay's 81, of a length the
//! network behind those first digits issues, passing Luhn.
//! Separator-delimited prefixes are tried longest first, so an expiry date
//! after the number does not hide it. Fifteen digits right after an `IMEI`
//! label are a device, not a card.

use turbo_analysis_layers::{ChecksumAlgorithm, PiiEvidence, PiiKind};

use crate::checksum::luhn;
use crate::hits::Hits;
use crate::text::{on_end, on_number_start};
use crate::window::has_strict_prefix_label;

const MIN_DIGITS: usize = 13;
const MAX_DIGITS: usize = 19;

const IMEI_DIGITS: usize = 15;
const SWITCH: [&[u8]; 4] = [b"4903", b"4905", b"4911", b"4936"];

/// Whether the network behind the first digits issues numbers of this many
/// digits (ISO/IEC 7812 ranges as the networks publish them). Every
/// network passes Luhn, and so does an IMEI, so without the length one
/// fifteen-digit serial number in ten would be a card.
fn issued_length(digits: &[u8]) -> bool {
    let n = digits.len();
    match (digits[0], digits[1]) {
        // Visa, and the ranges of 18 digits the United Kingdom's Switch had.
        (b'4', _) => matches!(n, 13 | 16 | 19) || (n == 18 && SWITCH.iter().any(|s| digits.starts_with(s))),
        // American Express.
        (b'3', b'4' | b'7') => n == IMEI_DIGITS,
        // Diners Club.
        (b'3', b'0' | b'6' | b'8' | b'9') => n >= 14,
        // JCB, Mir and Mastercard's 2-series.
        (b'3' | b'2', _) => n >= 16,
        // Mastercard.
        (b'5', b'1'..=b'5') => n == 16,
        // Maestro, Discover and UnionPay.
        _ => true,
    }
}

pub(crate) fn scan(text: &str, hits: &mut Hits) {
    let b = text.as_bytes();
    let mut digits = [0u8; MAX_DIGITS + 1];
    // Where each group ends in the text, and the digits before it.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let first = b[i];
        if !(matches!(first, b'2'..=b'6') || first == b'8') || !on_number_start(text, i) {
            i += 1;
            continue;
        }
        let mut count = 0;
        groups.clear();
        // The end after the last digit; the first character is one.
        let mut end = i;
        let mut previous_separator = false;
        let mut p = i;
        while p < b.len() && count <= MAX_DIGITS {
            let c = b[p];
            if c.is_ascii_digit() {
                digits[count] = c;
                count += 1;
                end = p + 1;
                previous_separator = false;
            } else if (c == b' ' || c == b'-') && !previous_separator {
                groups.push((end, count));
                previous_separator = true;
            } else {
                break;
            }
            p += 1;
        }
        groups.push((end, count));
        let found = groups.iter().rev().find(|&&(end, n)| {
            (MIN_DIGITS..=MAX_DIGITS).contains(&n)
                && (first != b'8' || digits[1] == b'1')
                && issued_length(&digits[..n])
                && on_end(text, end)
                && luhn::valid(&digits[..n])
                && !(n == IMEI_DIGITS && has_strict_prefix_label(text, i, PiiKind::Imei))
        });
        match found {
            Some(&(end, n)) => {
                hits.add(
                    i,
                    end,
                    PiiKind::Card,
                    PiiEvidence::Checksum { algorithm: ChecksumAlgorithm::Luhn, passed: true },
                    |s| {
                        s.extend(digits[..n].iter().map(|&d| d as char));
                    },
                );
                i = end;
            }
            None => i += 1,
        }
    }
}
