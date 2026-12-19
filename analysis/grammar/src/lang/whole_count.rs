//! Whether a numeral of digits is a whole count, as a profile reads it:
//! the count before `and a half` in `1,200 dollars and a half`.

use crate::dec::Dec;
use crate::engine::{NumeralStyle, Reading};

/// The whole count a numeral writes in digits, plain (`1200`) or grouped
/// by one mark: in threes (`1,200`, `1.200`, `1 200` with any grouping
/// space, `1,000,000`) or, with commas, the Indian way (`12,34,567`).
/// `None` for any other numeral (`1.5`, `1,20`, `1,200.5`). The mark may
/// still be the profile's decimal mark: [`whole_count`] asks the profile.
pub(super) fn digit_count(raw: &str) -> Option<Dec> {
    let mark = raw.chars().find(|c| !c.is_ascii_digit());
    let groups: Vec<&str> = mark.map_or_else(|| vec![raw], |m| raw.split(m).collect());
    let (last, lead) = groups.split_last()?;
    let (first, middle) = lead.split_first().unwrap_or((last, &[]));
    let threes = first.len() <= 3 && middle.iter().all(|g| g.len() == 3);
    let indian = mark == Some(',') && first.len() <= 2 && middle.iter().all(|g| g.len() == 2);
    let grouped = lead.is_empty() || last.len() == 3 && (threes || indian);
    if !grouped || groups.iter().any(|g| g.is_empty() || !g.bytes().all(|b| b.is_ascii_digit())) {
        return None;
    }
    groups
        .iter()
        .flat_map(|g| g.bytes())
        .try_fold(Dec::ZERO, |n, b| n.checked_mul(Dec::from_i64(10))?.checked_add(Dec::from_i64(i64::from(b - b'0'))))
}

/// Whether the numeral `raw`, which the grammar read as `value`, is the
/// whole count `value` with its mark grouping digits as `style` reads it:
/// `1,200` read as 1200 in English, `1.200` in Spanish. `1.200` read as
/// 1.2 in English is a fraction. So is a zero whose mark is a decimal
/// mark (`0.000` in English, `0,000` in Spanish and Dutch), which its
/// value cannot tell from a grouped zero (`0,000` in English): the
/// profile reads the numeral again with its last digit set to 1, which
/// decides no mark, and the count is whole when that reading keeps every
/// digit.
pub(super) fn whole_count(raw: &str, value: Dec, style: NumeralStyle) -> bool {
    if digit_count(raw) != Some(value) {
        return false;
    }
    let Some(stem) = raw.strip_suffix(|c: char| c.is_ascii_digit()) else { return false };
    let probe = format!("{stem}1");
    let mut buf = Vec::new();
    matches!(style.read(&probe, 0, &mut buf), Reading::One { end, value: read } if end == probe.len() && Some(read) == digit_count(&probe))
}

#[cfg(test)]
mod tests {
    use super::super::unit_pack::tests::{one, read};
    use super::*;
    use crate::engine::Grammar;
    use crate::{DUTCH_UNITS, ENGLISH_UNITS, SPANISH_UNITS};

    #[test]
    fn a_grouped_numeral_counts_its_digits_only_when_grouped_in_threes() {
        let n = |v: i64| Some(Dec::from_i64(v));
        assert_eq!(digit_count("1200"), n(1200));
        assert_eq!(digit_count("1,200"), n(1200));
        assert_eq!(digit_count("1.200"), n(1200));
        assert_eq!(digit_count("1,000,000"), n(1_000_000));
        // Any one grouping mark, a grouping space too, and Indian groups.
        for raw in ["1 200", "1\u{a0}200", "1\u{202f}200", "1\u{2009}200"] {
            assert_eq!(digit_count(raw), n(1200), "{raw:?}");
        }
        assert_eq!(digit_count("12,34,567"), n(1_234_567));
        assert_eq!(digit_count("1,23,456"), n(123_456));
        for raw in ["12.34.567", "1 20", "1 200,5", "123,45,678", "1\u{a0}200 000"] {
            assert_eq!(digit_count(raw), None, "{raw:?}");
        }
        for raw in ["1,20", "1.5", "1,200.5", "1.200,5", "1234,567", ",200", "1,,200", "1,200,"] {
            assert_eq!(digit_count(raw), None, "{raw}");
        }
    }

    /// The money rule reads no half after a zero whose mark is a decimal
    /// mark in its profile.
    #[test]
    fn money_and_half_reads_no_half_after_a_decimal_zero() {
        assert_eq!(read(&ENGLISH_UNITS, "0.000 dollars and a half"), one("0.000 dollars", 0.0));
        assert_eq!(read(&ENGLISH_UNITS, "00.000 dollars and a half"), one("00.000 dollars", 0.0));
        assert_eq!(read(&SPANISH_UNITS, "0,000 euros y medio"), one("0,000 euros", 0.0));
        assert_eq!(read(&SPANISH_UNITS, "0.000 euros y medio"), one("0.000 euros", 0.0));
        assert_eq!(read(&DUTCH_UNITS, "0,000 euro en een half"), one("0,000 euro", 0.0));
        // A mark that groups, and a plain zero, keep the half.
        assert_eq!(read(&ENGLISH_UNITS, "0,000 dollars and a half"), one("0,000 dollars and a half", 0.5));
        assert_eq!(read(&ENGLISH_UNITS, "0 dollars and a half"), one("0 dollars and a half", 0.5));
        assert_eq!(read(&SPANISH_UNITS, "0 euros y medio"), one("0 euros y medio", 0.5));
    }

    /// A zero is whole only where its mark groups digits in the profile.
    #[test]
    fn a_count_is_whole_where_the_profile_groups_its_mark() {
        let (en, es, nl) = (ENGLISH_UNITS.style(), SPANISH_UNITS.style(), DUTCH_UNITS.style());
        let whole = |raw: &str, v: i64, style| whole_count(raw, Dec::from_i64(v), style);
        let en_whole = [("5", 5), ("0", 0), ("1,200", 1200), ("1 200", 1200), ("0,000", 0), ("0.000.000", 0)];
        for (raw, v) in en_whole {
            assert!(whole(raw, v, en), "en {raw}");
        }
        for (raw, v) in [("5", 5), ("0", 0), ("1.200", 1200), ("1 200", 1200), ("0.000.000", 0)] {
            assert!(whole(raw, v, es), "es {raw}");
            assert!(whole(raw, v, nl), "nl {raw}");
        }
        for raw in ["0.000", "00.000"] {
            assert!(!whole(raw, 0, en), "en {raw}");
        }
        assert!(!whole("1.200", 1200, en));
        for raw in ["0.000", "00.000", "0,000"] {
            assert!(!whole(raw, 0, es), "es {raw}");
            assert!(!whole(raw, 0, nl), "nl {raw}");
        }
        assert!(!whole("1,200", 1200, es));
        // The value read must be the count: `1.200` read as 1.2.
        assert!(!whole("1.200", 1, en));
    }
}
