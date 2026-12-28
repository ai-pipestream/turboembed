//! The two letter classes of GPT-OSS's Split pattern, which cuts words
//! where the case changes: `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and
//! `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`, as the regex engine upstream's
//! tokenizers split with reads them. The workspace's Unicode is newer
//! than that engine's, so each class is the workspace's general category
//! corrected by a table of the scalars where the two disagree
//! (cased_differences.rs, written by classes::tests::write_classes).

use turbo_unicode::GeneralCategory::{Ll, Lm, Lo, Lt, Lu};
use turbo_unicode::category::general_category;

use super::cased_differences::{LOWER, UPPER};

/// Whether `c` is in `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: a letter that is
/// not lowercase, or a mark.
pub fn is_upper_cased(c: char) -> bool {
    corrected(&UPPER, c, current_upper(c))
}

/// Whether `c` is in `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: a letter that is not
/// uppercase or titlecase, or a mark.
pub fn is_lower_cased(c: char) -> bool {
    corrected(&LOWER, c, current_lower(c))
}

pub(super) fn current_upper(c: char) -> bool {
    let g = general_category(c);
    matches!(g, Lu | Lt | Lm | Lo) || g.is_mark()
}

pub(super) fn current_lower(c: char) -> bool {
    let g = general_category(c);
    matches!(g, Ll | Lm | Lo) || g.is_mark()
}

/// Upstream's answer for `c`: the table's where it lists `c`, else the
/// workspace's.
fn corrected(table: &[(u32, u32, bool)], c: char, current: bool) -> bool {
    let u = c as u32;
    match table.binary_search_by(|&(a, b, _)| {
        if b < u {
            std::cmp::Ordering::Less
        } else if a > u {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => table[i].2,
        Err(_) => current,
    }
}
