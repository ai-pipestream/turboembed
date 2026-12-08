//! Default lowercase as in CPython 3.12's str.lower (Unicode 15.0).
//! Reference: CPython v3.12.13, `lower_ucs4` and `handle_capital_sigma`
//! in `Objects/unicodeobject.c`.
//! Reuse the crate's pinned UnicodeData and DerivedCoreProperties tables.
//! The GLiNER2 tests fingerprint the mapping and sigma contexts against
//! CPython for every scalar so an update of those tables cannot drift silently.

use std::borrow::Cow;

use super::is_word_or_mark;
use crate::{casemap, category::general_category, props};

/// Letters and marks added since 15.0 have neither a mapping nor a role
/// in final-sigma context in CPython 3.12.
fn newer_letter_or_mark(c: char) -> bool {
    if is_word_or_mark(c) {
        return false;
    }
    let category = general_category(c);
    category.is_letter() || category.is_mark()
}

fn simple_lower(c: char) -> char {
    let lower = casemap::lower(c);
    if lower != c && !c.is_ascii() && newer_letter_or_mark(c) { c } else { lower }
}

/// Casedness of the nearest significant neighbor. Case_Ignorable takes
/// precedence when a character has both properties (for example U+0345).
fn sigma_neighbor(c: char) -> Option<bool> {
    match c {
        // U+0295 (pharyngeal voiced fricative) was Ll, and U+1171E (Ahom medial ra) was Mn in Unicode 15.
        '\u{295}' => Some(true),
        '\u{1171e}' => None,
        // These two modifier symbols were unassigned in Unicode 15.
        '\u{10ec9}' | '\u{10eca}' => Some(false),
        _ if newer_letter_or_mark(c) => Some(false),
        _ if props::case_ignorable(c) => None,
        _ => Some(props::cased(c)),
    }
}

/// CPython's full default lowercase, borrowing unchanged words.
pub fn lowercase(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        return if text.bytes().any(|b| b.is_ascii_uppercase()) {
            Cow::Owned(text.to_ascii_lowercase())
        } else {
            Cow::Borrowed(text)
        };
    }
    let Some((first, _)) = text.char_indices().find(|&(_, c)| simple_lower(c) != c) else {
        return Cow::Borrowed(text);
    };
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..first]);
    for (offset, c) in text[first..].char_indices() {
        match c {
            // The only unconditional lowercase expansion in SpecialCasing-15.0.0.
            'İ' => out.push_str("i\u{307}"),
            'Σ' => {
                // Inspect the original word in both directions. Sigma itself is
                // significant, so each intervening ignorable run is scanned at most twice.
                let at = first + offset;
                let before = text[..at].chars().rev().find_map(sigma_neighbor);
                let after = text[at + c.len_utf8()..].chars().find_map(sigma_neighbor);
                out.push(if before == Some(true) && after != Some(true) { 'ς' } else { 'σ' });
            }
            _ => out.push(simple_lower(c)),
        }
    }
    Cow::Owned(out)
}
