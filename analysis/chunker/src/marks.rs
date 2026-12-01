//! Punctuation tokens in any script: a comma, a semicolon, a colon, or
//! a token of punctuation alone, as the ASCII marks are and as the other
//! scripts' marks are too.

use turbo_unicode::category::{GeneralCategory, general_category};

/// Every character of `s` is punctuation: ASCII punctuation (which
/// counts `$`, `+` and the other ASCII symbols) or a Unicode P category.
#[inline]
pub(crate) fn is_punctuation(s: &str) -> bool {
    s.chars().all(|c| if c.is_ascii() { c.is_ascii_punctuation() } else { wide_punctuation(c) })
}

/// A character outside ASCII in a Unicode P category. Kept out of line
/// so the category table does not slow the ASCII test above.
#[cold]
#[inline(never)]
fn wide_punctuation(c: char) -> bool {
    general_category(c).is_punctuation()
}

/// Whether `s` may be one of the marks below: at most four bytes, and
/// either one of the ASCII marks' first bytes or not ASCII. A word of
/// ASCII letters or digits is turned away on its first byte.
#[inline]
pub(crate) fn may_be_mark(s: &str) -> bool {
    s.len() <= 4 && matches!(s.as_bytes().first(), Some(b',' | b';' | b':' | b'-' | 0x80..))
}

/// A comma of any script: ASCII, Armenian, Arabic, N'Ko, Ethiopic,
/// Myanmar, Mongolian, ideographic, Lisu, Vai, Bamum, Newa, Medefaidrin,
/// SignWriting, and the reversed, small, vertical, fullwidth and
/// halfwidth forms.
pub(crate) fn is_comma(s: &str) -> bool {
    if s.as_bytes().first().is_none_or(u8::is_ascii) {
        return s == ",";
    }
    matches!(
        s,
        "\u{055D}"
            | "\u{060C}"
            | "\u{07F8}"
            | "\u{1363}"
            | "\u{104A}"
            | "\u{1802}"
            | "\u{1808}"
            | "\u{2E41}"
            | "\u{3001}"
            | "\u{A4FE}"
            | "\u{A60D}"
            | "\u{A6F5}"
            | "\u{FE10}"
            | "\u{FE11}"
            | "\u{FE50}"
            | "\u{FE51}"
            | "\u{FF0C}"
            | "\u{FF64}"
            | "\u{1144D}"
            | "\u{16E97}"
            | "\u{1DA87}"
    )
}

/// A semicolon of any script: ASCII, the Greek question mark (which is
/// canonically `;`), the Greek ano teleia, Arabic, Ethiopic, Bamum,
/// SignWriting, and the reversed, turned, vertical, small and fullwidth
/// forms.
pub(crate) fn is_semicolon(s: &str) -> bool {
    if s.as_bytes().first().is_none_or(u8::is_ascii) {
        return s == ";";
    }
    matches!(
        s,
        "\u{037E}"
            | "\u{0387}"
            | "\u{061B}"
            | "\u{1364}"
            | "\u{204F}"
            | "\u{2E35}"
            | "\u{A6F6}"
            | "\u{FE14}"
            | "\u{FE54}"
            | "\u{FF1B}"
            | "\u{1DA89}"
    )
}

/// A colon of any script: ASCII, Ethiopic, Mongolian, Bamum,
/// SignWriting, and the vertical, small and fullwidth forms.
pub(crate) fn is_colon(s: &str) -> bool {
    matches!(s, ":" | "\u{1365}" | "\u{1804}" | "\u{A6F4}" | "\u{FE13}" | "\u{FE55}" | "\u{FF1A}" | "\u{1DA8A}")
}

/// A dash between clauses: `--`, the typewriter form of the em dash, the
/// em dash, the en dash, the horizontal bar, and the vertical and small
/// em and en dash forms.
pub(crate) fn is_clause_dash(s: &str) -> bool {
    matches!(s, "--" | "\u{2013}" | "\u{2014}" | "\u{2015}" | "\u{FE31}" | "\u{FE32}" | "\u{FE58}")
}

/// An en dash standing alone between two numbers, as in `10 \u{2013} 20`,
/// `$10 \u{2013} $20` or `10% \u{2013} 20%`: a range, not a dash between
/// clauses. A currency sign or a sign before the second number, and a
/// percent or currency sign after the first, are part of the numbers.
pub(crate) fn is_number_range_dash(before: Option<&str>, dash: Option<&str>, after: Option<&str>) -> bool {
    let affix = |c: char| matches!(c, '%' | '\u{2030}') || general_category(c) == GeneralCategory::Sc;
    let sign = |c: char| matches!(c, '+' | '-' | '\u{2212}') || general_category(c) == GeneralCategory::Sc;
    matches!(dash, Some("\u{2013}" | "\u{FE32}"))
        && before.and_then(|b| b.trim_end_matches(affix).chars().next_back()).is_some_and(char::is_numeric)
        && after.and_then(|a| a.trim_start_matches(sign).chars().next()).is_some_and(char::is_numeric)
}
