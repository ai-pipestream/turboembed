//! Quarter tokens that open a query window: `Q3`, `T3`, `2026T3`.

use super::token_at;

/// A quarter written as one token, `T3` (trimestre) or `Q3`, which the
/// Spanish grammar reads with a year before or after it (`2026-T3`, `T3
/// de 2026`, `Q3 2026`), or glued after its year (`2026T3`).
#[inline]
pub(crate) fn quarter_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    let quarter = if b.len() == 6 && b[..4].iter().all(u8::is_ascii_digit) { &b[4..] } else { b };
    matches!(quarter, [b't' | b'T' | b'q' | b'Q', b'1'..=b'4'])
}

/// Whether a mention is a bare `T1` to `T4` with no year on its line: a
/// quarter only in a Spanish-default query. Elsewhere such a mention is
/// dropped, even when a year on another line opened the window (`2026`,
/// a line break, `T3`, or `>= T3`, a line break, `2026`), as the English
/// and Dutch documents read no quarter there.
pub(crate) fn lone_t_quarter(mention: &str) -> bool {
    let bare =
        |t: &str| matches!(t.trim_matches(|c: char| !c.is_alphanumeric()).as_bytes(), [b't' | b'T', b'1'..=b'4']);
    let mut words = mention.split(char::is_whitespace).filter(|w| w.contains(char::is_alphanumeric));
    let head = words.next().unwrap_or_default();
    let tail = words.next_back().unwrap_or(head);
    bare(mention)
        || ((bare(head) || bare(tail)) && mention.chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32)))
}

/// Whether the quarter token `tok` at `i` opens a Spanish window. A `Q`
/// quarter opens one only beside a Spanish word that ties it to its year
/// or to another quarter (`Q3 de 2026`, `del Q1 al Q3`, `entre Q1 y Q3`):
/// the English reader, which every query runs, reads it alone, beside its
/// year and glued to it (`Q3`, `Q3 2026`, `2026-Q3`, `2026Q3`) as the
/// Spanish one would. A bare `T3` is a quarter only in a Spanish query:
/// elsewhere it names a terminal, a line or a model (`T3 terminal`,
/// `nvidia T4`), as the English and Dutch documents read it, so there it
/// needs its year beside it (`2026 T3`, `2026-T3`, `T3 2026`, `T3-2026`,
/// `T3 de 2026`) or glued to it.
pub(crate) fn quarter_opens(tok: &str, text: &str, starts: &[u32], ends: &[u32], i: usize, spanish: bool) -> bool {
    match tok.as_bytes() {
        [.., b'q' | b'Q', _] => tok.len() == 2 && spanish_tie(text, starts, ends, i),
        [b't' | b'T', _] => spanish || year_beside(text, starts, ends, i),
        _ => true,
    }
}

/// Spanish words that tie a quarter to the word before it (`del Q1`,
/// `al Q3`, `y Q3`) and to the word after it (`Q3 de 2026`, `Q1 al Q3`).
const TIES_BEFORE: &[&str] = &["de", "del", "el", "al", "a", "y", "en", "entre", "desde", "hasta"];
const TIES_AFTER: &[&str] = &["de", "del", "al", "a", "y", "hasta"];

fn spanish_tie(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let tied = |k: usize, ties: &[&str]| {
        let word = token_at(text, starts, ends, k);
        ties.iter().any(|tie| word.eq_ignore_ascii_case(tie))
    };
    (i >= 1 && tied(i - 1, TIES_BEFORE)) || (i + 1 < starts.len() && tied(i + 1, TIES_AFTER))
}

fn year_beside(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let n = starts.len();
    let year = |k: usize| {
        let t = token_at(text, starts, ends, k);
        t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit())
    };
    let joins = |k: usize| matches!(token_at(text, starts, ends, k), "-" | "de" | "De" | "DE");
    (i >= 1 && year(i - 1))
        || (i >= 2 && token_at(text, starts, ends, i - 1) == "-" && year(i - 2))
        || (i + 1 < n && year(i + 1))
        || (i + 2 < n && joins(i + 1) && year(i + 2))
}
