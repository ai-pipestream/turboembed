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

/// Whether the quarter token `tok` at `i` opens a window. A bare `T3` is
/// a quarter only in a Spanish query: elsewhere it names a terminal, a
/// line or a model (`T3 terminal`, `nvidia T4`), as the English and Dutch
/// documents read it, so there it needs its year beside it (`2026 T3`,
/// `2026-T3`, `T3 2026`, `T3-2026`, `T3 de 2026`) or glued to it.
pub(crate) fn quarter_opens(tok: &str, text: &str, starts: &[u32], ends: &[u32], i: usize, spanish: bool) -> bool {
    spanish || !matches!(tok.as_bytes(), [b't' | b'T', _]) || year_beside(text, starts, ends, i)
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
