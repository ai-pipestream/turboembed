//! A spelled count of several words before a Spanish duration unit
//! (`dos mil horas`, `ciento veinte y cinco días`): where its run of
//! cardinal words starts, so the query window holds the whole count.

use super::token_at;
use crate::lang_model::{es_whitespace_join, is_es_cardinal_token, with_lowercase};

/// Walk back from `from` over spelled cardinal words joined by nothing
/// but whitespace, keeping `y` only between number words, and return the
/// start of the run (`from` when the token before it is no cardinal word).
/// Bound the look-back: a duration's i32 thousandths fit two million and
/// two smaller groups at most.
pub(super) fn cardinal_run_start(text: &str, starts: &[u32], ends: &[u32], from: usize) -> usize {
    let token = |i| token_at(text, starts, ends, i);
    let mut start = from;
    while start > 0 && from - start < 14 {
        let prev = start - 1;
        let y = usize::from(start < from && prev > 0 && token(prev).eq_ignore_ascii_case("y"));
        let prev = prev - y;
        if !is_es_cardinal_token(text, starts, ends, prev)
            || !(prev..start).all(|i| es_whitespace_join(text, starts, ends, i))
        {
            break;
        }
        start = prev;
    }
    start
}

/// A spelled count takes one position before a Spanish duration unit,
/// leaving the usual room for `hace`, `más de` or `no menos de`. The
/// grammar checks the words' order and value; `y` stays only between them.
/// Outside Spanish the window starts at the unit itself.
pub(crate) fn duration_count_start(spanish: bool, text: &str, starts: &[u32], ends: &[u32], unit: usize) -> usize {
    if !spanish || unit < 2 || !with_lowercase(token_at(text, starts, ends, unit), crate::extract::is_unit) {
        return unit;
    }
    let start = cardinal_run_start(text, starts, ends, unit);
    // Single words keep the usual window checks: `a las quince horas`
    // is no duration, and `mil` in `el día de mil horas` is context only.
    if unit - start >= 2 { start } else { unit }
}
