//! The reach back to `entre` from a window that stopped inside `entre
//! [el] <día> y [el] <día>`, so the range the grammar reads keeps its
//! opener.

use super::{token_at, token_has_digit, token_is};
use crate::lang_model::{is_es_day_number, with_lowercase};

/// Whether token `k` is an ordinal the grammar reads as a day of the
/// month, in the form a day takes: `el primero`, `el primer`, `el
/// cuarto`, `el décimo`, the glued `el vigesimoprimero`. The grammar's
/// own ordinal lexicon decides, folded as the grammar folds it; a day
/// is masculine and singular, never the feminine or plural form the
/// grammar also holds. `segundo` is a unit of time, which a window
/// holds from the start.
fn is_day_ordinal(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = token_at(text, starts, ends, k);
    !token.eq_ignore_ascii_case("segundo")
        && with_lowercase(token, |w| !w.ends_with(['a', 's']))
        && turbo_grammar::lang::es::is_ordinal_word(&crate::lang_model::compose_es_accents(token))
}

/// A day of the month in one token: digits, a number word through
/// thirty, or an ordinal.
fn day(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_has_digit(text, starts, ends, k)
        || is_day_ordinal(text, starts, ends, k)
        || with_lowercase(token_at(text, starts, ends, k), |word| {
            matches!(word, "un" | "una") || is_es_day_number(word)
        })
}

/// The index of `entre` when the window that starts at `lo` stopped
/// inside `entre [el] <día> y [el] <día>`, else `lo`. A day is one
/// token, the two words of a compound ordinal (`décimo tercero`) or a
/// dotted ordinal (`1.º`, whose dot the tokenizer drops), or the three
/// words of `treinta y uno`, so the opener can sit up to nine tokens
/// back.
pub(super) fn head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let n = starts.len();
    let is = |k: usize, word: &str| k < n && token_is(text, starts, ends, k, word);
    // The index after the day that starts at `k`.
    let day_end = |k: usize| -> Option<usize> {
        if is(k, "treinta") && is(k + 1, "y") && (is(k + 2, "uno") || is(k + 2, "un") || is(k + 2, "una")) {
            return Some(k + 3);
        }
        if k >= n || !day(text, starts, ends, k) {
            return None;
        }
        if token_has_digit(text, starts, ends, k) && (is(k + 1, "º") || is(k + 1, "ª")) {
            return Some(k + 2);
        }
        if is_day_ordinal(text, starts, ends, k) && k + 1 < n && is_day_ordinal(text, starts, ends, k + 1) {
            return Some(k + 2);
        }
        Some(k + 1)
    };
    // The last day as (its first word, the index after its last word).
    let last_day = |at: usize| {
        let after_first = day_end(at + 1 + usize::from(is(at + 1, "el")))?;
        if !is(after_first, "y") {
            return None;
        }
        let last = after_first + 1 + usize::from(is(after_first + 1, "el"));
        day_end(last).map(|end| (last, end))
    };
    (lo.saturating_sub(9)..lo)
        .find(|&at| {
            is(at, "entre")
                && !turbo_grammar::engine::lexer::in_address(text, starts[at] as usize, ends[at] as usize)
                && last_day(at).is_some_and(|(_, end)| lo < end)
        })
        .unwrap_or(lo)
}
