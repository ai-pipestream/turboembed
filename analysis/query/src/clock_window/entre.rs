//! The reach back to `entre` from a window that stopped inside `entre
//! [el] <día> y [el] <día>`, so the range the grammar reads keeps its
//! opener.

use super::{token_at, token_has_digit, token_is};
use crate::lang_model::{is_es_day_number, with_lowercase};

/// An ordinal the grammar reads as a day of the month, in the form a day
/// takes: `el primero`, `el cuarto`, `el décimo`. `segundo` is a unit of
/// time, which a window holds from the start.
#[rustfmt::skip]
fn is_day_ordinal(lower: &str) -> bool {
    matches!(lower,
        "primer" | "primero" | "tercer" | "tercero" | "cuarto" | "quinto" | "sexto" | "septimo" | "séptimo"
            | "setimo" | "sétimo" | "octavo" | "noveno" | "nono" | "decimo" | "décimo" | "undecimo"
            | "undécimo" | "duodecimo" | "duodécimo" | "decimoctavo" | "vigesimo" | "vigésimo"
            | "trigesimo" | "trigésimo"
    )
}

/// A day of the month in one token: digits, a number word through
/// thirty, or an ordinal.
fn day(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_has_digit(text, starts, ends, k)
        || with_lowercase(token_at(text, starts, ends, k), |w| is_es_day_number(w) || is_day_ordinal(w))
}

/// The index of `entre` when the window that starts at `lo` stopped
/// inside `entre [el] <día> y [el] <día>`, else `lo`. A day is one token
/// or the three words of `treinta y uno`, so the opener can sit up to
/// seven tokens back.
pub(super) fn head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let n = starts.len();
    let is = |k: usize, word: &str| k < n && token_is(text, starts, ends, k, word);
    // The index after the day that starts at `k`.
    let day_end = |k: usize| -> Option<usize> {
        if is(k, "treinta") && is(k + 1, "y") && is(k + 2, "uno") {
            return Some(k + 3);
        }
        (k < n && day(text, starts, ends, k)).then_some(k + 1)
    };
    // The index of the last day's first word.
    let last_day = |at: usize| {
        let after_first = day_end(at + 1 + usize::from(is(at + 1, "el")))?;
        if !is(after_first, "y") {
            return None;
        }
        let last = after_first + 1 + usize::from(is(after_first + 1, "el"));
        day_end(last).map(|_| last)
    };
    (lo.saturating_sub(7)..lo)
        .find(|&at| {
            is(at, "entre")
                && !turbo_grammar::engine::lexer::in_address(text, starts[at] as usize, ends[at] as usize)
                && last_day(at).is_some_and(|last| lo <= last)
        })
        .unwrap_or(lo)
}
