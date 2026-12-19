//! A bare Spanish decade, `los noventa` or `los 90`: the round ten after
//! `los` that opens a window, and how far that window runs so the grammar
//! sees what follows the number.

use super::{token_at, token_is};
use crate::lang_model::with_lowercase;

/// Whether token `k` is a round ten from twenty after `los` (`los
/// noventa`, `los 90`, `los veinte`), which may name a decade. It opens a
/// window; the grammar decides from what follows whether it is the decade
/// or a count (`los noventa días`).
pub(crate) fn bare_decade(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let tens = with_lowercase(token_at(text, starts, ends, k), |w| {
        matches!(
            w,
            "veinte"
                | "treinta"
                | "cuarenta"
                | "cincuenta"
                | "sesenta"
                | "setenta"
                | "ochenta"
                | "noventa"
                | "20"
                | "30"
                | "40"
                | "50"
                | "60"
                | "70"
                | "80"
                | "90"
        )
    });
    tens && k > 0 && token_is(text, starts, ends, k - 1, "los")
}

/// A window that ends on a bare decade's number takes the token after it,
/// so the grammar sees whether the number counts that word (`los noventa
/// libros`) or ends the phrase (`los noventa`).
pub(crate) fn past_bare_decade(text: &str, starts: &[u32], ends: &[u32], hi: usize, spanish: bool) -> usize {
    if spanish && hi < starts.len() && bare_decade(text, starts, ends, hi - 1) { hi + 1 } else { hi }
}

/// Where a window's text ends. After a bare decade's number it runs on to
/// the next token or the end of the text, so the grammar sees a sign the
/// tokens leave out (`los 90 %`, `los 90€`) and refuses the decade there.
pub(crate) fn bare_decade_end(text: &str, starts: &[u32], ends: &[u32], hi: usize, spanish: bool) -> usize {
    let end = ends[hi - 1] as usize;
    if !(spanish && bare_decade(text, starts, ends, hi - 1)) {
        return end;
    }
    let next = starts.get(hi).map_or(text.len(), |&s| s as usize);
    end + text[end..next].trim_end().len()
}

/// Whether a list conjunction and optional article reach a following four-digit year.
pub(crate) fn year_list_tail(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i| token_at(text, starts, ends, i);
    let year = |i| i < starts.len() && token(i).len() == 4 && token(i).bytes().all(|b| b.is_ascii_digit());
    let article = |i| with_lowercase(token(i), |word| matches!(word, "el" | "la" | "año"));
    (year(k) && k > 0 && article(k - 1))
        || (article(k)
            && year(k + 1)
            && k > 0
            && with_lowercase(token(k - 1), |word| matches!(word, "y" | "e" | "o" | "ni")))
}
