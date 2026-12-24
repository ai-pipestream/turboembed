//! Spanish decades and year lists. Give the grammar the words following
//! `los 90` or `los años 2000` to distinguish counts, decades and years.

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

/// Keep a following year in a list, or one token after a bare decade
/// so the grammar can tell a count (`los noventa libros`) from a decade.
pub(crate) fn extend_decade_tail(text: &str, starts: &[u32], ends: &[u32], trigger: usize, hi: usize) -> usize {
    if hi == starts.len() {
        return hi;
    }
    if bare_decade(text, starts, ends, hi - 1) {
        return hi + 1;
    }
    year_list_end(text, starts, ends, trigger, hi)
}

/// `los 2000` may repeat `los años` at the end of a pair of decades.
/// As for `los 90`, let the grammar see what the number might count.
fn possible_pair_end(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let year = token_at(text, starts, ends, k);
    k >= 5
        && matches!(year.as_bytes(), [b'1'..=b'9', b'0'..=b'9', b'0'..=b'9', b'0'])
        && token_is(text, starts, ends, k - 1, "los")
        && token_is(text, starts, ends, k - 5, "los")
}

/// Where a window's text ends. After a bare decade's number it runs on to
/// the next token or the end of the text, so the grammar sees a sign the
/// tokens leave out (`los 90 %`, `los 90€`) and refuses the decade there.
pub(crate) fn bare_decade_end(text: &str, starts: &[u32], ends: &[u32], hi: usize, spanish: bool) -> usize {
    let end = ends[hi - 1] as usize;
    if !(spanish && (bare_decade(text, starts, ends, hi - 1) || possible_pair_end(text, starts, ends, hi - 1))) {
        return end;
    }
    let next = starts.get(hi).map_or(text.len(), |&s| s as usize);
    end + text[end..next].trim_end().len()
}

/// A year after `los años 2000` can lie past the window's usual reach,
/// as in `y/o los 2001`. Include the whole list tail for the grammar to
/// judge. A repeated plural noun starts a fresh phrase instead.
fn year_list_end(text: &str, starts: &[u32], ends: &[u32], trigger: usize, hi: usize) -> usize {
    let token = |i| token_at(text, starts, ends, i);
    let year = |i| token(i).len() == 4 && token(i).bytes().all(|b| b.is_ascii_digit());
    if trigger == 0
        || hi <= trigger + 1
        || trigger + 2 >= starts.len()
        || !token_is(text, starts, ends, trigger - 1, "los")
        || !with_lowercase(token(trigger), |w| matches!(super::compose_es_accents(w).as_ref(), "años" | "anos"))
        || !year(trigger + 1)
    {
        return hi;
    }
    for k in trigger + 2..starts.len() {
        if k >= hi && turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize) {
            break;
        }
        if year(k) {
            let peek = k + 1 < starts.len() && possible_pair_end(text, starts, ends, k);
            return hi.max(k + 1 + usize::from(peek));
        }
        if !with_lowercase(token(k), |w| {
            matches!(w, "y" | "e" | "o" | "ó" | "o\u{301}" | "ni" | "bien" | "/" | "," | ";")
                || matches!(w, "el" | "la" | "los" | "las" | "año" | "ano" | "an\u{303}o")
        }) {
            break;
        }
    }
    hi
}
