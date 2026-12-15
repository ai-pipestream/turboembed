use super::{tail, token_at, token_has_digit, token_is, with_lowercase};

/// Whether a Spanish hour is spelled out in token `k` (`tres` in `a las tres
/// p. m.`).
pub(crate) fn token_is_spelled_hour(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    with_lowercase(token_at(text, starts, ends, k), |l| {
        matches!(
            l,
            "una" | "uno" | "dos" | "tres" | "cuatro" | "cinco" | "seis" | "siete" | "ocho" | "nueve" | "diez" | "once"
                | "doce"
        )
    })
}

/// Extends a Spanish window that stopped at its left reach on the first
/// day of a day range (`1 al 3 de julio`) back to the `de` or `del` that
/// opens the range, as `desde` and `entre` already reach it: the opener
/// belongs to the range the grammar reads, not to the free text.
pub(crate) fn extend_day_range_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let day = token_has_digit(text, starts, ends, lo)
        || token_is(text, starts, ends, lo, "primero")
        || with_lowercase(token_at(text, starts, ends, lo), crate::lang_model::is_es_day_number);
    let last = tail::day_range_last(text, starts, ends, lo);
    let opened = lo > 0
        && last + 1 < starts.len()
        && day
        && with_lowercase(token_at(text, starts, ends, lo - 1), |w| matches!(w, "de" | "del"))
        && with_lowercase(token_at(text, starts, ends, last + 1), |w| matches!(w, "a" | "al" | "hasta"))
        && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize);
    if opened {
        return lo - 1;
    }
    let free = |k: usize| !turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize);
    // `entre [el] <día> y [el] <día>`: the index of the last day's first
    // word. A day is one token, `primero`, or the three words of
    // `treinta y uno`, so the opener can sit up to seven tokens back.
    let n = starts.len();
    let entre_day = |k: usize| -> Option<usize> {
        if k >= n {
            return None;
        }
        if token_is(text, starts, ends, k, "treinta")
            && k + 2 < n
            && token_is(text, starts, ends, k + 1, "y")
            && token_is(text, starts, ends, k + 2, "uno")
        {
            return Some(k + 3);
        }
        (token_has_digit(text, starts, ends, k)
            || token_is(text, starts, ends, k, "primero")
            || with_lowercase(token_at(text, starts, ends, k), crate::lang_model::is_es_day_number))
        .then_some(k + 1)
    };
    let entre_days = |at: usize| {
        let article = |k: usize| k < n && token_is(text, starts, ends, k, "el");
        let mut k = at + 1;
        k += usize::from(article(k));
        k = entre_day(k)?;
        if !(k < n && token_is(text, starts, ends, k, "y")) {
            return None;
        }
        k += 1;
        k += usize::from(article(k));
        entre_day(k).map(|_| k)
    };
    (lo.saturating_sub(7)..lo)
        .find(|&at| {
            token_is(text, starts, ends, at, "entre") && free(at) && entre_days(at).is_some_and(|last| lo <= last)
        })
        .unwrap_or(lo)
}
