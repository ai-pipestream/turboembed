use super::{entre, tail, token_at, token_has_digit, token_is, with_lowercase};

/// Whether a Spanish hour is spelled out in token `k` (`tres` in `a las tres
/// p. m.`).
pub(crate) fn token_is_spelled_hour(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    with_lowercase(token_at(text, starts, ends, k), |l| {
        matches!(
            l,
            "una"
                | "uno"
                | "dos"
                | "tres"
                | "cuatro"
                | "cinco"
                | "seis"
                | "siete"
                | "ocho"
                | "nueve"
                | "diez"
                | "once"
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
    if opened { lo - 1 } else { entre::head(text, starts, ends, lo) }
}

/// Show the grammar whether a duration after a dotted date is followed
/// by prose ("by 2.5 - three business days required"). The next word
/// is context only. Keep punctuation and new paragraphs outside.
pub(crate) fn peek_after_workdays(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    if hi >= starts.len() || hi < lo + 3 {
        return false;
    }
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let day = token(hi - 1);
    let modifier = token(hi - 2);
    if !(day.eq_ignore_ascii_case("days") || day.eq_ignore_ascii_case("day"))
        || !(modifier.eq_ignore_ascii_case("business") || modifier.eq_ignore_ascii_case("working"))
    {
        return false;
    }
    let window = &text[starts[lo] as usize..ends[hi - 1] as usize];
    window.contains('.')
        && window.contains(['-', '–'])
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 1..hi)
        && token(hi).starts_with(char::is_alphabetic)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
}
