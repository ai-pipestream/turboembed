//! Extending a window's edges through the clock words they stopped in. A
//! window cut by its reach in the middle of a clock takes the clock's own
//! words when the tail or head they reach carries the qualifier that makes
//! it one clock, so the grammar sees the clock whole.

use super::{hour_before, is_clock_qualifier_ctx, token_at, token_has_digit, token_is, token_is_spelled_hour};
use crate::lang_model::with_lowercase;

/// Extends a window that stopped at its right reach through the tail of a
/// clock whose hour is inside it, but only when the tail carries a
/// meridiem or `en punto`: the grammar then sees the qualifier that sets
/// the hour instead of the bare hour before it. A tail without one
/// (`y media` alone past the reach) keeps the window as it was.
pub(crate) fn extend_clock_tail(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    hi: usize,
    spanish: bool,
) -> usize {
    if !(lo..hi).any(|j| token_has_digit(text, starts, ends, j) || token_is_spelled_hour(text, starts, ends, j)) {
        return hi;
    }
    // A named date can use the entire window through `a las`. Let the
    // grammar see the clock too, including colon-separated minutes.
    let mut hi = hi;
    if spanish
        && hi >= 2
        && hi < starts.len()
        && token_is(text, starts, ends, hi - 2, "a")
        && crate::spanish_clock::is_signed_article(token_at(text, starts, ends, hi - 1))
        && crate::spanish_clock::is_bare_hour_token(token_at(text, starts, ends, hi))
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, hi - 2..hi)
        && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
    {
        hi += 1;
        while hi < starts.len()
            && &text[ends[hi - 1] as usize..starts[hi] as usize] == ":"
            && token_at(text, starts, ends, hi).bytes().all(|b| b.is_ascii_digit())
        {
            hi += 1;
        }
    }
    let mut new_hi = hi;
    for _ in 0..6 {
        if new_hi >= starts.len()
            || turbo_grammar::engine::lexer::in_address(text, starts[new_hi] as usize, ends[new_hi] as usize)
        {
            break;
        }
        let tail = with_lowercase(token_at(text, starts, ends, new_hi), |l| {
            matches!(l, "cuarto" | "en" | "media" | "menos" | "y")
        }) || is_clock_qualifier_ctx(text, starts, ends, new_hi, spanish)
            || (token_is(text, starts, ends, new_hi, "a")
                && new_hi + 1 < starts.len()
                && token_is(text, starts, ends, new_hi + 1, "m")
                && hour_before(text, starts, ends, new_hi));
        if !tail {
            break;
        }
        new_hi += 1;
    }
    if (hi..new_hi).any(|j| is_clock_qualifier_ctx(text, starts, ends, j, spanish)) { new_hi } else { hi }
}

/// Extends a Spanish window that stopped at its left reach in the middle
/// of a clock (`en punto de la tarde` without its hour) back through the
/// clock's own words to its hour and article, and through a second clock
/// joined by `y` to `entre` (`entre las 3 en punto y las 5 ...`).
pub(crate) fn extend_clock_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let head_ok = token_has_digit(text, starts, ends, lo)
        || token_is(text, starts, ends, lo, "en")
        || token_is(text, starts, ends, lo, "punto");
    if lo == 0 || !head_ok {
        return lo;
    }
    let mut new_lo = lo;
    for _ in 0..8 {
        if new_lo == 0 {
            break;
        }
        let k = new_lo - 1;
        if turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize) {
            break;
        }
        let chain = token_has_digit(text, starts, ends, k)
            || with_lowercase(token_at(text, starts, ends, k), |l| {
                matches!(l, "a" | "cuarto" | "en" | "la" | "las" | "media" | "menos" | "punto" | "y")
            })
            || is_clock_qualifier_ctx(text, starts, ends, k, true);
        if !chain {
            break;
        }
        new_lo -= 1;
    }
    if new_lo > 0
        && !turbo_grammar::engine::lexer::in_address(text, starts[new_lo - 1] as usize, ends[new_lo - 1] as usize)
        && token_is(text, starts, ends, new_lo - 1, "entre")
        && (token_has_digit(text, starts, ends, new_lo)
            || token_is(text, starts, ends, new_lo, "la")
            || token_is(text, starts, ends, new_lo, "las"))
    {
        new_lo -= 1;
    }
    let mut span = new_lo..(lo + 2).min(starts.len());
    let anchored = span.clone().any(|j| token_has_digit(text, starts, ends, j))
        && span.any(|j| token_is(text, starts, ends, j, "punto"));
    if new_lo < lo && anchored { new_lo } else { lo }
}

/// Finishes the head of a window that walked its four-token reach back
/// from its trigger `i`, and returns the reach it ended with, or `None`
/// when its time context stopped it first. Day 31 spelled out (`treinta y
/// uno de julio`) is one day in three words, so in a Spanish window each
/// one takes a single token of the reach, as `31` does, wherever it falls,
/// and the window never stops inside one. A Spanish window stopped by its
/// reach then goes back to a clock's hour or to a day range's opener.
pub(crate) fn finish_head(
    spanish: bool,
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: &mut usize,
    i: usize,
    in_context: &dyn Fn(usize) -> bool,
) -> Option<usize> {
    if !spanish || i - *lo < 4 {
        return Some(4);
    }
    let word = |k: usize, w: &str| token_is(text, starts, ends, k, w);
    let spelled_31 = |k: usize| word(k, "treinta") && word(k + 1, "y") && word(k + 2, "uno");
    // The first walk already found every token from `lo` up in context.
    let walked = *lo;
    let mut k = i;
    let mut days = 0;
    let mut spelled = false;
    while days < 4 {
        let step = if k >= 3 && spelled_31(k - 3) { 3 } else { 1 };
        if k < step || (k - step..k.min(walked)).any(|j| !in_context(j)) {
            break;
        }
        spelled |= step == 3;
        k -= step;
        days += 1;
    }
    // Without a spelled 31 the first walk already counted the days, and a
    // word it kept below them (the move in `en por lo menos 3 días`) stays.
    if !spelled {
        if i - walked == 4 {
            *lo = super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, walked));
        }
        return Some(4);
    }
    // The spelled 31 widens the window past where the move word before a
    // long head was looked for (`en por lo menos treinta y uno días`), so
    // look again at the window's new start.
    let take_move = |lo: usize| {
        let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
        lo - usize::from(crate::move_head::move_word_before_head(token, lo, i))
    };
    if days < 4 {
        *lo = take_move(k);
        return None;
    }
    let reach = i - k;
    *lo = take_move(super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, k)));
    Some(reach)
}
