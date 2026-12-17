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

/// Whether the tokens at `o` and `o + 1` are a glued `DD/MM` day-month
/// date (`15/06`): two short digit runs with the slash between them, one
/// day for the window reach.
pub(crate) fn slash_date_at(text: &str, starts: &[u32], ends: &[u32], o: usize) -> bool {
    let number = |k: usize| {
        let w = &text[starts[k] as usize..ends[k] as usize];
        if w.len() <= 2 && w.bytes().all(|b| b.is_ascii_digit()) { w.parse::<u16>().ok() } else { None }
    };
    o + 1 < starts.len()
        && &text[ends[o] as usize..starts[o + 1] as usize] == "/"
        && matches!((number(o), number(o + 1)), (Some(d), Some(m)) if (1..=31).contains(&d) && (1..=12).contains(&m))
}

/// Last token of the day a Spanish range opens with at `lo`: a plain day
/// stays on itself, while day 31 spelled out (`treinta y uno`) and an ISO
/// date (`2026-06-15`) run to their third token, and a slash date (`15/06`)
/// runs to its second.
pub(crate) fn day_range_last(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let spelled_31 = lo + 2 < starts.len()
        && ["treinta", "y", "uno"].iter().enumerate().all(|(j, w)| token_is(text, starts, ends, lo + j, w));
    if spelled_31 || super::anchor::iso_date_at(text, starts, ends, lo, starts.len()) {
        lo + 2
    } else if slash_date_at(text, starts, ends, lo) {
        lo + 1
    } else {
        lo
    }
}

/// Finishes the head of a window that walked its four-token reach back
/// from its trigger `i`, and returns the reach it ended with, or `None`
/// when its time context stopped it first. Day 31 spelled out (`treinta y
/// uno de julio`) is one day in three words, and a slash (`15/06`) or ISO
/// (`2026-06-15`) date is one day in two or three tokens, so in a Spanish
/// window each one takes a single token of the reach, as `31` does,
/// wherever it falls, and the window never stops inside one. A Spanish
/// window stopped by its reach then goes back to a clock's hour or to a
/// day range's opener.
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
    let mut multi = false;
    while days < 4 {
        // An ISO date wins over a slash date ending at the same token, so
        // `2026/06/15` steps over all three figures, not just `06/15`.
        let step = if k >= 3 && (super::anchor::iso_date_at(text, starts, ends, k - 3, k) || spelled_31(k - 3)) {
            3
        } else if k >= 2 && slash_date_at(text, starts, ends, k - 2) {
            2
        } else {
            1
        };
        if k < step || (k - step..k.min(walked)).any(|j| !in_context(j)) {
            break;
        }
        multi |= step > 1;
        k -= step;
        days += 1;
    }
    // Without a multi-token day the first walk already counted the days, and a
    // word it kept below them (the move in `en por lo menos 3 días`) stays.
    if !multi {
        if i - walked == 4 {
            *lo = super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, walked));
        }
        return Some(4);
    }
    *lo = k;
    if days < 4 {
        return None;
    }
    // A spelled 31 widens the head past the first walk, so the move word
    // before it (`en por lo menos treinta y uno días`) is kept here, as
    // the no-spelled case keeps the one the first walk found.
    let mut head = k;
    let token = |at: usize| token_at(text, starts, ends, at);
    if crate::move_head::move_word_before_head(token, head, i) {
        head -= 1;
    }
    let reach = i - head;
    *lo = super::extend_day_range_head(text, starts, ends, extend_clock_head(text, starts, ends, head));
    Some(reach)
}
