//! Clock qualifiers at a query time window's edges: a meridiem or Spanish
//! `en punto` next to its hour joins the window, and a window stopped by its
//! reach in the middle of a clock takes the rest of that clock.

use crate::lang_model::with_lowercase;

fn token_at<'a>(text: &'a str, starts: &[u32], ends: &[u32], k: usize) -> &'a str {
    text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default()
}

fn token_is(text: &str, starts: &[u32], ends: &[u32], k: usize, word: &str) -> bool {
    token_at(text, starts, ends, k).eq_ignore_ascii_case(word)
}

fn token_has_digit(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_at(text, starts, ends, k).bytes().any(|b| b.is_ascii_digit())
}

/// Whether a Spanish hour is spelled out in token `k` (`tres` in `a las tres
/// p. m.`).
fn token_is_spelled_hour(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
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

/// A spelled clock after a date trigger opens its own window. This keeps
/// the day and the minutes together in `hoy a las dos y media`. A number
/// followed by ordinary prose can be a count (`hoy a las dos personas`).
pub(crate) fn spelled_clock_after_day(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    if i < 3
        || !triggers[i - 3]
        || !token_is(text, starts, ends, i - 2, "a")
        || !(token_is(text, starts, ends, i - 1, "la") || token_is(text, starts, ends, i - 1, "las"))
        || !token_is_spelled_hour(text, starts, ends, i)
    {
        return false;
    }
    let after_day = &text[ends[i - 3] as usize..starts[i - 2] as usize];
    let gap = after_day.strip_prefix(',').unwrap_or(after_day);
    if !gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
        || !crate::spanish_clock::horizontal_gaps(text, starts, ends, i - 2..i)
    {
        return false;
    }
    let mut next = i + 1;
    if i + 2 < starts.len() && (token_is(text, starts, ends, next, "y") || token_is(text, starts, ends, next, "menos"))
    {
        next += 2;
    }
    next == starts.len()
        || text[ends[next - 1] as usize..starts[next] as usize].contains([',', '.', ';', ':', '!', '?'])
        || crate::lang_model::is_time_ctx(text, starts[next] as usize, ends[next] as usize, false)
        || is_clock_qualifier_ctx(text, starts, ends, next, true)
}

/// The `media` of `hoy a las dos y media personas`, where `dos` was refused as
/// a clock after the day because the number counts people. Without this, the
/// bare `media` trigger would pull the day, the number and `y media` into one
/// clock window.
pub(crate) fn media_of_counted_hour(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    i >= 5
        && token_is(text, starts, ends, i - 1, "y")
        && token_is_spelled_hour(text, starts, ends, i - 2)
        && !triggers[i - 2]
        && triggers[i - 5]
        && token_is(text, starts, ends, i - 4, "a")
        && (token_is(text, starts, ends, i - 3, "la") || token_is(text, starts, ends, i - 3, "las"))
}

/// Whether an hour, in digits or spelled, sits in the five tokens before
/// `k`, close enough to be the hour a qualifier at `k` belongs to (`3 y
/// media p. m.`, `las tres p. m.`).
fn hour_before(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    (k.saturating_sub(5)..k)
        .any(|j| token_has_digit(text, starts, ends, j) || token_is_spelled_hour(text, starts, ends, j))
}

/// Whether token `k` is a clock qualifier that only counts as time context
/// next to an hour: a meridiem (`p.m.`, `pm`, and the spaced `p. m.` /
/// `a. m.`, whose pieces tokenize apart) or, in Spanish, the `punto` of
/// `en punto`. On their own `p`, `m` and `punto` are ordinary words, so
/// they stay out of a window with no hour before them.
pub(crate) fn is_clock_qualifier_ctx(text: &str, starts: &[u32], ends: &[u32], k: usize, spanish: bool) -> bool {
    with_lowercase(token_at(text, starts, ends, k), |lower| match lower {
        "a.m" | "a.m." | "am" | "p.m" | "p.m." | "pm" => hour_before(text, starts, ends, k),
        "p" => k + 1 < starts.len() && token_is(text, starts, ends, k + 1, "m") && hour_before(text, starts, ends, k),
        "m" => {
            k > 0
                && (token_is(text, starts, ends, k - 1, "p") || token_is(text, starts, ends, k - 1, "a"))
                && hour_before(text, starts, ends, k - 1)
        }
        // These words turn a change in hours into a change in duration.
        "diarias" | "seguidas" | "contadas" | "transcurridas" | "tras" | "luego" if spanish && k > 0 => {
            with_lowercase(token_at(text, starts, ends, k - 1), |unit| matches!(unit, "hora" | "horas" | "h"))
        }
        "punto" => {
            spanish && k > 0 && token_is(text, starts, ends, k - 1, "en") && hour_before(text, starts, ends, k - 1)
        }
        _ => false,
    })
}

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
    let mut new_hi = hi;
    for _ in 0..6 {
        if new_hi >= starts.len() {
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
