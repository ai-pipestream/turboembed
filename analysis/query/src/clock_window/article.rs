//! When a Spanish hour after an article needs its own query window.

use super::{is_clock_qualifier_ctx, token_at, token_has_digit, token_is};
use crate::lang_model::with_lowercase;

fn is_common_es_phrase(slice: &str) -> bool {
    // Recognize the decomposed spelling only for opening the window.
    // Cached spans have NFC byte lengths, so the cache lookup itself
    // must still compare the source spelling exactly.
    with_lowercase(slice, |lower| {
        matches!(lower, "man\u{303}ana" | "esta man\u{303}ana" | "este an\u{303}o")
            || crate::lang_model::COMMON_ES_TIME_PHRASES.binary_search(&lower).is_ok()
    })
}

/// Whether `day` ends a Spanish phrase from `COMMON_ES_TIME_PHRASES` that
/// `QueryTimeAnnotator` would cache on its own.
fn cached_day_phrase_at(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], day: usize) -> bool {
    if !triggers[day] {
        return false;
    }
    let phrase_start =
        if day >= 1 && triggers[day - 1] && is_common_es_phrase(&text[starts[day - 1] as usize..ends[day] as usize]) {
            day - 1
        } else if is_common_es_phrase(&text[starts[day] as usize..ends[day] as usize]) {
            day
        } else {
            return false;
        };
    let in_window_ctx = |k: usize| {
        let (s, e) = (starts[k] as usize, ends[k] as usize);
        !turbo_grammar::engine::lexer::in_address(text, s, e)
            && (crate::lang_model::is_time_ctx(text, s, e, triggers[k])
                || is_clock_qualifier_ctx(text, starts, ends, k, true))
    };
    let mut lo = phrase_start;
    while lo > 0
        && phrase_start - lo < 4
        && (in_window_ctx(lo - 1)
            || (lo == phrase_start
                && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
                && with_lowercase(token_at(text, starts, ends, lo - 1), crate::lang_model::is_es_determiner)
                && with_lowercase(token_at(text, starts, ends, phrase_start), |w| {
                    matches!(w, "mañana" | "man\u{303}ana")
                })))
    {
        lo -= 1;
    }
    if lo > 0
        && phrase_start - lo == 4
        && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
        && with_lowercase(token_at(text, starts, ends, lo - 1), |w| {
            crate::lang_model::is_time_modifier(w) && (w != "final" || in_window_ctx(lo - 1))
        })
    {
        lo -= 1;
    }
    let sign_before = |k: usize| {
        let s = starts[k] as usize;
        let sign = crate::lang_model::signed_window_start(text, s);
        sign < s && (k == lo || sign >= ends[k - 1] as usize)
    };
    let outer_matters = (lo..=phrase_start).any(sign_before)
        || (lo..phrase_start).any(|k| {
            triggers[k]
                || token_has_digit(text, starts, ends, k)
                || with_lowercase(token_at(text, starts, ends, k), crate::lang_model::is_time_modifier)
                || (k + 1 == phrase_start
                    && with_lowercase(token_at(text, starts, ends, k), crate::lang_model::is_es_determiner))
        });
    if outer_matters {
        return false;
    }
    let bridge_floor = lo.saturating_sub(5);
    for k in (bridge_floor..lo).rev() {
        if triggers[k] {
            return false;
        }
        if !in_window_ctx(k) {
            break;
        }
    }
    true
}

/// An hour at a clause end (`a las dos`) or two bare bounds (`entre
/// las 2 y las 3`) open a window without a day. Show the grammar any
/// following prose so it can reject a count. Leave explicit clocks,
/// units, choices and dates to their own triggers.
pub(crate) fn article_clock(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    use crate::spanish_clock::{horizontal_gaps, hour_unit, is_bare_hour_token};
    let is = |k, word| token_is(text, starts, ends, k, word);
    let hour = |k: usize| (is(k - 1, "la") || is(k - 1, "las")) && is_bare_hour_token(token_at(text, starts, ends, k));
    let in_address = |k: usize| turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize);
    if i < 2 || !hour(i) || !horizontal_gaps(text, starts, ends, i - 2..i) || in_address(i - 2) {
        return false;
    }
    let last = if is(i - 2, "a") {
        // A spelled clock must override the cached day even if another
        // time word follows it.
        if i >= 3
            && !token_has_digit(text, starts, ends, i)
            && cached_day_phrase_at(text, starts, ends, triggers, i - 3)
        {
            let after_day = &text[ends[i - 3] as usize..starts[i - 2] as usize];
            let gap = after_day.strip_prefix(',').unwrap_or(after_day);
            if gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32)) {
                return true;
            }
        }
        i
    } else if is(i - 2, "entre")
        && i + 3 < starts.len()
        && is(i + 1, "y")
        && hour(i + 3)
        && horizontal_gaps(text, starts, ends, i..i + 3)
        && !in_address(i + 3)
    {
        i + 3
    } else {
        return false;
    };
    let next = last + 1;
    next == starts.len()
        || in_address(next)
        || (!hour_unit(token_at(text, starts, ends, next))
            && !is(next, "o")
            && !is(next, "del")
            && (last != i || !is(next, "de"))
            && !matches!(text.as_bytes().get(ends[last] as usize..), Some([b':', b'0'..=b'9', ..])))
}

/// Keep the connector of `hoy cerca de las dos` with the cached day.
/// The grammar distinguishes free prose from a noun after the clock.
pub(crate) fn approximate_after_day(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    i >= 2
        && i + 2 < starts.len()
        && crate::spanish_clock::is_bare_hour_token(token_at(text, starts, ends, i + 2))
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, i - 1..i + 2)
        && cached_day_phrase_at(text, starts, ends, triggers, i - 2)
}

/// A day of the month in figures with a masculine ordinal ending, as the
/// grammar reads it: `1º`, `1o`, `1er`, `1ro`, `2do`, `15º`.
pub(super) fn ordinal_day(token: &str) -> bool {
    let digits = token.bytes().take_while(u8::is_ascii_digit).count();
    let ending: String = token[digits..].chars().flat_map(char::to_lowercase).collect();
    plain_day(&token[..digits]) && matches!(ending.as_str(), "º" | "o" | "er" | "ro" | "do" | "to" | "mo" | "vo" | "no")
}

/// Whether the words from token `i` name the month, week or year of the day
/// before them: `de mayo`, `del próximo mes`, `de la semana`, `de 2025`.
pub(super) fn period_of_day(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let names = |k: usize| {
        let token = token_at(text, starts, ends, k);
        ["mes", "semana", "año"].iter().any(|w| crate::spanish_clock::folded_word_eq(token, w))
            || with_lowercase(token, |w| crate::lang_model::is_es_month(w, false))
            || token.len() == 4 && token.bytes().all(|b| b.is_ascii_digit())
    };
    (token_is(text, starts, ends, i, "de") || token_is(text, starts, ends, i, "del"))
        && (i + 1..starts.len().min(i + 5))
            .take_while(|&k| !["en", "a", "y", "con"].iter().any(|w| token_is(text, starts, ends, k, w)))
            .any(names)
}

/// A day of the month in one or two digits (`15`, `01`), `primero` or
/// `una`.
pub(super) fn plain_day(token: &str) -> bool {
    token.eq_ignore_ascii_case("primero")
        || token.eq_ignore_ascii_case("una")
        || token.len() <= 2
            && token.bytes().all(|b| b.is_ascii_digit())
            && token.parse::<u8>().is_ok_and(|d| (1..=31).contains(&d))
}
