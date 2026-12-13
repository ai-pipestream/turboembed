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

fn is_common_es_phrase(slice: &str) -> bool {
    with_lowercase(slice, |lower| crate::lang_model::COMMON_ES_TIME_PHRASES.binary_search(&lower).is_ok())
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
                && with_lowercase(token_at(text, starts, ends, phrase_start), |w| w == "mañana")))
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

/// Whether `i` is a spelled hour after `<cached day phrase> a la(s)` on one
/// line, with an optional comma hugging the day phrase.
fn spelled_clock_shape(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    if i < 3
        || !cached_day_phrase_at(text, starts, ends, triggers, i - 3)
        || !token_is(text, starts, ends, i - 2, "a")
        || !(token_is(text, starts, ends, i - 1, "la") || token_is(text, starts, ends, i - 1, "las"))
        || !token_is_spelled_hour(text, starts, ends, i)
    {
        return false;
    }
    let after_day = &text[ends[i - 3] as usize..starts[i - 2] as usize];
    let gap = after_day.strip_prefix(',').unwrap_or(after_day);
    gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
        && crate::spanish_clock::horizontal_gaps(text, starts, ends, i - 2..i)
}

/// Whether the tokens after spelled hour `i` continue a clock rather than
/// counting ordinary items (`personas`, `mesas`). A following token inside
/// a web-address chunk the document lexer skips continues nothing: with
/// the chunk gone the hour stands at the clause end, as the document
/// reads it.
fn spelled_clock_continues(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let mut next = i + 1;
    if i + 2 < starts.len() && (token_is(text, starts, ends, next, "y") || token_is(text, starts, ends, next, "menos"))
    {
        next += 2;
    }
    next == starts.len()
        || text[ends[next - 1] as usize..starts[next] as usize].contains([',', '.', ';', ':', '!', '?'])
        || crate::lang_model::is_time_ctx(text, starts[next] as usize, ends[next] as usize, false)
        || is_clock_qualifier_ctx(text, starts, ends, next, true)
        || turbo_grammar::engine::lexer::in_address(text, starts[next] as usize, ends[next] as usize)
}

/// A spelled clock after a cached day phrase opens its own window. This keeps
/// the day and the minutes together in `hoy a las dos y media`. A number
/// followed by ordinary prose can be a count (`hoy a las dos personas`).
pub(crate) fn spelled_clock_after_day(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    spelled_clock_shape(text, starts, ends, triggers, i) && spelled_clock_continues(text, starts, ends, i)
}

/// The `media` of `hoy a las dos y media personas`, where `dos` matched the
/// cached-day clock shape and was refused only by the count check. Without
/// this, the bare `media` trigger would pull the cached day, the number and
/// `y media` into one clock window.
pub(crate) fn media_of_counted_hour(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    i >= 5
        && token_is(text, starts, ends, i - 1, "y")
        && !triggers[i - 2]
        && spelled_clock_shape(text, starts, ends, triggers, i - 2)
        && !spelled_clock_continues(text, starts, ends, i - 2)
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
/// `no` or `not` before `less`, spaced on one line or hyphened, or `no`
/// before `menos`: the window keeps the negation, which the grammar reads
/// with the comparison (`no less than 3 days after christmas`).
pub(crate) fn is_negated_less_ctx(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    k + 1 < starts.len()
        && (&text[ends[k] as usize..starts[k + 1] as usize] == "-"
            || crate::spanish_clock::horizontal_gaps(text, starts, ends, k..k + 1))
        && with_lowercase(token_at(text, starts, ends, k), |cue| {
            with_lowercase(token_at(text, starts, ends, k + 1), |next| {
                matches!((cue, next), ("no" | "not", "less") | ("no", "menos"))
            })
        })
}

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

/// Use the day as a trigger so the window can reach both the clock
/// article and the whole date in `a las 6 del treinta y uno de mayo`.
/// A bare `de` needs a month, since `de dos dosis` is a count.
pub(crate) fn spelled_day_after_clock(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    day: usize,
    sole_english: bool,
) -> bool {
    use crate::lang_model::{is_es_day_number, is_es_month};
    use crate::spanish_clock::horizontal_gaps;

    let is = |i, word| token_is(text, starts, ends, i, word);
    if day < 3 || !(is(day - 1, "del") || is(day - 1, "de")) {
        return false;
    }
    // The tokenizer splits `6:30` into the hour and minute.
    let last = day - 2;
    let colon = &text[ends[last - 1] as usize..starts[last] as usize] == ":";
    let hour = last - usize::from(colon);
    if hour == 0
        || !(is(hour - 1, "las") || is(hour - 1, "la"))
        || !(token_has_digit(text, starts, ends, hour) || token_is_spelled_hour(text, starts, ends, hour))
        || !horizontal_gaps(text, starts, ends, hour - 1..hour)
        || !(with_lowercase(token_at(text, starts, ends, day), is_es_day_number)
            || is(day, "primero")
            || is(day, "una"))
    {
        return false;
    }
    let mut end = day;
    if day + 2 < starts.len() && is(day, "treinta") && is(day + 1, "y") {
        if is(day + 2, "uno") {
            end += 2;
        } else if with_lowercase(token_at(text, starts, ends, day + 2), is_es_day_number) {
            return false;
        }
    }
    if end + 2 < starts.len()
        && is(end + 1, "de")
        && with_lowercase(token_at(text, starts, ends, end + 2), |w| is_es_month(w, sole_english))
    {
        end += 2;
    } else if !is(day - 1, "del") {
        return false;
    }
    horizontal_gaps(text, starts, ends, last..end)
}

#[cfg(test)]
mod tests {
    use super::spelled_day_after_clock;

    /// Token spans for text whose tokens are separated by single spaces.
    fn spans(text: &str) -> (Vec<u32>, Vec<u32>) {
        let mut at = 0;
        text.split(' ')
            .map(|word| {
                let start = at;
                at += word.len() + 1;
                (start as u32, (start + word.len()) as u32)
            })
            .unzip()
    }

    #[test]
    fn an_english_shaped_month_dates_the_clock_only_in_spanish_text() {
        let text = "a las 6 de dos de mar";
        let (starts, ends) = spans(text);
        assert!(spelled_day_after_clock(text, &starts, &ends, 4, false));
        assert!(!spelled_day_after_clock(text, &starts, &ends, 4, true));

        let text = "a las 6 de dos de marzo";
        let (starts, ends) = spans(text);
        assert!(spelled_day_after_clock(text, &starts, &ends, 4, false));
        assert!(spelled_day_after_clock(text, &starts, &ends, 4, true));
    }
}
