//! Clock qualifiers at a query time window's edges: a meridiem or Spanish
//! `en punto` next to its hour joins the window, and a window stopped by its
//! reach in the middle of a clock takes the rest of that clock. The window
//! text itself is shaped here too: an ISO date's year is pulled into the
//! window's start, and a window is split before a relation cue so a day
//! range and its cue each keep their own filter.

use crate::lang_model::{is_despues, is_es_number_word, with_lowercase};

fn token_at<'a>(text: &'a str, starts: &[u32], ends: &[u32], k: usize) -> &'a str {
    text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default()
}

fn token_is(text: &str, starts: &[u32], ends: &[u32], k: usize, word: &str) -> bool {
    token_at(text, starts, ends, k).eq_ignore_ascii_case(word)
}

fn token_has_digit(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_at(text, starts, ends, k).bytes().any(|b| b.is_ascii_digit())
}

/// Keep `no menos de` together even when a spelled count leaves only
/// `de` inside the four-token window before the unit.
pub(crate) fn extend_menos_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let word = |i: usize, w: &str| {
        let (s, e) = (starts[i] as usize, ends[i] as usize);
        token_is(text, starts, ends, i, w) && !turbo_grammar::engine::lexer::in_address(text, s, e)
    };
    let head = if lo > 0 && word(lo, "de") { lo - 1 } else { lo };
    if !word(head, "menos") {
        return lo;
    }
    if head > 0 && word(head - 1, "no") { head - 1 } else { head }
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

/// A spelled clock after a cached day phrase opens its own window. This keeps
/// the day and the minutes together in `hoy a las dos y media`. Whether the
/// hour counts what follows (`hoy a las dos personas`) or stands at a clause
/// end before free prose (`hoy a las dos puedes llamarme`) is the grammar's
/// call: the window shows it the word after the hour, as it already does for
/// digits (`hoy a las 2 puedes llamarme`).
pub(crate) fn spelled_clock_after_day(text: &str, starts: &[u32], ends: &[u32], triggers: &[bool], i: usize) -> bool {
    spelled_clock_shape(text, starts, ends, triggers, i)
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

/// The year of an ISO calendar date when `start` is its month or day.
/// A window that opens on `05` of `2026-05-15 o más tarde` would otherwise
/// read `05-15` and leave `2026` out of the mention.
pub(crate) fn include_iso_year(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut at = start;
    for _ in 0..2 {
        if at == 0 || bytes.get(at - 1) != Some(&b'-') {
            return start;
        }
        let field_end = at - 1;
        let mut field_start = field_end;
        while field_start > 0 && bytes[field_start - 1].is_ascii_digit() {
            field_start -= 1;
        }
        match field_end - field_start {
            4 => {
                let boundary = field_start == 0
                    || (!bytes[field_start - 1].is_ascii_alphanumeric() && bytes[field_start - 1] != b'_');
                return if boundary { field_start } else { start };
            }
            2 => at = field_start,
            _ => return start,
        }
    }
    start
}

/// A Spanish whole-day unit a counted duration takes: `días`, `semanas`,
/// `meses`. Only a whole-day move can bind a day range (`9 días a partir de
/// hoy`); the range bound refuses a clock move.
fn is_es_duration_unit(lower: &str) -> bool {
    matches!(
        lower,
        "dia"
            | "día"
            | "di\u{0301}a"
            | "dias"
            | "días"
            | "di\u{0301}as"
            | "semana"
            | "semanas"
            | "quincena"
            | "quincenas"
            | "mes"
            | "meses"
            | "trimestre"
            | "trimestres"
            | "semestre"
            | "semestres"
            | "año"
            | "años"
    )
}

/// A weekday a moved day anchors to: `a partir del lunes`.
fn is_es_weekday(lower: &str) -> bool {
    matches!(
        lower,
        "domingo" | "jueves" | "lunes" | "martes" | "miércoles" | "miercoles" | "sábado" | "sabado" | "viernes"
    )
}

/// Whether token `k` is a meridiem that can complete a bare hour: `pm`,
/// `p.m.`, the spaced `p m` / `p. m.`, and the `am` forms.
fn token_is_meridiem(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    with_lowercase(token_at(text, starts, ends, k), |w| matches!(w, "a.m" | "a.m." | "am" | "p.m" | "p.m." | "pm"))
        || (token_is(text, starts, ends, k, "a") || token_is(text, starts, ends, k, "p"))
            && k + 1 < starts.len()
            && token_is(text, starts, ends, k + 1, "m")
}

/// Splits a window before a relation cue that follows a day range
/// (`monday to friday as late as 3pm`, `del lunes al viernes a partir de
/// las 3`), so the range and the cue each get a filter, as `no later than`
/// does. In one window the grammar reads the range's last day with the cue
/// (`friday as late as 3pm`) and leaves the range's start alone (`from
/// monday`): two filters that no instant satisfies.
pub(crate) fn split_before_cues(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    windows: Vec<(usize, usize, usize, usize)>,
    is_trig: &[bool],
    spanish: bool,
) -> Vec<(usize, usize, usize, usize)> {
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default();
    let is = |k: usize, words: &[&str]| with_lowercase(token(k), |w| words.contains(&w));
    let timeish = |k: usize| is_trig[k] || token(k).bytes().any(|b| b.is_ascii_digit());
    let cue_at = |k: usize, hi: usize| {
        if spanish {
            is(k, &["posterior"])
                || is(k, &["a"]) && k + 1 < hi && is(k + 1, &["partir"])
                || with_lowercase(token(k), |w| w == "antes" || is_despues(w))
                    && k + 1 < hi
                    && is(k + 1, &["de", "del"])
        } else {
            is(k, &["as"]) && k + 2 < hi && is(k + 1, &["late", "early"]) && is(k + 2, &["as"])
        }
    };
    let connectors: &[&str] =
        if spanish { &["al", "a", "hasta", "y"] } else { &["to", "through", "thru", "till", "until"] };
    // The `a` of a cue (`a partir de`, `posterior a`, `anterior al`) is
    // not the `a` of a range.
    let connector = |j: usize, hi: usize| {
        is(j, connectors)
            && !cue_at(j, hi)
            && !(spanish && is(j, &["a", "al"]) && is(j - 1, &["posterior", "anterior"]))
    };
    // A cue after `<número> <unidad>` moves that duration. A window ending
    // in `horas` reaches one word past its end (so `3 horas diarias` reads
    // as a duration), which would swallow a cut cue (`de hoy a 3 horas
    // después de las 3`): the window stays whole, as it did before the
    // moved-day cut. Minutes and seconds never bind a day range either, so
    // a cue after them always cuts. A whole-day move binds the range only
    // when the cue's object anchors the move (`de hoy a 9 días a partir de
    // hoy`, `de 3 a 5 días después de ayer`, `a partir del lunes`): the
    // duration is then the range's end, not a day range before the cue. A
    // clock object
    // (`después de las 3`, `a partir de las 15`, `después de 15:30`,
    // `después de 3:30 pm`) or a bare period (`después de julio`,
    // `después de 2026`) keeps the cut, so the day range and the cue each
    // get their own filter instead of two overlapping spans.
    let moves_duration = |lo: usize, k: usize, hi: usize| {
        if !(spanish
            && k >= lo + 2
            && (token(k - 2).bytes().any(|b| b.is_ascii_digit())
                || with_lowercase(token(k - 2), |w| w == "un" || w == "una" || is_es_number_word(w))))
        {
            return false;
        }
        if with_lowercase(token(k - 1), |w| matches!(w, "hora" | "horas")) {
            return true;
        }
        if !with_lowercase(token(k - 1), is_es_duration_unit) {
            return false;
        }
        // The object follows the cue and its `de`/`a` particle; a plain
        // `el` before a weekday or a day number is not the object itself.
        let mut o = if is(k, &["a"]) { k + 2 } else { k + 1 };
        if o < hi && is(o, &["de", "del", "a", "al"]) {
            o += 1;
        }
        if o < hi && is(o, &["el"]) {
            o += 1;
        }
        // A digit object anchors a moved day only as a genuine day number:
        // an all-digit token whose value is a day of the month. A bare
        // clock keeps the cut: the tokenizer drops the colon, so a minute
        // (`15:30`) or a meridiem (`3:30 pm`, `3 pm`) follows the hour
        // directly. A bare year (`2026`) or any other number, and glued
        // forms like `3.30` or `15h30`, are no day anchor either.
        let digit_day_anchor = |o: usize| {
            let w = token(o);
            if !(w.bytes().all(|b| b.is_ascii_digit()) && w.parse::<u8>().is_ok_and(|n| (1..=31).contains(&n))) {
                return false;
            }
            if o + 1 < hi {
                let gap = &text[ends[o] as usize..starts[o + 1] as usize];
                if gap.trim() == ":" || token_is_meridiem(text, starts, ends, o + 1) {
                    return false;
                }
            }
            true
        };
        o < hi
            && (with_lowercase(token(o), |w| {
                matches!(w, "ahora" | "anteayer" | "ayer" | "hoy" | "mañana")
                    || is_es_weekday(w)
                    || crate::lang_model::is_es_day_number(w)
                    || w == "pasado" && o + 1 < hi && is(o + 1, &["mañana"])
                    || crate::lang_model::is_es_month(w, false)
                        && o + 1 < hi
                        && (token(o + 1).bytes().any(|b| b.is_ascii_digit())
                            || with_lowercase(token(o + 1), crate::lang_model::is_es_day_number))
            }) || digit_day_anchor(o))
    };
    let triggers = |lo: usize, hi: usize| {
        let first = (lo..hi).find(|&x| is_trig[x]).unwrap_or(lo);
        (first, (lo..hi).rev().find(|&x| is_trig[x]).map_or(first + 1, |x| x + 1))
    };
    let mut out = Vec::with_capacity(windows.len());
    for (lo, hi, trig_lo, trig_hi) in windows {
        let cut = (lo + 1..hi).find(|&k| {
            cue_at(k, hi)
                && !moves_duration(lo, k, hi)
                && (lo + 1..k).any(|j| connector(j, hi) && (lo..j).any(timeish) && (j + 1..k).any(timeish))
        });
        if let Some(k) = cut {
            let ((a_lo, a_hi), (b_lo, b_hi)) = (triggers(lo, k), triggers(k, hi));
            out.extend([(lo, k, a_lo, a_hi), (k, hi, b_lo, b_hi)]);
        } else {
            out.push((lo, hi, trig_lo, trig_hi));
        }
    }
    out
}

/// A dotted clock said in digits: `15.30`, the shape the grammar's
/// bare_dot accepts (one or two hour digits, a dot, exactly two minute
/// digits, both within range). Opens the window for the clock a spelled
/// percent would otherwise swallow.
pub(crate) fn dotted_hour(tok: &str) -> bool {
    let Some((h, m)) = tok.split_once('.') else { return false };
    if h.is_empty() || h.len() > 2 || m.len() != 2 || !h.bytes().chain(m.bytes()).all(|b| b.is_ascii_digit()) {
        return false;
    }
    let (h, m): (i64, i64) = match (h.parse(), m.parse()) {
        (Ok(h), Ok(m)) => (h, m),
        _ => return false,
    };
    h <= 23 && m <= 59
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

/// A bare hour word a meridiem completes, in the clock-before-day order
/// where the day cannot introduce the window: `dos pm`, `dos p. m.`,
/// `dos p m`, minuted (`dos y cuarto p. m.`). The hour opens the window;
/// the qualifier check carries the meridiem, and the grammar composes
/// the clock with a day after it.
pub(crate) fn spelled_meridiem_hour(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    if i + 1 >= starts.len() || !crate::spanish_clock::is_bare_hour_token(token_at(text, starts, ends, i)) {
        return false;
    }
    // A minute phrase (`y cuarto`, `y media`, `menos diez`) may sit
    // between the hour and its meridiem.
    let mut at = i + 1;
    if at + 1 < starts.len()
        && (token_is(text, starts, ends, at, "y") || token_is(text, starts, ends, at, "menos"))
        && minute_word(text, starts, ends, at + 1)
    {
        at += 2;
    }
    let mut seen = String::new();
    for k in at..(at + 4).min(starts.len()) {
        let token = token_at(text, starts, ends, k);
        if !token.bytes().all(|b| b.is_ascii_alphabetic() || b == b'.') {
            break;
        }
        let letters: String = token.chars().filter(|c| c.is_ascii_alphabetic()).flat_map(char::to_lowercase).collect();
        if letters.is_empty() {
            continue;
        }
        seen.push_str(&letters);
        if !("am".starts_with(&seen) || "pm".starts_with(&seen)) {
            return false;
        }
        if seen == "am" || seen == "pm" {
            return true;
        }
    }
    false
}

fn minute_word(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    token_has_digit(text, starts, ends, k)
        || with_lowercase(token_at(text, starts, ends, k), |w| matches!(w, "media" | "cuarto"))
        || with_lowercase(token_at(text, starts, ends, k), crate::lang_model::is_es_number_word)
}

/// Whether a token with a digit or a spelled Spanish number word holds
/// token `i`, directly or across a hyphen, slash, dot or `de`:
/// `15 de ago`, `quince de ago`, `ago 2025`, `01-ago-2025`.
pub(crate) fn beside_number(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let tok = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    let joiner = |k: usize| matches!(tok(k), "-" | "/" | ".") || with_lowercase(tok(k), |w| w == "de" || w == "del");
    let number = |k: usize| {
        tok(k).bytes().any(|b| b.is_ascii_digit()) || with_lowercase(tok(k), crate::lang_model::is_es_day_number)
    };
    (0..i).rev().find(|&k| !joiner(k)).is_some_and(number)
        || (i + 1..starts.len()).find(|&k| !joiner(k)).is_some_and(number)
}

#[cfg(test)]
mod tests {
    use super::spelled_day_after_clock;

    #[test]
    fn hasta_after_a_relative_day_still_ends_a_range() {
        for direction in ["anterior", "posterior"] {
            let words = ["desde", "el", "día", direction, "hasta", "hoy", "a", "partir", "de", "las", "3"];
            let triggers = [false, false, true, false, false, true, false, false, false, false, true];
            let windows = super::split_before_cues(vec![(0, 11, 2, 11)], |i| words[i], &triggers, true);
            assert_eq!(windows, [(0, 6, 2, 6), (6, 11, 10, 11)], "{direction}");
        }
    }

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
