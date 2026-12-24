//! Window reaches for a counted move before an extended timestamp
//! (#4759). A counted length before a relation word moves the
//! timestamp to one instant, as the same move before a date moves the
//! day; the query's windows must keep the whole phrase in one grammar
//! run for the document and the query to agree.

use crate::lang_model::{compose_es_accents, is_es_determiner, with_lowercase};

/// Whether the backward window walk crosses the token before `lo` in
/// Spanish: a determiner before `mañana` starts `la mañana`, the
/// morning, and `antes`, or `de`/`del` right after it, links a counted
/// length to the timestamp it moves (`3 días antes de
/// 2026-07-14T15:00`), so the walk crosses them to reach the length.
pub(crate) fn es_walk_crossing(text: &str, starts: &[u32], ends: &[u32], lo: usize, i: usize) -> bool {
    let word = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default();
    if word(lo - 1).eq_ignore_ascii_case("antes") {
        return true;
    }
    // `u` joins two counts before an o sound (`7 u 8 días antes de`,
    // `siete u 8 días antes de`), as `o` does: the window keeps the
    // first count, spelled or in digits, so the span stays whole.
    if lo >= 2
        && word(lo - 1).eq_ignore_ascii_case("u")
        && (word(lo - 2).bytes().all(|b| b.is_ascii_digit())
            || with_lowercase(word(lo - 2), crate::lang_model::is_es_cardinal_word))
    {
        return true;
    }
    // A spelled count opens a span its joiner closes (`siete u 8 días`,
    // `siete o 8 días`): keep it in the window so the grammar sees the
    // span whole. A cardinal before an ordinary time word (`una mañana`)
    // stays outside, as it always did.
    if lo < i && with_lowercase(word(lo - 1), crate::lang_model::is_es_cardinal_word) {
        return with_lowercase(word(lo), |w| matches!(w, "a" | "o" | "ó" | "u" | "y"));
    }
    (lo >= 2
        && (word(lo - 1).eq_ignore_ascii_case("de") || word(lo - 1).eq_ignore_ascii_case("del"))
        && word(lo - 2).eq_ignore_ascii_case("antes"))
        || (lo == i
            && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
            && with_lowercase(word(lo - 1), is_es_determiner)
            && with_lowercase(word(i), |w| compose_es_accents(w) == "mañana"))
}

/// One past the day of an ISO calendar date when a window stops on its
/// month. A window that reaches only `2026-02` of `después de el
/// 2026-02-30` would read the month and leave the day out. The day can
/// carry the start of the clock in one token (`2026-07-14T15`), as the
/// tokenizer keeps the `T` inside it.
pub(crate) fn finish_iso_date(text: &str, starts: &[u32], ends: &[u32], hi: usize) -> usize {
    let digits = |i: usize, lens: &[usize]| {
        let s = text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
        lens.contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
    };
    let dash = |i: usize| &text[ends[i] as usize..starts[i + 1] as usize] == "-";
    let day_clock = |i: usize| {
        let s = text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
        let day = s.split_once('T').map_or(s, |(day, _)| day);
        !day.is_empty() && day.len() <= 2 && day.bytes().all(|b| b.is_ascii_digit())
    };
    let ends_on_month = hi >= 2 && hi < starts.len() && digits(hi - 2, &[4]) && dash(hi - 2) && digits(hi - 1, &[1, 2]);
    if ends_on_month && dash(hi - 1) && day_clock(hi) {
        // The day opens the clock (`14T15`): own the minutes, seconds and
        // zone after it, as a window ending on the day and hour does.
        return finish_timestamp_minutes(text, starts, ends, hi + 1).unwrap_or(hi + 1);
    }
    if ends_on_month && dash(hi - 1) && digits(hi, &[1, 2]) {
        return hi + 1;
    }
    // A window ending on the day and hour of an extended timestamp owns
    // the minutes after the colon (`2026-07-14T15`), so the literal the
    // grammar reads outside the chart stays whole and a counted length
    // before it moves one instant (#4759).
    finish_timestamp_minutes(text, starts, ends, hi).unwrap_or(hi)
}

/// The token index a window gains when it ends on the day and hour of
/// an extended timestamp (`2026-07-14T15`): the minutes after the
/// colon belong to the literal, so the grammar reads the timestamp
/// whole and a counted length before it moves one instant. `None`
/// leaves the window end as it was.
pub(crate) fn finish_timestamp_minutes(text: &str, starts: &[u32], ends: &[u32], hi: usize) -> Option<usize> {
    let token = |i: usize| text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
    let digits = |i: usize, len: usize| {
        let s = token(i);
        s.len() == len && s.bytes().all(|b| b.is_ascii_digit())
    };
    let dash = |i: usize| text.get(ends[i] as usize..starts[i + 1] as usize) == Some("-");
    let prefix = hi >= 3 && hi < starts.len() && digits(hi - 3, 4) && dash(hi - 3) && digits(hi - 2, 2) && dash(hi - 2);
    if !prefix {
        return None;
    }
    let day_clock = token(hi - 1).as_bytes();
    (day_clock.len() == 5
        && day_clock[2] == b'T'
        && day_clock[..2].iter().chain(&day_clock[3..]).all(u8::is_ascii_digit)
        && text.get(ends[hi - 1] as usize..starts[hi] as usize) == Some(":")
        && (digits(hi, 2) || zulu_minutes(text, starts, ends, hi)))
    .then(|| finish_timestamp_tail(text, starts, ends, hi + 1))
}

/// Whether token `i` is two minute digits carrying a glued zone letter
/// (`00Z`): the minute field with its zone in one token.
fn zulu_minutes(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    text.get(starts[i] as usize..ends[i] as usize)
        .is_some_and(|s| s.len() == 3 && s[..2].bytes().all(|b| b.is_ascii_digit()) && s.ends_with(['Z', 'z']))
}

/// One past the seconds, the fraction and the zone after the minutes of
/// an extended timestamp (`:30`, `:30.123`, `:30Z`, `+02:00`, `-0500`),
/// so a window that owns the minutes owns the rest of the literal too.
fn finish_timestamp_tail(text: &str, starts: &[u32], ends: &[u32], mut end: usize) -> usize {
    let n = starts.len();
    let token = |i: usize| text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
    let gap = |i: usize| text.get(ends[i - 1] as usize..starts[i] as usize).unwrap_or_default();
    let digits = |s: &str, len: usize| s.len() == len && s.bytes().all(|b| b.is_ascii_digit());
    let all_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let zulu = |s: &str| s.strip_suffix(['Z', 'z']).is_some_and(all_digits);
    // The seconds, alone or with their fraction and zone in the same token.
    let seconds = |s: &str| {
        let s = s.strip_suffix(['Z', 'z']).unwrap_or(s);
        let (whole, fraction) = s.split_once(['.', ',']).unwrap_or((s, "0"));
        digits(whole, 2) && all_digits(fraction)
    };
    if end < n && gap(end) == ":" && seconds(token(end)) {
        end += 1;
        if token(end - 1).ends_with(['Z', 'z']) {
            return end;
        }
        if end < n && matches!(gap(end), "." | ",") && (all_digits(token(end)) || zulu(token(end))) {
            end += 1;
            if zulu(token(end - 1)) {
                return end;
            }
        }
    }
    if end < n && matches!(gap(end), "+" | "-") {
        if digits(token(end), 4) {
            return end + 1;
        }
        if digits(token(end), 2) {
            return end + 1 + usize::from(end + 1 < n && gap(end + 1) == ":" && digits(token(end + 1), 2));
        }
    }
    end
}
