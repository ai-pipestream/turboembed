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
    (lo >= 2
        && (word(lo - 1).eq_ignore_ascii_case("de") || word(lo - 1).eq_ignore_ascii_case("del"))
        && word(lo - 2).eq_ignore_ascii_case("antes"))
        || (lo == i
            && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
            && with_lowercase(word(lo - 1), is_es_determiner)
            && with_lowercase(word(i), |w| compose_es_accents(w) == "mañana"))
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
        && digits(hi, 2))
    .then_some(hi + 1)
}
