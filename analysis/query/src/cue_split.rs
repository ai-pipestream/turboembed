//! Splitting a time window before a relation cue that follows a day range.

use crate::lang_model::{is_despues, with_lowercase};

/// Splits a window before a relation cue that follows a day range
/// (`monday to friday as late as 3pm`, `del lunes al viernes a partir de
/// las 3`), so the range and the cue each get a filter, as `no later than`
/// does. In one window the grammar reads the range's last day with the cue
/// (`friday as late as 3pm`) and leaves the range's start alone (`from
/// monday`): two filters that no instant satisfies.
pub(crate) fn split_before_cues<'t>(
    windows: Vec<(usize, usize, usize, usize)>,
    token: impl Fn(usize) -> &'t str,
    is_trig: &[bool],
    spanish: bool,
) -> Vec<(usize, usize, usize, usize)> {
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
    let connectors: &[&str] = if spanish { &["al", "a", "hasta"] } else { &["to", "through", "thru", "till", "until"] };
    // The `a` of a cue (`a partir de`, `posterior a`, `anterior al`) is
    // not the `a` of a range.
    let connector = |j: usize, hi: usize| {
        is(j, connectors) && !cue_at(j, hi) && !(spanish && is(j - 1, &["posterior", "anterior"]))
    };
    let triggers = |lo: usize, hi: usize| {
        let first = (lo..hi).find(|&x| is_trig[x]).unwrap_or(lo);
        (first, (lo..hi).rev().find(|&x| is_trig[x]).map_or(first + 1, |x| x + 1))
    };
    let mut out = Vec::with_capacity(windows.len());
    for (lo, hi, trig_lo, trig_hi) in windows {
        let cut = (lo + 1..hi).find(|&k| {
            cue_at(k, hi) && (lo + 1..k).any(|j| connector(j, hi) && (lo..j).any(timeish) && (j + 1..k).any(timeish))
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
