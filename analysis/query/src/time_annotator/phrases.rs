use super::*;

fn word_at(text: &str, starts: &[u32], ends: &[u32], k: usize, w: &str) -> bool {
    text[starts[k] as usize..ends[k] as usize].eq_ignore_ascii_case(w)
}

/// Whether token `k` ends an English present phrase the grammar reads
/// as `now` (`at the moment`, `at present`, `at this time`, `at the
/// present time`). No word of these opens a window on its own, so the
/// last word triggers one, as `ahora` does for `ahora mismo`.
pub(super) fn present_phrase_end(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let at = |j: usize, w: &str| word_at(text, starts, ends, j, w);
    (at(k, "moment") && k >= 2 && at(k - 1, "the") && at(k - 2, "at"))
        || (at(k, "present") && k >= 1 && at(k - 1, "at"))
        || (at(k, "time")
            && ((k >= 2 && at(k - 1, "this") && at(k - 2, "at"))
                || (k >= 3 && at(k - 1, "present") && at(k - 2, "the") && at(k - 3, "at"))))
}

/// Whether token `k` sits in an English present phrase, so a window
/// keeps it with the phrase: `right` before `now` (the English
/// counterpart of `mismo` after `ahora`), `present` in `at the present
/// time`, or the phrase's last word.
pub(super) fn in_present_phrase(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    present_phrase_end(text, starts, ends, k)
        || (word_at(text, starts, ends, k, "right")
            && k + 1 < starts.len()
            && word_at(text, starts, ends, k + 1, "now"))
        || (word_at(text, starts, ends, k, "present")
            && k >= 2
            && word_at(text, starts, ends, k - 1, "the")
            && word_at(text, starts, ends, k - 2, "at"))
}

/// Whether token `k` is the `right` of a `right now` whose `now` opens
/// the window at `next`: the phrase is one point, not the cached `now`.
pub(super) fn right_before_now(text: &str, starts: &[u32], ends: &[u32], k: usize, next: usize) -> bool {
    k + 1 == next && word_at(text, starts, ends, k, "right") && word_at(text, starts, ends, next, "now")
}

/// Whether token `k` ends `at the minute`, the one present phrase its
/// own last word opens a window for.
fn at_the_minute_end(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let at = |j: usize, w: &str| word_at(text, starts, ends, j, w);
    k >= 2 && at(k, "minute") && at(k - 1, "the") && at(k - 2, "at")
}

/// Whether a non-Spanish window ending in a guarded suffix (`or
/// earlier`, `or later`, a glued bound), in `of` or in a present
/// phrase (`at present value` is no present, nor is `at the minute
/// when it starts`) is parsed one token past its end, so the grammar
/// can check what follows.
pub(super) fn peeks_after_guarded_suffix(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    tok_lo: usize,
    tok_hi: usize,
    n: usize,
) -> bool {
    let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default();
    tok_hi < n
        && tok_hi >= tok_lo + 2
        && (with_lowercase(token(tok_hi - 2), |connector| {
            with_lowercase(token(tok_hi - 1), |suffix| {
                connector == "or" && (matches!(suffix, "earlier" | "later") || glued_bound_suffix(suffix))
            })
        }) || with_lowercase(token(tok_hi - 1), |word| word == "of")
            || present_phrase_end(text, starts, ends, tok_hi - 1)
            || at_the_minute_end(text, starts, ends, tok_hi - 1))
}

pub(super) fn build_common_phrases(
    inner: &TimeAnnotator,
    phrases: &'static [&'static str],
    reference: Option<DateTime>,
) -> (Box<[(u32, u32)]>, Times) {
    let mut ranges = Vec::with_capacity(phrases.len());
    let mut out = Times::new(turbo_analysis::ViewId::SOURCE);
    for &p in phrases {
        let start = out.spans.len() as u32;
        let times = inner.find(p, turbo_analysis::ViewId::SOURCE, reference);
        for (ix, _) in times.spans.iter() {
            out.push(times.get(ix));
        }
        let end = out.spans.len() as u32;
        ranges.push((start, end));
    }
    (ranges.into_boxed_slice(), out)
}

impl QueryTimeAnnotator {
    pub(super) fn build(
        mut inner: TimeAnnotator,
        reference: Option<DateTime>,
        phrases: &'static [&'static str],
        is_spanish: bool,
    ) -> Self {
        inner = inner.with_inclusive_end_day();
        if let Some(r) = reference {
            inner = inner.with_reference(r);
        }
        let (phrase_ranges, common_phrases) = build_common_phrases(&inner, phrases, reference);
        let salt = (phrases.len() as u64) | if is_spanish { 0x8000 } else { 0 };
        let config_hash = inner.config_hash() ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            triggers: inner.day_range_triggers(),
            inner,
            reference,
            phrases,
            phrase_ranges,
            common_phrases,
            is_spanish,
            und_as_english: false,
            config_hash,
        }
    }
}
