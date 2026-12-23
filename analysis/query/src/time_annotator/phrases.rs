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
    // Dispatch on length first: only `moment`, `present` and `time` end a phrase.
    match text[starts[k] as usize..ends[k] as usize].len() {
        6 => at(k, "moment") && k >= 2 && at(k - 1, "the") && at(k - 2, "at"),
        7 => at(k, "present") && k >= 1 && at(k - 1, "at"),
        4 => {
            at(k, "time")
                && ((k >= 2 && at(k - 1, "this") && at(k - 2, "at"))
                    || (k >= 3 && at(k - 1, "present") && at(k - 2, "the") && at(k - 3, "at")))
        }
        _ => false,
    }
}

/// Whether token `k` sits in an English present phrase, so a window
/// keeps it with the phrase: `right` before `now` (the English
/// counterpart of `mismo` after `ahora`), `present` in `at the present
/// time`, or the phrase's last word.
pub(super) fn in_present_phrase(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let at = |j: usize, w: &str| word_at(text, starts, ends, j, w);
    // Dispatch on length first, as in `present_phrase_end`: `right` is the
    // only five-letter member and `present` the only seven-letter one.
    match text[starts[k] as usize..ends[k] as usize].len() {
        5 => at(k, "right") && k + 1 < starts.len() && at(k + 1, "now"),
        7 => at(k, "present") && ((k >= 1 && at(k - 1, "at")) || (k >= 2 && at(k - 1, "the") && at(k - 2, "at"))),
        4 | 6 => present_phrase_end(text, starts, ends, k),
        _ => false,
    }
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

/// Whether a window ending in a present phrase has a token after it the
/// grammar must check, so the common-phrase cache (which stores the bare
/// phrase) cannot serve it: `at present value` is no present. Mirrors the
/// present-phrase part of `peeks_after_guarded_suffix`.
pub(super) fn cache_must_peek(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    tok_lo: usize,
    tok_hi: usize,
    n: usize,
) -> bool {
    tok_hi < n
        && tok_hi >= tok_lo + 2
        && (present_phrase_end(text, starts, ends, tok_hi - 1) || at_the_minute_end(text, starts, ends, tok_hi - 1))
}

/// English tails the window keeps with the word before them: the
/// `time` of `night-time`, which is one part of the day as the document
/// grammar reads it, and the possessive quarter a possessive year heads.
pub(super) fn english_tail(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
    // Only a hyphen that touches `night` or `time` joins them, the
    // same test the grammar's night-time rule uses: a free-standing
    // dash (`night - time`) keeps `time` out of the window, so a
    // length moved from the night is not split in two.
    let joins = |night: usize| {
        let between = &text[ends[night] as usize..starts[k] as usize];
        between.split_once('-').is_some_and(|(before, after)| {
            (before.is_empty() || after.is_empty())
                && before.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
                && after.chars().all(char::is_whitespace)
        })
    };
    let night_time = word(k, "time")
        && ((k > 0 && word(k - 1, "night") && joins(k - 1)) || (k > 1 && word(k - 2, "night") && joins(k - 2)));
    night_time || crate::possessive::ends_counted_quarter(text, starts, ends, k)
}

/// Whether token `k` beside a cached phrase changes its reading: a
/// modifier or a holiday name, or the `time` of `night-time`, which is
/// one part of the day and not the cached `tomorrow night`.
pub(super) fn changes_cached(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    k: usize,
    trig_hi: usize,
    spanish: bool,
) -> bool {
    let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
    crate::holiday_window::changes_cached(text, starts, ends, k, spanish)
        || (!spanish && trig_hi > 0 && word(k, "time") && word(trig_hi - 1, "night"))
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
