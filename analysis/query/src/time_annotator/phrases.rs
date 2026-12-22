use super::*;

/// `night-time` is one part of the day, as the document grammar reads it.
pub(super) fn night_time_tail(text: &str, starts: &[u32], ends: &[u32], k: usize, is_spanish: bool) -> bool {
    let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
    !is_spanish
        && word(k, "time")
        && ((k > 0 && word(k - 1, "night"))
            || (k > 1 && &text[starts[k - 1] as usize..ends[k - 1] as usize] == "-" && word(k - 2, "night")))
}

/// `night-time` is one part of the day, not the cached `tomorrow night`.
pub(super) fn night_time_changes_cached(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    k: usize,
    trig_hi: usize,
    is_spanish: bool,
) -> bool {
    !is_spanish
        && trig_hi > 0
        && text[starts[k] as usize..ends[k] as usize].eq_ignore_ascii_case("time")
        && text[starts[trig_hi - 1] as usize..ends[trig_hi - 1] as usize].eq_ignore_ascii_case("night")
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
