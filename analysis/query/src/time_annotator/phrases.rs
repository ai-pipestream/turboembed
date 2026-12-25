use super::*;

/// Bytes of the longest English common phrase.
const LONGEST_EN_PHRASE: usize = {
    let (mut longest, mut i) = (0, 0);
    while i < COMMON_EN_TIME_PHRASES.len() {
        if COMMON_EN_TIME_PHRASES[i].len() > longest {
            longest = COMMON_EN_TIME_PHRASES[i].len();
        }
        i += 1;
    }
    longest
};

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

/// Whether a non-Spanish window ending in `of` or in a present phrase
/// (`at present value` is no present, nor is `at the minute when it
/// starts`) is parsed one token past its end, so the grammar can check
/// what follows.
pub(super) fn peeks_after_present(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    tok_lo: usize,
    tok_hi: usize,
    n: usize,
) -> bool {
    tok_hi < n && tok_hi >= tok_lo + 2 && word_at(text, starts, ends, tok_hi - 1, "of")
        || cache_must_peek(text, starts, ends, tok_lo, tok_hi, n)
}

/// Whether a window ending in a present phrase has a token after it the
/// grammar must check, so the common-phrase cache (which stores the bare
/// phrase) cannot serve it: `at present value` is no present. Mirrors the
/// present-phrase part of `peeks_after_present`.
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
    /// The precomputed mentions of an English query that is one common
    /// phrase and nothing else (`at the moment`), so it needs no window.
    pub(super) fn whole_phrase(&self, text: &str, view: turbo_analysis::ViewId) -> Option<Times> {
        if self.is_spanish || text.len() > LONGEST_EN_PHRASE {
            return None;
        }
        let idx = with_lowercase(text, |lower| self.phrases.binary_search(&lower).ok())?;
        let (start, end) = self.phrase_ranges[idx];
        let mut times = Times::new(view);
        for raw in start..end {
            times.push(self.common_phrases.get(Ix::new(raw)));
        }
        Some(times)
    }

    pub fn english(reference: Option<DateTime>) -> Self {
        Self::build(TimeAnnotator::english_for_queries(), reference, COMMON_EN_TIME_PHRASES, false)
    }

    pub fn spanish(reference: Option<DateTime>) -> Self {
        Self::build(TimeAnnotator::spanish_for_queries(), reference, COMMON_ES_TIME_PHRASES, true)
    }

    pub fn with_und_as_english(mut self) -> Self {
        if !self.und_as_english {
            self.config_hash ^= 0x0075_6e64_5f65_6e67;
        }
        self.und_as_english = true;
        self
    }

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
            spanish_default: false,
            config_hash,
        }
    }

    /// Whether another language reads the mention at `start..end` otherwise. A
    /// bare `T3` is a quarter in a Spanish query only. A sign and a dotted
    /// figure (`> 3.10`) is a month and a day in English; in a Spanish
    /// query it is the clock 3:10, or a version after a word of prose, and
    /// the Spanish reader decides which. A time inside a Spanish bound whose
    /// negation bars it (`9:30` in `nunca antes de 9:30`) is no English time
    /// either.
    pub(super) fn read_by_another_language(
        &self,
        text: &str,
        starts: &[u32],
        ends: &[u32],
        start: u32,
        end: u32,
    ) -> bool {
        let mention = &text[start as usize..end as usize];
        if self.is_spanish {
            return !self.spanish_default && lone_t_quarter(mention);
        }
        let figure = mention.trim_start_matches(|c: char| !c.is_alphanumeric());
        self.spanish_default && figure.len() < mention.len() && crate::clock_window::dotted_hour(figure)
            || super::peeks::in_barred_bound(
                text,
                starts,
                ends,
                ends.partition_point(|&e| e <= start),
                self.spanish_default,
            )
    }

    /// Read a query as a Spanish-default one: the Spanish reader takes a
    /// bare `T3` as a quarter, which is free text under any other default
    /// unless a year sits beside it, and the English reader leaves a sign
    /// and a dotted figure to the Spanish one.
    pub fn with_spanish_default(mut self) -> Self {
        if !self.spanish_default {
            self.config_hash ^= 0x0073_7061_5f64_6566;
        }
        self.spanish_default = true;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A phrase alone skips the window; a trailing space sends the same
    /// words through it. Both give the same filters, in any case.
    #[test]
    fn a_phrase_alone_reads_as_it_does_through_its_window() {
        let reference = crate::Date::new(2026, 7, 14).unwrap();
        for language in ["en", "nl"] {
            let builder = crate::OnePassQueryAnalyzer::builder().with_default_language(language);
            let analyzer = builder.with_reference_date(reference).build().unwrap();
            for phrase in COMMON_EN_TIME_PHRASES {
                assert!(phrase.len() <= LONGEST_EN_PHRASE, "{phrase}");
                for alone in [phrase.to_string(), phrase.to_uppercase()] {
                    let (short, windowed) =
                        (analyzer.analyze(&alone).unwrap(), analyzer.analyze(&format!("{alone} ")).unwrap());
                    assert_eq!(short.filters.len(), 1, "{language}: {alone}: {:?}", short.filters);
                    assert_eq!(short.filters, windowed.filters, "{language}: {alone}");
                }
            }
        }
    }
}
