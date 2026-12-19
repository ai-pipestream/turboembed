//! Trigger-gated query wrapper around [`turbo_grammar::TimeAnnotator`].

use turbo_analysis::{Annotator, Error, Ix, Refs, Span, View};
use turbo_analysis_layers::{DateTime, DocumentDate, Language, TimeGrain, Times, Tokens};
use turbo_grammar::TimeAnnotator;
use turbo_grammar::engine::lexer::in_address;

use crate::clock_window::{extend_clock_tail, finish_head, is_clock_qualifier_ctx, joined_keeps_negation};
use crate::lang_model::{
    COMMON_EN_TIME_PHRASES, COMMON_ES_TIME_PHRASES, glued_bound_suffix, is_en_time_trigger, is_es_determiner,
    is_es_time_trigger, is_numeric_time_token, is_time_ctx, is_time_modifier, joined_negation, signed_window_start,
    with_lowercase,
};
use crate::last_verb::is_last_verb_cue;
use crate::spanish_clock::{
    bare_hour_follower_end, clock_article_sign, is_standalone_signed_clock, preceding_clock_sign, signed_window_end,
};

fn build_common_phrases(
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

/// Query wrapper around [`TimeAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash covering both the grammar language and reference [`DateTime`].
pub struct QueryTimeAnnotator {
    inner: TimeAnnotator,
    reference: Option<DateTime>,
    phrases: &'static [&'static str],
    phrase_ranges: Box<[(u32, u32)]>,
    common_phrases: Times,
    is_spanish: bool,
    und_as_english: bool,
    config_hash: u64,
}

impl QueryTimeAnnotator {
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
    fn build(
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

impl Annotator for QueryTimeAnnotator {
    const ID: &'static str = "turbo-query:times";
    /// The source fingerprint of the grammar (with the crates it depends on
    /// by path) and of this crate, set by `build.rs`: it moves with the
    /// wrapped [`TimeAnnotator`] and with the query time window.
    const VERSION: &'static str = env!("TURBO_QUERY_TIME_DIGEST");
    type Reads = (View, Tokens, Option<Language>, Option<DocumentDate>);
    type Writes = (Times,);

    fn annotate(&self, (view, tokens, lang, doc_date): Refs<'_, Self>) -> Result<(Times,), Error> {
        let text = view.text();
        if u32::try_from(text.len()).is_err() {
            return Err(Error::Annotator {
                annotator: Self::ID,
                detail: format!("a text of {} bytes is past the u32 offset range", text.len()),
            });
        }
        let (starts, ends) = tokens.spans.columns();
        let n = starts.len();
        if n == 0 {
            return Ok((Times::new(view.id()),));
        }
        let sole_english = self.is_spanish && lang.is_some_and(|l| l.code.len() == 1 && l.code.get(0) == "eng");
        let english_ago = self.und_as_english && lang.is_some_and(|l| l.code.len() == 1 && l.code.get(0) == "und");
        // Keep bare `ago` out of Spanish windows in English-default und text, except in dates.
        let ago_is_english_at = |idx: usize| {
            english_ago
                && with_lowercase(&text[starts[idx] as usize..ends[idx] as usize], |l| l == "ago")
                && !crate::clock_window::beside_number(text, starts, ends, idx)
        };
        let doc_ref = doc_date.and_then(|d| d.date).map(DateTime::midnight);
        let r = doc_ref.or(self.reference);

        let mut stack_trig = [false; 64];
        let mut heap_trig = Vec::new();
        let is_trig: &mut [bool] = if n <= 64 {
            &mut stack_trig[..n]
        } else {
            heap_trig.resize(n, false);
            &mut heap_trig
        };
        let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
        let approximate = |i: usize| self.is_spanish && crate::spanish_clock::approximate_cue(text, starts, ends, i);
        // Keep `cerca de las dos y media`, but reject `cerca de las dos personas`.
        let approximate_time = |i: usize| {
            if !(i > 0 && approximate(i - 1)) {
                return false;
            }
            // With a minute tail (`dos y media`, `tres menos cuarto`) the
            // token to judge is the one after the tail, not `y` itself.
            let after =
                if i + 3 < n && (word(i + 3, "y") || word(i + 3, "o") || word(i + 3, "menos")) { i + 5 } else { i + 3 };
            after >= n
                || !(word(i + 1, "la") || word(i + 1, "las"))
                || is_es_time_trigger(&text[starts[i + 2] as usize..ends[i + 2] as usize], sole_english)
                || is_time_ctx(text, starts[after] as usize, ends[after] as usize, false)
                || is_clock_qualifier_ctx(text, starts, ends, after, true)
        };
        let is_clock_en_punto = |k: usize| {
            k >= 2
                && word(k, "punto")
                && word(k - 1, "en")
                && (text[starts[k - 2] as usize..ends[k - 2] as usize].parse::<u8>().is_ok_and(|h| h <= 24)
                    || (k >= 3 && (word(k - 3, "la") || word(k - 3, "las"))))
        };
        let mut any_trigger = false;
        for (idx, (&s, &e)) in starts.iter().zip(ends).enumerate() {
            let (s, e) = (s as usize, e as usize);
            let Some(tok) = text.get(s..e) else { continue };
            let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
            let is_currency_num = has_digit && text.as_bytes().get(s.wrapping_sub(1)) == Some(&b'$');
            let num_time =
                !self.is_spanish && !is_currency_num && (is_numeric_time_token(text, s, e) || (n <= 6 && has_digit));
            let ago_is_english = ago_is_english_at(idx);
            // A token inside a web address opens no window, as the document lexer reads none there.
            let trig = !turbo_grammar::engine::lexer::in_address(text, s, e)
                && if self.is_spanish {
                    (!ago_is_english
                        && (is_es_time_trigger(tok, sole_english)
                            || crate::clock_window::spelled_day_after_clock(text, starts, ends, idx, sole_english)
                            || joined_negation(tok).is_some_and(|at| is_es_time_trigger(&tok[at..], sole_english))))
                        || crate::spanish_clock::spaced_hour(text, starts, ends, idx)
                        || crate::clock_window::spelled_meridiem_hour(text, starts, ends, idx)
                        || crate::spanish_clock::joined_hour(tok)
                        || (has_digit && crate::clock_window::dotted_hour(tok))
                        || crate::spanish_clock::glued_hour_unit(tok)
                        || crate::spanish_clock::hour_unit_half(text, starts, ends, idx)
                        || crate::spanish_clock::clock_half(text, starts, ends, idx, sole_english)
                        || crate::spanish_clock::range_hour(text, starts, ends, idx)
                        || approximate_time(idx)
                        || is_clock_en_punto(idx)
                        || crate::clock_window::bare_decade(text, starts, ends, idx)
                        || (has_digit && is_standalone_signed_clock(text, starts, ends, idx))
                        || crate::clock_window::spelled_clock_after_day(text, starts, ends, is_trig, idx)
                        || crate::clock_window::slash_day_trigger(text, starts, ends, idx)
                        || (tok.ends_with(['h', 'H'])
                            && crate::spanish_clock::hour_abbreviation(text, starts, ends, idx))
                } else {
                    num_time
                        || is_en_time_trigger(tok)
                        || crate::possessive::heads_counted_quarter(text, starts, ends, idx)
                };
            any_trigger |= trig;
            is_trig[idx] = trig;
        }
        if !any_trigger {
            return Ok((Times::new(view.id()),));
        }

        // The word right after a signed `la` or `las` can spell the hour.
        let after_signed_article = |i: usize| self.is_spanish && preceding_clock_sign(text, starts, ends, i).is_some();
        let mut windows: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, &trigger) in is_trig.iter().enumerate() {
            if !trigger {
                continue;
            }
            let (mut lo, mut hi) = (i, i + 1);
            let token = |k: usize| &text[starts[k] as usize..ends[k] as usize];
            let in_time_context = |k: usize| {
                if turbo_grammar::engine::lexer::in_address(text, starts[k] as usize, ends[k] as usize) {
                    return false;
                }
                // A bare English ago stays free text: no neighbour's window may carry it to the Spanish grammar.
                if ago_is_english_at(k) {
                    return false;
                }
                // Bare `final de ...` can start a time phrase. Within a search, `a final`, `al final`,
                // `del final`, or `el final` introduces the time noun.
                if self.is_spanish
                    && k > 0
                    && token(k).eq_ignore_ascii_case("final")
                    && !with_lowercase(token(k - 1), |w| matches!(w, "a" | "al" | "del" | "el"))
                {
                    return false;
                }
                // Keep the hour in the window so its qualifiers and units
                // can join it, including a spelled hour before `en punto`
                // (`a las tres en punto de la tarde`).
                is_time_ctx(text, starts[k] as usize, ends[k] as usize, is_trig[k])
                    || crate::holiday_window::in_phrase(text, starts, ends, k, self.is_spanish)
                    || (approximate(k) && approximate_time(k + 1))
                    || after_signed_article(k)
                    || (self.is_spanish && k > 0 && word(k, "mismo") && word(k - 1, "ahora"))
                    || (!self.is_spanish && crate::possessive::ends_counted_quarter(text, starts, ends, k))
                    || (self.is_spanish && crate::roman::numeral_after_siglo(text, starts, ends, k))
                    || (self.is_spanish
                        && k > 0
                        && k + 2 < n
                        && (word(k - 1, "la") || word(k - 1, "las"))
                        && is_clock_en_punto(k + 2))
                    || self.is_spanish
                        && k > 0
                        && crate::lang_model::is_es_business_day_qualifier(token(k - 1), token(k))
            };
            while lo > 0
                && i - lo < 4
                && (in_time_context(lo - 1)
                    // A determiner before `mañana` starts `la mañana`, the morning.
                    || (self.is_spanish
                        && lo == i
                        && !turbo_grammar::engine::lexer::in_address(
                            text,
                            starts[lo - 1] as usize,
                            ends[lo - 1] as usize,
                        )
                        && with_lowercase(token(lo - 1), is_es_determiner)
                        && with_lowercase(token(i), |word| word == "mañana")))
            {
                lo -= 1;
            }
            // Keep the move before a long head (`en por lo menos 3 días`).
            if crate::move_head::move_word_before_head(token, lo, i) {
                lo -= 1;
            }
            // A Spanish window stopped by its reach in the middle of a
            // clock (`en punto de la tarde`) goes back to the clock's hour.
            let reach = finish_head(self.is_spanish, text, starts, ends, &mut lo, i, &in_time_context);
            // Keep a relation attached to a time phrase at the window boundary.
            if lo > 0
                && reach == Some(i - lo)
                && !in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
                && with_lowercase(token(lo - 1), |w| is_time_modifier(w) && (w != "final" || in_time_context(lo - 1)))
            {
                lo -= 1;
            }
            lo = crate::clock_window::extend_less_than(text, starts, ends, lo);
            if self.is_spanish {
                lo = crate::clock_window::extend_menos_head(text, starts, ends, lo);
            } else {
                // The connector can land inside the window or just before it.
                for connector in [lo, lo.saturating_sub(1)] {
                    if connector > 0
                        && !in_address(text, starts[connector] as usize, ends[connector] as usize)
                        && !in_address(text, starts[connector - 1] as usize, ends[connector - 1] as usize)
                        && with_lowercase(token(connector), |w| match w {
                            "than" => {
                                with_lowercase(token(connector - 1), |w| matches!(w, "earlier" | "later" | "greater"))
                            }
                            "to" => token(connector - 1).eq_ignore_ascii_case("prior"),
                            _ => false,
                        })
                    {
                        lo = connector - 1;
                        break;
                    }
                }
                // `no less` and `no more` without `than` head a duration
                // as one cue, and the grammar needs the `no` to see it.
                // The two words can be spaced or joined by a hyphen or
                // an invisible separator, in one token or in three.
                if lo > 0 {
                    let is_sep =
                        |k: usize| token(k).chars().all(|c| matches!(c, '-' | '\u{200b}' | '\u{2060}' | '\u{feff}'));
                    let word_at = if with_lowercase(token(lo), |w| matches!(w, "less" | "more")) {
                        Some(lo)
                    } else if is_sep(lo)
                        && lo + 1 < n
                        && with_lowercase(token(lo + 1), |w| matches!(w, "less" | "more"))
                    {
                        Some(lo + 1)
                    } else {
                        None
                    };
                    let spaced_no = word_at.is_some_and(|w| {
                        (w + 1 >= n || !token(w + 1).eq_ignore_ascii_case("than"))
                            && token(lo - 1)
                                .trim_end_matches(['-', '\u{200b}', '\u{2060}', '\u{feff}'])
                                .eq_ignore_ascii_case("no")
                            && text[ends[lo - 1] as usize..starts[lo] as usize]
                                .chars()
                                .all(|c| c.is_whitespace() || matches!(c, '-' | '\u{200b}' | '\u{2060}' | '\u{feff}'))
                    });
                    let joined_no = with_lowercase(token(lo - 1), |w| {
                        let parts: Vec<&str> =
                            w.split(['-', '\u{200b}', '\u{2060}', '\u{feff}']).filter(|p| !p.is_empty()).collect();
                        matches!(parts.as_slice(), ["no", "less" | "more"])
                    });
                    if spaced_no || joined_no {
                        lo -= 1;
                    }
                }
                // Keep a verb cue in front of a leading `last` (`will last 2 hours`,
                // `shouldn't last 2 days`) so the grammar reads a duration, not a past range.
                if lo > 0
                    && token(lo).eq_ignore_ascii_case("last")
                    && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
                    && is_last_verb_cue(token(lo - 1), lo.checked_sub(2).map(token))
                    && text[ends[lo - 1] as usize..starts[lo] as usize].chars().all(char::is_whitespace)
                {
                    lo -= 1;
                }
            }
            // Keep the whole head; `no less than` and `no menos de` head a
            // moved point as one cue, like `no fewer than` before them.
            let link = lo + 1 < n && word(lo + 1, if self.is_spanish { "de" } else { "than" });
            let distance = lo > 0
                && (word(lo - 1, "no") || word(lo - 1, "not"))
                && !turbo_grammar::engine::lexer::in_address(text, starts[lo - 1] as usize, ends[lo - 1] as usize)
                && crate::one_pass_temporal::distance_head(token(lo - 1), token(lo), link);
            if distance {
                lo -= 1;
            }
            // A negated head after the move word is read with it.
            lo = crate::move_head::move_word_start(text, starts, ends, lo);
            // A window never ends on a signed article: the grammar must see
            // the hour and the word after it to tell `> las 5` at the end
            // of a clause from `> las 5 personas`. It also crosses `y` or `o`
            // into a following signed `la` or `las` (`lunes > las 3 en punto
            // y < las 5`).
            let signed_article = |k: usize| {
                self.is_spanish && k < n && clock_article_sign(text, starts[k] as usize, ends[k] as usize).is_some()
            };
            let is_conj = |k: usize| word(k, "y") || word(k, "o");
            let joined_signed_bound =
                |k: usize| (is_conj(k) && signed_article(k + 1)) || (k > 0 && is_conj(k - 1) && signed_article(k));
            let year = |k: usize| k < n && token(k).len() == 4 && token(k).bytes().all(|b| b.is_ascii_digit());
            let year_list_year = |k: usize| year(k) && k > 0 && matches!(token(k - 1), "el" | "la" | "año");
            let year_list_article = |k: usize| {
                matches!(token(k), "el" | "la" | "año")
                    && year(k + 1)
                    && (k > 0 && matches!(token(k - 1), "y" | "e" | "o" | "ni")
                        || k >= 3 && token(k - 1) == "o" && token(k - 2) == "/" && token(k - 3) == "y")
            };
            while hi < n
                && (hi - i <= 4
                    || after_signed_article(hi)
                    || joined_signed_bound(hi)
                    || year_list_year(hi)
                    || year_list_article(hi))
                && in_time_context(hi)
            {
                hi += 1;
            }
            // A window stopped by its reach still takes the tail of a
            // clock inside it (`en punto`, a meridiem past the reach).
            if hi == i + 5 {
                hi = extend_clock_tail(text, starts, ends, lo, hi, self.is_spanish);
            }
            hi = crate::clock_window::past_bare_decade(text, starts, ends, hi, self.is_spanish);
            if let Some(last) = windows.last_mut()
                && lo <= last.1
            {
                last.1 = last.1.max(hi);
                last.3 = i + 1;
            } else {
                windows.push((lo, hi, i, i + 1));
            }
        }

        let token = |k: usize| text.get(starts[k] as usize..ends[k] as usize).unwrap_or_default();
        let windows = crate::clock_window::split_before_cues(text, starts, ends, windows, is_trig, self.is_spanish);

        let mut out = Times::new(view.id());
        for (tok_lo, tok_hi, trig_lo, trig_hi) in windows {
            let start = starts[tok_lo] as usize;
            let mut byte_lo = signed_window_start(text, crate::extract::include_fraction(text, start, token(tok_lo)));
            if byte_lo < start && turbo_grammar::engine::lexer::in_address(text, byte_lo, start) {
                byte_lo = start;
            }
            // `o más tarde` sits four tokens after the month: the window opens on `05`, leaving the year behind.
            if byte_lo == start {
                byte_lo = crate::clock_window::include_iso_year(text, byte_lo);
                if self.is_spanish {
                    byte_lo = crate::clock_window::include_word_before_day_range(text, starts, ends, tok_lo);
                }
            }
            // English reads an equals sign as part of a year. An equals
            // sign belonging to a refused comparison stays outside.
            if !self.is_spanish
                && byte_lo == start
                && token(tok_lo).len() == 4
                && token(tok_lo).bytes().all(|b| b.is_ascii_digit())
                && let Some(equals) = turbo_grammar::time::year_equality_prefix(&text[..start])
                && !turbo_grammar::engine::lexer::in_address(text, equals, start)
            {
                byte_lo = equals;
            }
            let mut byte_hi = crate::clock_window::bare_decade_end(text, starts, ends, tok_hi, self.is_spanish);
            // A dotted meridiem may fall just outside the trigger window.
            // Include it so a comma before this clock ends the preceding
            // timestamp instead of becoming a second decimal separator.
            if text.as_bytes()[byte_hi - 1].is_ascii_digit() {
                byte_hi += turbo_grammar::time::meridiem_suffix_len(&text[byte_hi..]);
            }
            // The closing period of a dotted meridiem belongs to the
            // clock, as the document span keeps it (`p. m.`); the window
            // can end right after the m, so the period is added here.
            if text.as_bytes().get(byte_hi) == Some(&b'.') && crate::clock_window::meridiem_ends_at(text, byte_hi) {
                byte_hi += 1;
            }
            // Joined time relations can be negated after parsing, so the grammar
            // gets the relation alone, unless a comparison or negated head needs it.
            let joined_at = |idx: usize| joined_negation(token(idx)).map(|relation| starts[idx] as usize + relation);
            let keeps = |i: usize| joined_at(i).is_some() && !joined_keeps_negation(text, starts, ends, i);
            let joined_lo =
                [Some(tok_lo), tok_lo.checked_sub(1)].into_iter().flatten().find(|&i| keeps(i)).and_then(joined_at);
            let sub_text = &text[byte_lo..byte_hi];
            let cached = (doc_ref.is_none() && joined_lo.is_none())
                .then(|| {
                    with_lowercase(sub_text, |lower| self.phrases.binary_search(&lower).ok())
                        .map(|idx| (idx, byte_lo as u32))
                        .or_else(|| {
                            let outer_matters = byte_lo < starts[tok_lo] as usize
                                || (tok_lo + 1..tok_hi).any(|k| {
                                    let start = starts[k] as usize;
                                    let sign = signed_window_start(text, start);
                                    sign < start && sign >= ends[k - 1] as usize
                                })
                                || (tok_lo..trig_lo).chain(trig_hi..tok_hi).any(|k| {
                                    let w = &text[starts[k] as usize..ends[k] as usize];
                                    w.bytes().any(|b| b.is_ascii_digit())
                                        || crate::holiday_window::changes_cached(text, starts, ends, k, self.is_spanish)
                                        // `la mañana` is the morning, not the cached tomorrow.
                                        || self.is_spanish && k + 1 == trig_lo && with_lowercase(w, is_es_determiner)
                                        // `will last ...` is a verb + duration, not a cached past range.
                                        || (!self.is_spanish
                                            && k + 1 == trig_lo
                                            && token(trig_lo).eq_ignore_ascii_case("last")
                                            && is_last_verb_cue(w, k.checked_sub(1).map(token)))
                                });
                            (!outer_matters).then(|| {
                                let (t_lo, t_hi) = (starts[trig_lo] as usize, ends[trig_hi - 1] as usize);
                                with_lowercase(&text[t_lo..t_hi], |lower| self.phrases.binary_search(&lower).ok())
                                    .map(|idx| (idx, t_lo as u32))
                            })?
                        })
                })
                .flatten();
            if let Some((idx, offset)) = cached {
                let (p_start, p_end) = self.phrase_ranges[idx];
                for raw_ix in p_start..p_end {
                    let mut m = self.common_phrases.get(Ix::new(raw_ix));
                    m.span = Span::new(m.span.start + offset, m.span.end + offset);
                    out.push(m);
                }
                continue;
            }
            let mut find_lo = tok_lo;
            if find_lo + 1 == trig_lo
                && signed_window_start(text, starts[trig_lo] as usize) == starts[trig_lo] as usize
                && text[starts[find_lo] as usize..ends[find_lo] as usize].eq_ignore_ascii_case("on")
                && text.as_bytes()[starts[trig_lo] as usize].is_ascii_alphabetic()
                && (trig_lo + 1 >= tok_hi
                    || !text[starts[trig_lo + 1] as usize..ends[trig_lo + 1] as usize].eq_ignore_ascii_case("of"))
            {
                find_lo = trig_lo;
            }
            let offset = match joined_lo {
                Some(start) => start as u32,
                None if find_lo == tok_lo => byte_lo as u32,
                None => starts[find_lo],
            };
            // `Siguientes` already opens a time window. Its event can
            // start just outside the window in `siguientes a la cirugía`.
            let event_anchor = self.is_spanish
                && (tok_lo..tok_hi).rev().take(3).any(|i| {
                    i > tok_lo
                        && (word(i, "siguiente") || word(i, "siguientes"))
                        && (word(i - 1, "h") || word(i - 1, "hora") || word(i - 1, "horas"))
                });
            // A signed Spanish window is parsed a word past its end, and
            // a guarded `or earlier` / `or later` suffix lets the grammar
            // check the source token after it.
            let ends_in_h = word(tok_hi - 1, "h") || crate::spanish_clock::joined_hour(token(tok_hi - 1));
            let half_tail = if tok_hi > tok_lo + 1 && (word(tok_hi - 1, "de") || word(tok_hi - 1, "del")) {
                tok_hi - 1
            } else {
                tok_hi
            };
            let ends_in_hour_half = half_tail >= tok_lo + 3
                && crate::spanish_clock::folded_word_eq(token(half_tail - 1), "media")
                && word(half_tail - 2, "y")
                && crate::spanish_clock::hour_unit(token(half_tail - 3));
            let half_noun = if self.is_spanish {
                crate::spanish_clock::hour_half_noun_end(text, starts, ends, tok_lo, tok_hi)
            } else {
                tok_hi
            };
            let day_peek = self.is_spanish && crate::clock_window::peek_after_day(text, starts, ends, tok_lo, tok_hi);
            let century_peek = self.is_spanish && crate::roman::peek_after_century(text, starts, ends, tok_lo, tok_hi);
            let peek_only = day_peek || century_peek;
            let parse_end = if peek_only {
                ends[tok_hi] as usize
            } else if half_noun > tok_hi {
                // Show the grammar `de la cirugía` without opening its own filter.
                ends[half_noun - 1] as usize
            } else if self.is_spanish && (ends_in_h || ends_in_hour_half) {
                // The next two words can make this a duration: `tras la
                // dosis`, `diarias` or `luego de`. Keep the original window
                // for emission so the extra context cannot add a filter.
                ends.get(tok_hi + 1).map_or(text.len(), |&end| end as usize)
            } else if self.is_spanish
                && let Some(end) = signed_window_end(text, sub_text, starts, ends, tok_lo, tok_hi)
            {
                end
            } else if event_anchor || self.is_spanish && (word(tok_hi - 1, "hora") || word(tok_hi - 1, "horas")) {
                ends.get(tok_hi + 1).map_or(text.len(), |&end| end as usize)
            } else if !self.is_spanish
                && tok_hi < n
                && tok_hi >= tok_lo + 2
                && with_lowercase(token(tok_hi - 2), |connector| {
                    with_lowercase(token(tok_hi - 1), |suffix| {
                        connector == "or" && (matches!(suffix, "earlier" | "later") || glued_bound_suffix(suffix))
                    })
                })
            {
                ends[tok_hi] as usize
            } else if self.is_spanish
                && let Some(end) = bare_hour_follower_end(text, starts, ends, tok_hi)
            {
                // The grammar decides `a las 2 personas` from the next word.
                end
            } else {
                byte_hi
            };
            // Keep a closing bracket paired with a leading angle sign.
            let parse_end = parse_end + turbo_grammar::time::comparison_suffix_len(&text[parse_end..]);
            let mut emit = |times: &Times, ix: Ix<Times>, from: u32| {
                let mut m = times.get(ix);
                let (start, end) = (m.span.start + from, m.span.end + from);
                // A Spanish clock may extend into the extra word (p. m.).
                if (if self.is_spanish && !peek_only { start >= byte_hi as u32 } else { end as usize > byte_hi })
                    || (m.grain == TimeGrain::Week && crate::clock_window::splits_dutch_week(text, starts, ends, end))
                    || crate::holiday_window::dropped_by_weekend(&m, text, starts, ends, start, end)
                {
                    return;
                }
                m.span = Span::new(start, end);
                out.push(m);
            };
            let find = |input: &str| self.inner.find(input, view.id(), r);
            let mut sub = crate::move_head::find_comparisons(&text[offset as usize..parse_end], find);
            if !self.is_spanish {
                let window = Span::new(offset, parse_end as u32);
                sub = crate::possessive::separate_duration(text, starts, ends, window, &sub, find).unwrap_or(sub);
            }
            for (ix, span) in sub.spans.iter() {
                let (start, end) = (span.start + offset, span.end + offset);
                if let Some(operand) = crate::one_pass_filters::refused_sign_operand(text, start, end) {
                    // Retry in place, before any later mentions. An unsigned
                    // reading can omit an article ("el lunes" becomes "lunes"); keep right context but emit only within the operand.
                    let plain = self.inner.find(&text[operand as usize..parse_end], view.id(), r);
                    for (i, _) in plain.spans.iter().take_while(|(_, s)| s.end <= end - operand) {
                        emit(&plain, i, operand);
                    }
                } else {
                    emit(&sub, ix, offset);
                }
            }
        }
        Ok((out,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}
