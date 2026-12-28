//! Trigger-gated query wrapper around [`turbo_grammar::TimeAnnotator`].

use turbo_analysis::{Annotator, Error, Ix, Refs, Span, View};
use turbo_analysis_layers::{DateTime, DocumentDate, Language, TimeGrain, TimeMention, Times, Tokens};
use turbo_grammar::{TimeAnnotator, engine::lexer::in_address};

use crate::clock_window::{
    extend_clock_tail, finish_head, is_clock_qualifier_ctx, joined_keeps_negation, lone_t_quarter,
};
use crate::lang_model::{
    COMMON_EN_TIME_PHRASES, COMMON_ES_TIME_PHRASES, is_en_time_trigger, is_es_determiner, is_es_time_trigger,
    is_numeric_time_token, is_time_ctx, is_time_modifier, joined_negation, second_article_start, signed_window_start,
    with_lowercase,
};
use crate::last_verb::is_last_verb_cue;
use crate::spanish_clock::{is_standalone_signed_clock, preceding_clock_sign, signed_window_end};

mod day_pairs;
mod peeks;
mod phrases;
pub(crate) use day_pairs::{DutchDayPairs, DutchQueryTime, PairAware, RefusedDays};

/// Query wrapper around [`TimeAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash covering both the grammar language and reference [`DateTime`].
pub struct QueryTimeAnnotator {
    inner: TimeAnnotator,
    triggers: turbo_grammar::times::DayRangeTriggers,
    reference: Option<DateTime>,
    phrases: &'static [&'static str],
    phrase_ranges: Box<[(u32, u32)]>,
    common_phrases: Times,
    is_spanish: bool,
    und_as_english: bool,
    spanish_default: bool,
    config_hash: u64,
}

impl Annotator for QueryTimeAnnotator {
    const ID: &'static str = "turbo-query:times";
    /// The source fingerprint of the grammar (with the crates it depends on
    /// by path) and of this crate, set by `build.rs`: it moves with the
    /// wrapped [`TimeAnnotator`] and with the query time window.
    const VERSION: &'static str = env!("TURBO_QUERY_TIME_DIGEST");
    type Reads = (View, Tokens, Option<Language>, Option<DocumentDate>);
    type Writes = (Times,);

    fn annotate(&self, input: Refs<'_, Self>) -> Result<(Times,), Error> {
        Ok((self.with_day_pairs(input)?.0,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}

impl QueryTimeAnnotator {
    fn windowed(
        &self,
        (view, tokens, lang, doc_date): Refs<'_, Self>,
        evidence: &day_pairs::Collector,
    ) -> Result<Times, Error> {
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
            return Ok(Times::new(view.id()));
        }
        let sole_english = self.is_spanish && lang.is_some_and(|l| l.code.len() == 1 && l.code.get(0) == "eng");
        let english_ago = self.und_as_english && lang.is_some_and(|l| l.code.len() == 1 && l.code.get(0) == "und");
        // Keep English `ago` out of Spanish windows, except in dates: bare in
        // English-default und text, or after an English unit in any profile.
        let ago_is_english_at = |idx: usize| {
            with_lowercase(&text[starts[idx] as usize..ends[idx] as usize], |l| l == "ago")
                && !crate::clock_window::beside_number(text, starts, ends, idx)
                && (english_ago
                    || (self.is_spanish && crate::clock_window::english_unit_before_ago(text, starts, ends, idx)))
        };
        let doc_ref = doc_date.and_then(|d| d.date).map(DateTime::midnight);
        let r = doc_ref.or(self.reference);
        let ref_year = i64::from(r.map(|d| d.date().year()).unwrap_or(1970));
        let spanish_year = crate::clock_window::spanish_year;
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
        let approximate_time = |i: usize, triggers: &[bool]| {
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
                || crate::clock_window::approximate_after_day(text, starts, ends, triggers, i)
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
            let is_currency_num = has_digit
                && (crate::extract::is_currency_adjacent(text, s, e)
                    || crate::extract::follows_bare_priced_fraction(text, s));
            let num_time =
                !self.is_spanish && !is_currency_num && (is_numeric_time_token(text, s, e) || (n <= 6 && has_digit));
            let ago_is_english = ago_is_english_at(idx);
            // A token inside a web address opens no window, as the document lexer reads none there.
            let trig = !turbo_grammar::engine::lexer::in_address(text, s, e)
                && if self.is_spanish {
                    (!ago_is_english
                        && !crate::last_verb::is_modal_may(text, starts, ends, idx)
                        && (is_es_time_trigger(tok, sole_english)
                            || crate::clock_window::spelled_day_after_clock(text, starts, ends, idx, sole_english)
                            || joined_negation(tok).is_some_and(|at| is_es_time_trigger(&tok[at..], sole_english))))
                        || crate::spanish_clock::spaced_hour(text, starts, ends, idx)
                        || crate::clock_window::qualified_hour(text, starts, ends, idx)
                        || crate::spanish_clock::joined_hour(tok)
                        || (has_digit && crate::clock_window::dotted_hour(tok))
                        || (has_digit && crate::spanish_clock::glued_hm_hour(tok))
                        || crate::spanish_clock::glued_hour_unit(tok)
                        || crate::spanish_clock::hour_unit_half(text, starts, ends, idx)
                        || crate::spanish_clock::clock_half(text, starts, ends, idx, sole_english)
                        || crate::spanish_clock::range_hour(text, starts, ends, idx)
                        || approximate_time(idx, is_trig)
                        || (tok.eq_ignore_ascii_case("man\u{303}ana") && approximate(idx + 1))
                        || is_clock_en_punto(idx)
                        || crate::clock_window::bare_decade(text, starts, ends, idx)
                        || (crate::clock_window::quarter_token(tok)
                            && crate::clock_window::quarter_opens(tok, text, starts, ends, idx, self.spanish_default))
                        || (has_digit && !is_currency_num && spanish_year(text, starts, ends, idx, ref_year))
                        || (has_digit && is_standalone_signed_clock(text, starts, ends, idx))
                        || crate::clock_window::article_clock(text, starts, ends, is_trig, idx)
                        || crate::clock_window::slash_day_trigger(text, starts, ends, idx)
                        || (tok.ends_with(['h', 'H'])
                            && crate::spanish_clock::hour_abbreviation(text, starts, ends, idx))
                } else {
                    num_time
                        || is_en_time_trigger(tok)
                        || (idx > 0 && phrases::present_phrase_end(text, starts, ends, idx))
                        || crate::possessive::heads_counted_quarter(text, starts, ends, idx)
                };
            any_trigger |= trig;
            is_trig[idx] = trig;
        }
        if !any_trigger {
            return Ok(Times::new(view.id()));
        }
        if doc_ref.is_none()
            && let Some(times) = self.whole_phrase(text, view.id())
        {
            return Ok(times);
        }
        // The word right after a signed `la` or `las` can spell the hour.
        let after_signed_article = |i: usize| self.is_spanish && preceding_clock_sign(text, starts, ends, i).is_some();
        let mut windows: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, &trigger) in is_trig.iter().enumerate() {
            if !trigger {
                continue;
            }
            let mut lo = crate::clock_window::duration_count_start(self.is_spanish, text, starts, ends, i);
            let left_anchor = lo + usize::from(lo < i);
            let mut hi = i + 1;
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
                // Keep the hour in the window so its qualifiers and units can join it, `en punto` too.
                is_time_ctx(text, starts[k] as usize, ends[k] as usize, is_trig[k])
                    || crate::holiday_window::in_phrase(text, starts, ends, k, self.is_spanish)
                    || crate::clock_window::is_negated_less_ctx(text, starts, ends, k)
                    || (approximate(k) && approximate_time(k + 1, is_trig))
                    || after_signed_article(k)
                    || (self.is_spanish && k > 0 && word(k, "mismo") && word(k - 1, "ahora"))
                    || (!self.is_spanish && phrases::in_present_phrase(text, starts, ends, k))
                    || (!self.is_spanish && phrases::english_tail(text, starts, ends, k))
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
                && left_anchor - lo < 4
                && (in_time_context(lo - 1)
                    // Spanish crossings: a determiner starts `la
                    // mañana`, and `antes de` links a counted length to
                    // the timestamp it moves (#4759).
                    || (self.is_spanish && crate::iso_move::es_walk_crossing(text, starts, ends, lo, i)))
            {
                lo -= 1;
            }
            // Keep the move before a long head (`en por lo menos 3 días`).
            if crate::move_head::move_word_before_head(token, lo, i) {
                lo -= 1;
            }
            // A window stopped by its reach inside a clock (`en punto de la tarde`) takes the clock's hour.
            let reach = finish_head(self.is_spanish, text, starts, ends, &mut lo, left_anchor, &in_time_context);
            // Keep a relation attached to a time phrase at the window boundary.
            if lo > 0
                && reach == Some(left_anchor - lo)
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
            // Keep `a full` before `second` so the grammar sees the article.
            lo = second_article_start(text, starts, ends, lo);
            // Keep the hour and its follower to distinguish a clock at the
            // end of a clause (`> las 5`) from a count (`> las 5 personas`).
            while hi < n
                && (hi - i <= 4
                    || after_signed_article(hi)
                    || (self.is_spanish && crate::clock_window::joined_bound(text, starts, ends, hi)))
                && in_time_context(hi)
            {
                hi += 1;
            }
            // A window stopped by its reach still takes the tail of a
            // clock inside it (`en punto`, a meridiem past the reach).
            if hi == i + 5 {
                if self.is_spanish && crate::clock_window::splits_iso_list(text, starts, ends, hi) {
                    hi -= 1;
                } else {
                    hi = extend_clock_tail(text, starts, ends, lo, hi, self.is_spanish);
                }
            }
            if self.is_spanish {
                hi = crate::clock_window::extend_decade_tail(text, starts, ends, i, hi);
            }
            hi = crate::iso_move::finish_iso_date(text, starts, ends, hi);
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
                    byte_lo = peeks::spanish_start(text, starts, ends, tok_lo, tok_hi, out.spans.columns().1.last());
                }
                byte_lo = crate::clock_window::include_word_before_length(text, starts, ends, tok_lo, tok_hi, byte_lo);
            } else if self.is_spanish {
                byte_lo = peeks::signed_figure_start(text, starts, ends, tok_lo, byte_lo, out.spans.columns().1.last());
            }
            // English reads `=` as part of a year. One that belongs to a refused comparison stays outside.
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
            let cached = (doc_ref.is_none()
                && joined_lo.is_none()
                && (self.is_spanish || !phrases::cache_must_peek(text, starts, ends, tok_lo, tok_hi, n)))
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
                                        || phrases::changes_cached(text, starts, ends, k, trig_hi, self.is_spanish)
                                        || (!self.is_spanish && phrases::right_before_now(text, starts, ends, k, trig_lo))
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
            // `April 31 May 2`: include the impossible pair before the
            // window so the chart refuses the day-first reading.
            let find_lo = crate::clock_window::include_impossible_pair(text, starts, ends, find_lo);
            let offset = match joined_lo {
                Some(start) => start as u32,
                None if find_lo == tok_lo => byte_lo as u32,
                None => starts[find_lo],
            };
            let event_anchor = self.is_spanish && peeks::ends_in_following_hours(text, starts, ends, tok_lo, tok_hi);
            // A signed Spanish window, a guarded `or earlier` / `or later`
            // suffix, or a window-ending `of` lets the grammar check the next token.
            let ends_in_h = word(tok_hi - 1, "h")
                || crate::spanish_clock::joined_hour(token(tok_hi - 1))
                || peeks::ends_in_glued_clock(text, starts, ends, tok_lo, tok_hi);
            let ends_in_hour_half = peeks::ends_in_hour_half(text, starts, ends, tok_lo, tok_hi);
            let half_noun = if self.is_spanish {
                crate::spanish_clock::hour_half_noun_end(text, starts, ends, tok_lo, tok_hi)
            } else {
                tok_hi
            };
            let day_peek = self.is_spanish && crate::clock_window::peek_after_day(text, starts, ends, tok_lo, tok_hi);
            let century_peek = self.is_spanish && crate::roman::peek_after_century(text, starts, ends, tok_lo, tok_hi);
            let peek_only = day_peek
                || century_peek
                || (!self.is_spanish
                    && (phrases::peeks_after_present(text, starts, ends, tok_lo, tok_hi, n)
                        || peeks::after_workdays(text, starts, ends, tok_lo, tok_hi)
                        || peeks::after_article_amount(text, starts, ends, tok_lo, tok_hi)));
            let mut figure_peek = false;
            let parse_end = if peek_only {
                ends.get(tok_hi).map_or(text.len(), |&end| end as usize)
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
            } else if event_anchor || self.is_spanish && peeks::hour_word(token(tok_hi - 1)) {
                ends.get(tok_hi + 1).map_or(text.len(), |&end| end as usize)
            } else if !self.is_spanish
                && byte_hi < text.len()
                && tok_hi >= tok_lo + 2
                && crate::clock_window::peek_after_english_pair(token(tok_hi - 2), token(tok_hi - 1), tok_hi < n)
            {
                ends.get(tok_hi).map_or(text.len(), |&end| end as usize)
            } else if self.is_spanish
                && let Some(end) = crate::clock_window::half_or_bare_end(text, starts, ends, tok_hi)
            {
                end // The grammar decides the half and `a las 2 personas` from the next word.
            } else if self.is_spanish
                && let Some(end) = peeks::after_spanish_figure(text, starts, ends, tok_lo, tok_hi)
            {
                figure_peek = true; // `desde 3.30 euros`: the next word is context only.
                end
            } else {
                byte_hi
            };
            // Keep a closing bracket paired with a leading angle sign.
            let parse_end = parse_end + turbo_grammar::time::comparison_suffix_len(&text[parse_end..]);
            let keep = |m: &mut TimeMention<'_>, from: u32| {
                let (start, end) = (m.span.start + from, m.span.end + from);
                let unit_end = || crate::clock_window::tail::clock_bound_end(m, text, starts, ends, end);
                let end = if self.is_spanish { unit_end() } else { end };
                // A Spanish clock may extend into the extra word (p. m.).
                let whole = self.is_spanish && !peek_only && !figure_peek;
                if (if whole { start >= byte_hi as u32 } else { end as usize > byte_hi })
                    || (m.grain == TimeGrain::Week && crate::clock_window::splits_dutch_week(text, starts, ends, end))
                    || crate::holiday_window::dropped_by_weekend(m, text, starts, ends, start, end)
                    || self.read_by_another_language(text, starts, ends, start, end)
                {
                    return false;
                }
                m.span = Span::new(start, end);
                true
            };
            let find = |input: &str| {
                // `April 31 May 2` cut at `31`: include the impossible pair.
                let (input, shift) = day_pairs::widen_impossible_pair(text, starts, ends, input);
                let (times, pairs) = self.inner.find_with_day_pairs(input, view.id(), r);
                if input == &text[offset as usize..parse_end] {
                    evidence.record(pairs, offset, input.len() == text.len());
                }
                day_pairs::rebase(times, shift as u32, view.id())
            };
            let window = Span::new(offset, parse_end as u32);
            let parse = |w| {
                crate::extract::find_counted_ranges(text, tokens, w, |s| crate::move_head::find_comparisons(s, find))
            };
            let mut sub = parse(window);
            if !self.is_spanish {
                sub = peeks::leading_bound_before_after(text, tokens, tok_hi, window, &sub, parse).unwrap_or(sub);
                sub = crate::possessive::separate_duration(text, starts, ends, window, &sub, find).unwrap_or(sub);
            }
            let mut reuse = false;
            for (ix, span) in sub.spans.iter() {
                let (start, end) = (span.start + offset, span.end + offset);
                if let Some(operand) = crate::one_pass_filters::refused_sign_operand(text, start, end) {
                    // Retry in place, before any later mentions. An unsigned
                    // reading can omit an article ("el lunes" becomes "lunes"); keep right context but emit only within the operand.
                    let plain = self.inner.find(&text[operand as usize..parse_end], view.id(), r);
                    for (i, _) in plain.spans.iter().take_while(|(_, s)| s.end <= end - operand) {
                        let mut m = plain.get(i);
                        if keep(&mut m, operand) {
                            out.push(m);
                        }
                    }
                } else {
                    let mut m = sub.get(ix);
                    if keep(&mut m, offset) {
                        // A single accepted row at the source origin already
                        // has the right spans. Keep its columns and timex.
                        reuse = offset == 0 && out.spans.is_empty() && sub.spans.len() == 1 && m.span.end == end;
                        if !reuse {
                            out.push(m);
                        }
                    }
                }
            }
            if reuse {
                out = sub;
            }
        }
        Ok(out)
    }
}
