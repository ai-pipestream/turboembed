//! Query-tuned annotator steps:
//! - [`default_span_detector`]: model-free Unicode script evidence; language
//!   remains undetermined until the trained language head is available.
//! - [`GazetteerCandidateAnnotator`]: fast multi-token gazetteer phrase
//!   matcher producing candidate location entities for [`turbo_geo::GeocodeAnnotator`].
//! - [`QueryGrammarAnnotator`] and [`QueryTimeAnnotator`]: trigger-gated
//!   wrappers around [`turbo_grammar::GrammarAnnotator`] and [`TimeAnnotator`] that skip
//!   chart parsing when no grammar/time lexical triggers are present.

use std::sync::Arc;

use turbo_analysis::{Annotator, Bound, Error, Ix, IxRange, Refs, Span, Spans, View};
use turbo_analysis_layers::{DateTime, DocumentDate, Entities, Language, Tag, TagSet, TimeGrain, Times, Tokens};
use turbo_geo::{DEFAULT_LOCATION_TYPE, Entry, Gazetteer, GeoResolution, Locations, by_prior_view};
use turbo_grammar::TimeAnnotator;
use turbo_stopword::Stopwords;

pub(crate) use crate::lang_model::SequentialBuilder;
use crate::lang_model::{
    COMMON_EN_TIME_PHRASES, COMMON_ES_TIME_PHRASES, is_en_time_trigger, is_es_determiner, is_es_time_trigger,
    is_loc_preposition, is_non_place_word, is_numeric_time_token, is_place_connector, is_time_ctx, is_time_modifier,
    joined_no_later, signed_window_start, splits_weekend, with_lowercase,
};
pub use crate::lang_model::{QueryGrammarAnnotator, QuerySpanDetector, default_span_detector};
use crate::spanish_clock::{
    preceding_clock_sign, spanish_signed_window_end, standalone_clock_sign, starts_colon_clock,
};

/// Scans 1-to-4 token phrases against a [`Gazetteer`] and emits candidate
/// `"location"` entities in `turbo:entities` for [`turbo_geo::GeocodeAnnotator`].
pub struct GazetteerCandidateAnnotator<G> {
    gazetteer: Arc<G>,
    kinds: Arc<TagSet>,
    min_lowercase_population: u64,
    config_hash: u64,
}

impl<G: Gazetteer> GazetteerCandidateAnnotator<G> {
    pub fn new(gazetteer: Arc<G>) -> Self {
        let min_lowercase_population = 50_000u64;
        let h = turbo_analysis::Fnv1a::new()
            .str(std::any::type_name::<G>())
            .u64(min_lowercase_population)
            .u64(gazetteer.fingerprint())
            .finish();
        Self {
            gazetteer,
            kinds: TagSet::new("turbo:entities", &[DEFAULT_LOCATION_TYPE]),
            min_lowercase_population,
            config_hash: h,
        }
    }

    pub fn bound(self, instance: &'static str) -> Bound<Self>
    where
        G: Send + Sync + 'static,
    {
        Bound::new(self).write(0, instance)
    }

    fn scan_candidates(
        &self,
        text: &str,
        tokens: &Tokens,
        stopwords: Option<&Stopwords>,
        mut on_match: impl FnMut(Span, IxRange<Tokens>, Vec<Entry<'_>>) -> Result<bool, Error>,
    ) -> Result<(), Error> {
        let (starts, ends) = tokens.spans.columns();
        let n = starts.len();
        // Bitflags: 1=valid, 2=non_place, 4=connector, 8=upper, 16=loc_prep, 32=checked_non_place
        let mut stack_flags = [0u8; 64];
        let mut heap_flags = Vec::new();
        let flags: &mut [u8] = if n <= 64 {
            &mut stack_flags[..n]
        } else {
            heap_flags.resize(n, 0);
            &mut heap_flags
        };
        let (mut any_upper, mut any_lower) = (false, false);
        for k in 0..n {
            let Some(tok) = text.get(starts[k] as usize..ends[k] as usize) else {
                flags[k] = 2 | 32;
                continue;
            };
            let (is_up, is_lo, valid) = if tok.is_ascii() {
                let b0 = tok.as_bytes()[0];
                let has_alpha = tok.bytes().any(|b| b.is_ascii_alphabetic());
                let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
                (b0.is_ascii_uppercase(), b0.is_ascii_lowercase(), has_alpha && !has_digit)
            } else {
                let first_ch = tok.chars().next();
                (
                    first_ch.is_some_and(char::is_uppercase),
                    first_ch.is_some_and(char::is_lowercase),
                    tok.chars().any(char::is_alphabetic) && !tok.bytes().any(|b| b.is_ascii_digit()),
                )
            };
            any_upper |= is_up;
            any_lower |= is_lo;
            if !valid {
                flags[k] = 2 | 32;
                continue;
            }
            let is_sw = stopwords.is_some_and(|sw| sw.stop.get(k).copied().unwrap_or(false));
            let (conn, prep) = with_lowercase(tok, |lower| (is_place_connector(lower), is_loc_preposition(lower)));
            flags[k] = 1
                | (if is_sw || prep { 2 | 32 } else { 0 })
                | (u8::from(conn) << 2)
                | (u8::from(is_up) << 3)
                | (u8::from(prep) << 4);
        }
        let mixed_case = any_upper && any_lower;
        let is_non_place_idx = |flags: &mut [u8], k: usize| -> bool {
            if flags[k] & 32 == 0 {
                let tok = &text[starts[k] as usize..ends[k] as usize];
                let np = with_lowercase(tok, is_non_place_word);
                flags[k] |= 32 | (u8::from(np) << 1);
            }
            flags[k] & 2 != 0
        };

        let mut i = 0usize;
        while i < n {
            let fi = flags[i];
            if (fi & 1 == 0)
                || (mixed_case && (fi & 8 == 0) && !(i > 0 && (flags[i - 1] & 16 != 0)))
                || is_non_place_idx(flags, i)
            {
                i += 1;
                continue;
            }
            let max_w = 4.min(n - i);
            let mut matched = false;
            for w in (1..=max_w).rev() {
                let j = i + w;
                let fj = flags[j - 1];
                if (fj & 1 == 0)
                    || (mixed_case && w > 1 && (fj & 8 == 0))
                    || is_non_place_idx(flags, j - 1)
                    || !(i..j).all(|k| (flags[k] & 1 != 0) && (!is_non_place_idx(flags, k) || (flags[k] & 4 != 0)))
                {
                    continue;
                }
                let Some(surface) = text.get(starts[i] as usize..ends[j - 1] as usize) else { continue };
                if w == 1 && surface.chars().count() < 2 {
                    continue;
                }
                let entries = self.gazetteer.lookup(surface);
                let Some(best) = entries.first() else { continue };
                if w == 1 && (fi & 8 == 0) && best.population() < self.min_lowercase_population {
                    continue;
                }
                if on_match(Span::new(starts[i], ends[j - 1]), IxRange::new(i as u32, j as u32), entries)? {
                    i = j;
                    matched = true;
                    break;
                }
            }
            if !matched {
                i += 1;
            }
        }
        Ok(())
    }
}

impl<G: Gazetteer + Send + Sync + 'static> Annotator for GazetteerCandidateAnnotator<G> {
    const ID: &'static str = "turbo-query:gazetteer-candidates";
    type Reads = (View, Tokens, Option<Stopwords>);
    type Writes = (Entities,);

    fn annotate(&self, (view, tokens, stopwords): Refs<'_, Self>) -> Result<(Entities,), Error> {
        let mut out = Entities {
            spans: Spans::new(view.id()),
            tokens: Vec::new(),
            kind: Vec::new(),
            kinds: Arc::clone(&self.kinds),
            score: Vec::new(),
        };
        self.scan_candidates(view.text(), tokens, stopwords, |span, tok_range, _entries| {
            out.spans.push(span);
            out.tokens.push(tok_range);
            out.kind.push(Tag(0));
            out.score.push(1.0);
            Ok(true)
        })?;
        Ok((out,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}

/// Combined single-pass query gazetteer scanner and population-prior geocoder
/// writing `turbo:locations` without a duplicate lookup pass.
pub struct QueryGeocodeAnnotator<G> {
    candidates: GazetteerCandidateAnnotator<G>,
}

impl<G: Gazetteer> QueryGeocodeAnnotator<G> {
    pub fn new(gazetteer: Arc<G>) -> Self {
        Self { candidates: GazetteerCandidateAnnotator::new(gazetteer) }
    }
}

impl<G: Gazetteer + Send + Sync + 'static> Annotator for QueryGeocodeAnnotator<G> {
    const ID: &'static str = "turbo-query:geocode";
    const VERSION: &'static str = "1";
    type Reads = (View, Tokens, Option<Stopwords>);
    type Writes = (Locations,);

    fn annotate(&self, (view, tokens, stopwords): Refs<'_, Self>) -> Result<(Locations,), Error> {
        let mut out = Locations::new(view.id());
        self.candidates.scan_candidates(view.text(), tokens, stopwords, |span, _toks, mut entries| {
            if entries.len() > 1 {
                entries.sort_by(by_prior_view);
            }
            let confidence: f64 = if entries.len() == 1 {
                0.9
            } else {
                let a = entries[0].population() as f64;
                let b = entries[1].population() as f64;
                if a + b == 0.0 { 0.5 } else { (0.5 + 0.4 * ((a - b) / (a + b))).clamp(0.0, 1.0) }
            };
            let res = GeoResolution::new(span, entries[0].to_entry(), confidence)
                .map_err(|e| Error::Annotator { annotator: Self::ID, detail: e.to_string() })?;
            out.push(res);
            Ok(true)
        })?;
        Ok((out,))
    }

    fn config_hash(&self) -> u64 {
        self.candidates.config_hash()
    }
}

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
    config_hash: u64,
}

impl QueryTimeAnnotator {
    pub fn english(reference: Option<DateTime>) -> Self {
        Self::build(TimeAnnotator::english(), reference, COMMON_EN_TIME_PHRASES, false)
    }

    pub fn spanish(reference: Option<DateTime>) -> Self {
        Self::build(TimeAnnotator::spanish(), reference, COMMON_ES_TIME_PHRASES, true)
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
        Self { inner, reference, phrases, phrase_ranges, common_phrases, is_spanish, config_hash }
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
        let mut any_trigger = false;
        for (idx, (&s, &e)) in starts.iter().zip(ends).enumerate() {
            let (s, e) = (s as usize, e as usize);
            let Some(tok) = text.get(s..e) else { continue };
            let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
            let is_currency_num = has_digit && text.as_bytes().get(s.wrapping_sub(1)) == Some(&b'$');
            let num_time =
                !self.is_spanish && !is_currency_num && (is_numeric_time_token(text, s, e) || (n <= 6 && has_digit));
            let trig = if self.is_spanish {
                is_es_time_trigger(tok, sole_english)
                    || (has_digit
                        && starts_colon_clock(&text[s..])
                        && preceding_clock_sign(text, starts, ends, idx)
                            .is_some_and(|sign| standalone_clock_sign(text, sign, s)))
            } else {
                num_time || is_en_time_trigger(tok)
            };
            any_trigger |= trig;
            is_trig[idx] = trig;
        }
        if !any_trigger {
            return Ok((Times::new(view.id()),));
        }

        // The word right after a signed `la` or `las` can spell the hour.
        let after_signed_article = |i: usize| self.is_spanish && preceding_clock_sign(text, starts, ends, i).is_some();
        let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
        let mut windows: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, &trigger) in is_trig.iter().enumerate() {
            if !trigger {
                continue;
            }
            let (mut lo, mut hi) = (i, i + 1);
            let token = |k: usize| &text[starts[k] as usize..ends[k] as usize];
            let in_time_context = |k: usize| {
                // Bare `final de ...` can start a time phrase. Within a
                // search, `al final` or `el final` introduces the time noun.
                if self.is_spanish
                    && k > 0
                    && token(k).eq_ignore_ascii_case("final")
                    && !with_lowercase(token(k - 1), |w| matches!(w, "al" | "el"))
                {
                    return false;
                }
                // Keep the hour in the window so its qualifiers and units
                // can join it, and keep `en punto` after it so a part of
                // the day can follow (`> las 3 en punto de la tarde`).
                is_time_ctx(text, starts[k] as usize, ends[k] as usize, is_trig[k])
                    || after_signed_article(k)
                    || (self.is_spanish
                        && k >= 3
                        && word(k, "punto")
                        && word(k - 1, "en")
                        && after_signed_article(k - 2))
            };
            while lo > 0
                && i - lo < 4
                && (in_time_context(lo - 1)
                    // A determiner before `mañana` starts `la mañana`, the morning.
                    || (self.is_spanish
                        && lo == i
                        && with_lowercase(token(lo - 1), is_es_determiner)
                        && with_lowercase(token(i), |word| word == "mañana")))
            {
                lo -= 1;
            }
            // Keep a relation attached to a time phrase at the window boundary.
            if lo > 0
                && i - lo == 4
                && with_lowercase(token(lo - 1), |w| is_time_modifier(w) && (w != "final" || in_time_context(lo - 1)))
            {
                lo -= 1;
            }
            if !self.is_spanish {
                // The connector can land inside the window or just before it.
                for connector in [lo, lo.saturating_sub(1)] {
                    if connector > 0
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
            }
            // A window never ends on a signed article: the grammar must see
            // the hour and the word after it to tell `> las 5` at the end
            // of a clause from `> las 5 personas`.
            while hi < n && (hi - i <= 4 || after_signed_article(hi)) && in_time_context(hi) {
                hi += 1;
            }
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
        let windows = split_before_cues(windows, token, is_trig, self.is_spanish);

        let mut out = Times::new(view.id());
        for (tok_lo, tok_hi, trig_lo, trig_hi) in windows {
            let byte_lo = signed_window_start(text, starts[tok_lo] as usize);
            let byte_hi = ends[tok_hi - 1] as usize;
            // UAX #29 keeps the cue and relation in one token. Give the
            // grammar only the relation, as for a separate negation cue.
            let joined_lo = tok_lo
                .checked_sub(1)
                .filter(|_| !self.is_spanish && token(tok_lo).eq_ignore_ascii_case("than"))
                .and_then(|prev| {
                    let start = starts[prev] as usize;
                    joined_no_later(&text[start..ends[prev] as usize]).map(|relation| start + relation)
                });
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
                                        || with_lowercase(w, is_time_modifier)
                                        // `la mañana` is the morning, not the cached tomorrow.
                                        || self.is_spanish && k + 1 == trig_lo && with_lowercase(w, is_es_determiner)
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
            // A signed Spanish window is parsed a word past its end, and
            // the suffix rule needs the original right boundary when the
            // window stops at a token outside the time vocabulary.
            let parse_end = if self.is_spanish && sub_text.contains(['<', '>']) {
                spanish_signed_window_end(text, starts, ends, tok_lo, tok_hi)
            } else if !self.is_spanish
                && tok_hi < n
                && tok_hi >= tok_lo + 2
                && text[starts[tok_hi - 2] as usize..ends[tok_hi - 2] as usize].eq_ignore_ascii_case("or")
                && text[starts[tok_hi - 1] as usize..byte_hi].eq_ignore_ascii_case("earlier")
            {
                ends[tok_hi] as usize
            } else {
                byte_hi
            };
            let sub = self.inner.find(&text[offset as usize..parse_end], view.id(), r);
            for (ix, raw_span) in sub.spans.iter() {
                // A Spanish mention may run into the extra word (`p. m.`)
                // but never starts there; an English one ends in the window.
                let past_window = if self.is_spanish {
                    raw_span.start + offset >= byte_hi as u32
                } else {
                    offset as usize + raw_span.end as usize > byte_hi
                };
                if past_window {
                    continue;
                }
                let mut m = sub.get(ix);
                m.span = Span::new(raw_span.start + offset, raw_span.end + offset);
                if m.grain != TimeGrain::Weekend && splits_weekend(text, starts, ends, m.span.start, m.span.end) {
                    continue;
                }
                out.push(m);
            }
        }
        Ok((out,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}

/// Splits a window before a relation cue that follows a day range
/// (`monday to friday as late as 3pm`, `del lunes al viernes a partir de
/// las 3`), so the range and the cue each get a filter, as `no later than`
/// does. In one window the grammar reads the range's last day with the cue
/// (`friday as late as 3pm`) and leaves the range's start alone (`from
/// monday`): two filters that no instant satisfies.
fn split_before_cues<'t>(
    windows: Vec<(usize, usize, usize, usize)>,
    token: impl Fn(usize) -> &'t str,
    is_trig: &[bool],
    spanish: bool,
) -> Vec<(usize, usize, usize, usize)> {
    let is = |k: usize, words: &[&str]| with_lowercase(token(k), |w| words.contains(&w));
    let timeish = |k: usize| is_trig[k] || token(k).bytes().any(|b| b.is_ascii_digit());
    let cue_at = |k: usize, hi: usize| {
        if spanish {
            is(k, &["posterior"]) || is(k, &["a"]) && k + 1 < hi && is(k + 1, &["partir"])
        } else {
            is(k, &["as"]) && k + 2 < hi && is(k + 1, &["late", "early"]) && is(k + 2, &["as"])
        }
    };
    let connectors: &[&str] = if spanish { &["al", "a", "hasta"] } else { &["to", "through", "thru", "till", "until"] };
    let triggers = |lo: usize, hi: usize| {
        let first = (lo..hi).find(|&x| is_trig[x]).unwrap_or(lo);
        (first, (lo..hi).rev().find(|&x| is_trig[x]).map_or(first + 1, |x| x + 1))
    };
    let mut out = Vec::with_capacity(windows.len());
    for (lo, hi, trig_lo, trig_hi) in windows {
        let cut = (lo + 1..hi).find(|&k| {
            cue_at(k, hi) && (lo + 1..k).any(|j| is(j, connectors) && (lo..j).any(timeish) && (j + 1..k).any(timeish))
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
