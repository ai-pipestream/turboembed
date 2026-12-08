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
use turbo_analysis_layers::{DateTime, DocumentDate, Entities, Language, Tag, TagSet, Times, Tokens};
use turbo_geo::{DEFAULT_LOCATION_TYPE, Entry, Gazetteer, GeoResolution, Locations, by_prior_view};
use turbo_grammar::TimeAnnotator;
use turbo_stopword::Stopwords;

pub(crate) use crate::lang_model::SequentialBuilder;
use crate::lang_model::{
    COMMON_EN_TIME_PHRASES, COMMON_ES_TIME_PHRASES, is_en_time_trigger, is_es_time_trigger, is_loc_preposition,
    is_non_place_word, is_numeric_time_token, is_place_connector, is_time_ctx, is_time_modifier, signed_window_start,
    with_lowercase,
};
pub use crate::lang_model::{QueryGrammarAnnotator, QuerySpanDetector, default_span_detector};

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
    const ID: &'static str = "turbo-geo:geocode";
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
        if let Some(r) = reference {
            inner = inner.with_reference(r);
        }
        let (phrase_ranges, common_phrases) = build_common_phrases(&inner, phrases, reference);
        let salt = (phrases.len() as u64) | if is_spanish { 0x8000 } else { 0 };
        let config_hash = inner.config_hash() ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self { inner, reference, phrases, phrase_ranges, common_phrases, is_spanish, config_hash }
    }
}

fn clock_article_sign(text: &str, start: usize, end: usize) -> Option<usize> {
    let word = &text[start..end];
    if !word.eq_ignore_ascii_case("la") && !word.eq_ignore_ascii_case("las") {
        return None;
    }
    let sign = signed_window_start(text, start);
    (sign < start).then_some(sign)
}

fn preceding_clock_sign(text: &str, starts: &[u32], ends: &[u32], i: usize) -> Option<usize> {
    let prev = i.checked_sub(1)?;
    if !text[ends[prev] as usize..starts[i] as usize].trim().is_empty() {
        return None;
    }
    clock_article_sign(text, starts[prev] as usize, ends[prev] as usize)
}

/// Only a complete operator on the clock's line can open a standalone window.
/// A bare `>` after a line break and indentation is a continuation-line quote.
fn standalone_clock_sign(text: &str, sign: usize, clock: usize) -> bool {
    let before = &text[..sign];
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    if before.as_bytes().last().is_some_and(|c| b"!%&*+-/<=>?^|~".contains(c)) || text[sign..clock].contains(line_break)
    {
        return false;
    }
    if text[sign..clock].starts_with('>') && !text[sign..clock].starts_with(">=") {
        let horizontal_or_quote = |c: char| c == '>' || (c.is_whitespace() && !line_break(c));
        return !before.trim_end_matches(horizontal_or_quote).ends_with(line_break);
    }
    true
}

fn starts_colon_clock(text: &str) -> bool {
    let hour_len = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
    hour_len > 0 && matches!(text.as_bytes().get(hour_len..), Some([b':', b'0'..=b'9', ..]))
}

/// Include the first following word and intervening punctuation so the
/// grammar can tell a clause boundary from a noun following the hour.
fn spanish_signed_window_end(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> usize {
    if !(lo..hi).any(|i| clock_article_sign(text, starts[i] as usize, ends[i] as usize).is_some()) {
        return ends[hi - 1] as usize;
    }
    let is_word = |i: usize, word: &str| {
        starts.get(i).is_some_and(|&start| text[start as usize..ends[i] as usize].eq_ignore_ascii_case(word))
    };
    // A two-word qualifier (`en punto`, `p. m.`) can start at the window
    // boundary.
    let two_words = (is_word(hi, "en") && is_word(hi + 1, "punto"))
        || ((is_word(hi, "p") || is_word(hi, "a")) && is_word(hi + 1, "m"));
    let extra = if two_words { 2 } else { 1 };
    starts.get(hi + extra).map_or(text.len(), |&start| start as usize)
}

impl Annotator for QueryTimeAnnotator {
    const ID: &'static str = "turbo-query:times";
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
        // Keep the hour in the window so its qualifiers and units can join
        // it, and keep `en punto` after it so a part of the day can follow
        // (`> las 3 en punto de la tarde`).
        let in_time_context = |i: usize| {
            is_time_ctx(text, starts[i] as usize, ends[i] as usize, is_trig[i])
                || after_signed_article(i)
                || (i >= 3 && word(i, "punto") && word(i - 1, "en") && after_signed_article(i - 2))
        };
        let mut windows: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (i, &trigger) in is_trig.iter().enumerate() {
            if !trigger {
                continue;
            }
            let (mut lo, mut hi) = (i, i + 1);
            while lo > 0 && i - lo < 4 && in_time_context(lo - 1) {
                lo -= 1;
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

        let mut out = Times::new(view.id());
        for (tok_lo, tok_hi, trig_lo, trig_hi) in windows {
            let byte_lo = signed_window_start(text, starts[tok_lo] as usize);
            let byte_hi = ends[tok_hi - 1] as usize;
            let sub_text = &text[byte_lo..byte_hi];
            let cached = doc_ref
                .is_none()
                .then(|| {
                    with_lowercase(sub_text, |lower| self.phrases.binary_search(&lower).ok())
                        .map(|idx| (idx, byte_lo as u32))
                        .or_else(|| {
                            let outer_matters = byte_lo < starts[tok_lo] as usize
                                || (tok_lo + 1..tok_hi).any(|k| {
                                    let token_start = starts[k] as usize;
                                    let sign_start = signed_window_start(text, token_start);
                                    (ends[k - 1] as usize..token_start).contains(&sign_start)
                                })
                                || (tok_lo..trig_lo).chain(trig_hi..tok_hi).any(|k| {
                                    let w = &text[starts[k] as usize..ends[k] as usize];
                                    w.bytes().any(|b| b.is_ascii_digit()) || with_lowercase(w, is_time_modifier)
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
            let offset = if find_lo == tok_lo { byte_lo as u32 } else { starts[find_lo] };
            let parse_end = if self.is_spanish && sub_text.contains(['<', '>']) {
                spanish_signed_window_end(text, starts, ends, tok_lo, tok_hi)
            } else {
                byte_hi
            };
            let sub = self.inner.find(&text[offset as usize..parse_end], view.id(), r);
            for (ix, raw_span) in sub.spans.iter() {
                if raw_span.start + offset >= byte_hi as u32 {
                    continue;
                }
                let mut m = sub.get(ix);
                m.span = Span::new(raw_span.start + offset, raw_span.end + offset);
                out.push(m);
            }
        }
        Ok((out,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}
