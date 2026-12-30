//! Query-tuned annotator steps:
//! - [`default_span_detector`]: model-free Unicode script evidence; language
//!   remains undetermined until the trained language head is available.
//! - [`GazetteerCandidateAnnotator`]: fast multi-token gazetteer phrase
//!   matcher producing candidate location entities for [`turbo_geo::GeocodeAnnotator`].
//! - [`QueryGrammarAnnotator`]: the query's quantities and percentages from
//!   the profile language's [`turbo_grammar::GrammarAnnotator`], with its
//!   numbers, ordinals and money only when a grammar trigger is present.
//! - [`QueryTimeAnnotator`]: a trigger-gated wrapper around
//!   [`turbo_grammar::TimeAnnotator`] that skips chart parsing when no time
//!   lexical trigger is present.

use std::sync::Arc;

use turbo_analysis::{Annotator, Bound, Error, IxRange, Refs, Span, Spans, View};
use turbo_analysis_layers::{Entities, Tag, TagSet, Tokens};
use turbo_geo::{DEFAULT_LOCATION_TYPE, Entry, Gazetteer, GeoResolution, Locations, by_prior_view};
use turbo_stopword::Stopwords;

pub use crate::grammar_step::QueryGrammarAnnotator;
pub(crate) use crate::lang_model::SequentialBuilder;
pub use crate::lang_model::{QuerySpanDetector, default_span_detector};
use crate::lang_model::{is_loc_preposition, is_non_place_word, is_place_connector, with_lowercase};
pub use crate::time_annotator::QueryTimeAnnotator;

/// "Books by Alice" names a writer, "hotels by Paris" a location.
/// A hit may be the surname or part of a publisher's name. Look back
/// through up to three short names, never across a location cue.
fn in_credit(text: &str, starts: &[u32], ends: &[u32], i: usize, mut non_place: impl FnMut(usize) -> bool) -> bool {
    const CREDITS: &[&str] = &[
        "book",
        "books",
        "novel",
        "novels",
        "poem",
        "poems",
        "article",
        "articles",
        "paper",
        "papers",
        "song",
        "songs",
        "written",
        "edited",
        "published",
        "authored",
    ];
    // The tokenizer keeps D.H together but splits D. H. into two tokens.
    let initials =
        |word: &str| word.split('.').all(|part| part.starts_with(char::is_uppercase) && part.chars().count() == 1);
    let previous = |k: usize| {
        let gap = text.get(ends[k] as usize..starts[k + 1] as usize)?;
        let word = text.get(starts[k] as usize..ends[k] as usize)?;
        // A period can finish a sequence of initials. "Alice. London" starts
        // a new sentence and must keep its location.
        let gap = if initials(word) { gap.strip_prefix('.').unwrap_or(gap) } else { gap };
        let joined = word.starts_with(char::is_uppercase) && !word.eq_ignore_ascii_case("by") && gap.trim() == "&";
        if gap.is_empty() || gap.contains(['\n', '\r']) || (!joined && !gap.chars().all(char::is_whitespace)) {
            return None;
        }
        Some((word, joined))
    };
    // Count each name separately so an ampersand and a tokenized join
    // leave the same room for the next publisher. Bound total work too.
    let (mut joins, mut words) = (0, 1);
    for at in (i.saturating_sub(21)..i).rev() {
        let Some((word, ampersand)) = previous(at) else { break };
        if word.eq_ignore_ascii_case("by") {
            return at
                .checked_sub(1)
                .and_then(previous)
                .is_some_and(|(cue, joined)| !joined && CREDITS.iter().any(|credit| cue.eq_ignore_ascii_case(credit)));
        }
        let conjunction = word.eq_ignore_ascii_case("and") || word.eq_ignore_ascii_case("or");
        if conjunction || ampersand {
            joins += 1;
            if joins > 2 {
                break;
            }
            words = 0;
        }
        if !conjunction {
            words += 1;
            if words > 6 {
                break;
            }
        }
        // Initials and name particles can themselves be stopwords.
        if word.starts_with(char::is_uppercase)
            && (initials(word) || with_lowercase(word, |w| matches!(w, "los" | "las" | "la" | "van" | "de")))
        {
            continue;
        }
        // Keep an article only at the start of a publisher's name.
        if word.eq_ignore_ascii_case("the")
            && at > 0
            && previous(at - 1)
                .is_some_and(|(w, joined)| joined || with_lowercase(w, |l| matches!(l, "by" | "and" | "or")))
        {
            continue;
        }
        if (conjunction || word.eq_ignore_ascii_case("of"))
            && at > 0
            && previous(at - 1).is_some_and(|(w, joined)| {
                !joined && w.starts_with(char::is_uppercase) && !w.eq_ignore_ascii_case("by")
            })
        {
            continue;
        }
        if !word.starts_with(char::is_uppercase)
            || !word.chars().all(char::is_alphabetic)
            || non_place(at)
            || crate::lang_model::is_en_time_trigger(word)
            || with_lowercase(word, |w| {
                matches!(
                    w,
                    "above"
                        | "aboard"
                        | "across"
                        | "against"
                        | "along"
                        | "alongside"
                        | "amid"
                        | "amidst"
                        | "among"
                        | "amongst"
                        | "around"
                        | "astride"
                        | "atop"
                        | "behind"
                        | "below"
                        | "beneath"
                        | "beside"
                        | "beyond"
                        | "inside"
                        | "nearby"
                        | "off"
                        | "onto"
                        | "opposite"
                        | "outside"
                        | "past"
                        | "round"
                        | "surrounding"
                        | "throughout"
                        | "toward"
                        | "towards"
                        | "underneath"
                        | "upon"
                        | "via"
                        | "within"
                        | "without"
                )
            })
        {
            break;
        }
    }
    false
}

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
            .str("author-credits-v6")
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
                // Consume the entire match in a credit. Trying again
                // at York in New York can lose sight of the byline.
                if in_credit(text, starts, ends, i, |k| is_non_place_idx(flags, k))
                    || on_match(Span::new(starts[i], ends[j - 1]), IxRange::new(i as u32, j as u32), entries)?
                {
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
