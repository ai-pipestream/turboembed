//! The one encoder read behind a request's head steps (`steps/heads.rs`).
//!
//! [`HeadGroup`] holds the request's heads and one encoder, and reads the
//! document once, pooling the states every head asks for
//! (`WordEncoder::token_features_pooled`); each step decodes from that
//! read. The read's windows follow one plan:
//!
//! - With no whole-view head among the steps, the view's tokens are read
//!   a sentence at a time (`HeadRunner::sequences` over the document's
//!   sentences), as each tagger crate annotator reads them on its own.
//! - With a learned sentence head or a coreference head, the view's
//!   tokens are read once as one sequence (in windows of whole words when
//!   longer than a row, words.rs). Those heads decode from it; every
//!   other head decodes from its slice for each sentence, as `MultiTask`
//!   slices it under a sentence head.
//!
//! Either way a step adds no encoder read: [`HeadGroup::rows`] counts the
//! rows, and later steps over the same view and tokens reuse the cache.
//! The V1 source sentence head reads its private source token stream,
//! leaving the lexical read for other heads unchanged. The other
//! exception is the read of the syntactic words (word_read.rs), which the
//! part-of-speech, morphology, lemma and dependency heads share: the split
//! head's words, or with no split head the tokens and the punctuation they
//! leave out. Where those differ from the tokens and another head reads
//! the tokens, the sentence is read once for each.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use turbo::bundle::Bundle;
use turbo::device::{Device, Precision};
use turbo::head::run::tail_taps;
use turbo::manifest::{HeadSpec, WordPooling};
use turbo::status::Error as CoreError;
use turbo_analysis::{Execution, Fnv1a, ModelRef, View};
use turbo_analysis_embed::{EncoderOptions, RunFailure};
use turbo_analysis_layers::{
    Dependencies, Entities, Lemmas, MorphFeatures, PosTags, Sentences, Subwords, Tokens, Words,
};
use turbo_tagger::annotate::{HeadRunner, find_head, first_tap_alone, open_words};
use turbo_tagger::multi::{Head, HeadLayer, Input};
use turbo_tagger::words::TapLimits;
use turbo_tagger::{CorefHead, RelationHead, SpanHead, WordEncoder};

use super::HeadStep;
use crate::api::TURBO_E_INVALID_ARGUMENT;
use crate::progressive::cache::CallScope;

/// A head of the group, as its step decodes it.
pub(crate) enum GroupHead {
    /// A head a tagger crate layer writes from shared features.
    Layer(Box<Head>),
    Span(Box<SpanHead>),
    Relation(Box<RelationHead>),
    Coref(Box<CorefHead>),
}

/// Each pooling's features of each sequence read.
type Features = Arc<Vec<Vec<Vec<f32>>>>;

impl GroupHead {
    fn spec(&self) -> &HeadSpec {
        match self {
            GroupHead::Layer(h) => h.spec(),
            GroupHead::Span(h) => h.head().spec(),
            GroupHead::Relation(h) => h.head().spec(),
            GroupHead::Coref(h) => h.head().spec(),
        }
    }

    fn hidden(&self) -> Vec<usize> {
        match self {
            GroupHead::Layer(h) => h.hidden(),
            GroupHead::Span(h) => vec![h.head().hidden()],
            GroupHead::Relation(h) => vec![h.head().hidden()],
            GroupHead::Coref(h) => vec![h.head().hidden()],
        }
    }

    fn poolings(&self) -> Vec<WordPooling> {
        match self {
            GroupHead::Layer(h) => h.poolings(),
            _ => vec![self.spec().word_pooling],
        }
    }

    /// Whether the head reads the first of `taps` layers and no other
    /// (`layer_mix.layer`), through a word reader.
    fn reads_first_tap_alone(&self, taps: usize) -> bool {
        match self {
            GroupHead::Layer(h) => h.reads_first_tap_alone(taps),
            _ => first_tap_alone(self.spec(), taps),
        }
    }

    pub(crate) fn taps(&self) -> usize {
        match self {
            GroupHead::Layer(h) => h.taps().into_iter().max().unwrap_or(1),
            _ => self.spec().layer_mix.map_or(1, |m| m.layers as usize),
        }
    }

    /// Moves the head's word-BiLSTM adapters (a lemmatizer's POS tagger's
    /// too) to `device` at `precision`, as each tagger crate annotator does
    /// beside its own encoder (#2610).
    fn on_device_at(&mut self, device: Device, precision: Precision) -> Result<(), CoreError> {
        match self {
            GroupHead::Layer(h) => h.on_device_at(device, precision),
            GroupHead::Span(h) => h.on_device_at(device, precision),
            GroupHead::Relation(h) => h.on_device_at(device, precision),
            GroupHead::Coref(h) => h.on_device_at(device, precision),
        }
    }

    /// Where the head's own word-BiLSTM adapter runs, or `None` without one.
    fn lstm_device(&self) -> Option<Device> {
        match self {
            GroupHead::Layer(h) => h.lstm_device(),
            GroupHead::Span(h) => h.head().lstm_device(),
            GroupHead::Relation(h) => h.head().lstm_device(),
            GroupHead::Coref(h) => h.head().lstm_device(),
        }
    }
}

pub(crate) fn open_head(step: HeadStep, bundle: &Bundle, spec: &HeadSpec) -> Result<GroupHead, CoreError> {
    Ok(match step {
        HeadStep::Pos | HeadStep::Xpos => GroupHead::Layer(Box::new(PosTags::open(bundle, spec)?)),
        HeadStep::Morphology => GroupHead::Layer(Box::new(MorphFeatures::<Tokens>::open(bundle, spec)?)),
        HeadStep::Entities => GroupHead::Layer(Box::new(Entities::open(bundle, spec)?)),
        HeadStep::Dependencies => GroupHead::Layer(Box::new(Dependencies::<Tokens>::open(bundle, spec)?)),
        HeadStep::Lemmas => GroupHead::Layer(Box::new(Lemmas::open(bundle, spec)?)),
        HeadStep::Sentences => GroupHead::Layer(Box::new(Sentences::open(bundle, spec)?)),
        HeadStep::Words => GroupHead::Layer(Box::new(Words::open(bundle, spec)?)),
        HeadStep::Spans => GroupHead::Span(Box::new(SpanHead::load(bundle, spec)?)),
        HeadStep::Relations => GroupHead::Relation(Box::new(RelationHead::load(bundle, spec)?)),
        HeadStep::Coref => GroupHead::Coref(Box::new(CorefHead::load(bundle, spec)?)),
    })
}

/// One read of a document's words, and what it was read from.
struct Cached {
    key: u64,
    seqs: Vec<Vec<usize>>,
    features: Features,
}

/// The word encoder every head group of one bundle shares, beside what a
/// group reads from it, taken once when it opens. A group is built in the
/// request's async handler, so it must never wait for the lock another
/// request's encode holds (and that encode can be queued for a session).
pub(crate) struct SharedWords {
    encoder: Mutex<WordEncoder>,
    execution: Execution,
    width: usize,
    hidden: usize,
    limits: TapLimits,
    lstm: (Device, Precision),
}

impl SharedWords {
    pub(crate) fn new(encoder: WordEncoder) -> Arc<SharedWords> {
        let (execution, width, hidden, limits) =
            (encoder.execution().clone(), encoder.width(), encoder.hidden(), encoder.tap_limits());
        let lstm = encoder.lstm_target();
        Arc::new(SharedWords { encoder: Mutex::new(encoder), execution, width, hidden, limits, lstm })
    }

    /// Moves `head`'s word-BiLSTM adapters to where this encoder runs
    /// them (#2610), before the head is shared: every head a cache holds
    /// decodes beside the one encoder the cache holds.
    pub(crate) fn bind(&self, head: &mut GroupHead) -> Result<(), CoreError> {
        head.on_device_at(self.lstm.0, self.lstm.1)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, WordEncoder> {
        self.encoder.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether one pass can read `taps` encoder layers.
    pub(crate) fn check_taps(&self, taps: u32) -> Result<(), CoreError> {
        self.limits.check(taps)
    }
}

/// The heads of one request and the encoder read they share.
pub struct HeadGroup {
    words: Arc<SharedWords>,
    heads: Vec<(HeadStep, Arc<GroupHead>)>,
    poolings: Vec<WordPooling>,
    /// Whether the read is of the whole view as one sequence.
    whole: bool,
    taps: usize,
    alone: bool,
    hidden: usize,
    rows: AtomicU64,
    scope: CallScope,
    cache: Mutex<Option<Cached>>,
    /// The read of the syntactic words, where they differ from the tokens.
    word_cache: Mutex<Option<Cached>>,
    pub(crate) model: ModelRef,
    pub(crate) execution: Execution,
    pub(crate) width: usize,
}

impl HeadGroup {
    /// The heads of the bundle at `dir` for `steps`, each the one head
    /// the step takes, and the bundle's encoder.
    pub fn open(dir: &Path, steps: &[HeadStep], o: &EncoderOptions) -> Result<Arc<HeadGroup>, CoreError> {
        let bundle = Bundle::open(dir)?;
        let mut heads = Vec::with_capacity(steps.len());
        for &s in steps {
            let spec = s
                .resolve(&bundle, None)
                .map_err(|e| CoreError::new(TURBO_E_INVALID_ARGUMENT, e.failure("the group", "").message))?;
            heads.push((s, spec.name.clone()));
        }
        HeadGroup::open_resolved(dir, &heads, o)
    }

    /// The heads of the bundle at `dir` named for each step, and the
    /// bundle's encoder.
    pub fn open_resolved(
        dir: &Path,
        steps: &[(HeadStep, String)],
        o: &EncoderOptions,
    ) -> Result<Arc<HeadGroup>, CoreError> {
        let bundle = Bundle::open(dir)?;
        let mut heads = Vec::with_capacity(steps.len());
        for (s, name) in steps {
            let spec = find_head(&bundle, Some(name), s.layer(), s.kind())?;
            heads.push((*s, open_head(*s, &bundle, spec)?));
        }
        let taps = heads.iter().map(|(_, h)| h.taps()).max().unwrap_or(1);
        let words = SharedWords::new(open_words(dir, o, taps)?);
        let mut bound = Vec::with_capacity(heads.len());
        for (s, mut h) in heads {
            words.bind(&mut h)?;
            bound.push((s, Arc::new(h)));
        }
        let heads = bound;
        Self::from_cached(&bundle, words, heads, CallScope::default())
    }

    pub(crate) fn from_cached(
        bundle: &Bundle,
        words: Arc<SharedWords>,
        heads: Vec<(HeadStep, Arc<GroupHead>)>,
        scope: CallScope,
    ) -> Result<Arc<HeadGroup>, CoreError> {
        let refuse = |m: String| CoreError::new(TURBO_E_INVALID_ARGUMENT, m);
        let taps = heads.iter().map(|(_, h)| h.taps()).max().unwrap_or(1);
        let alone = heads.iter().all(|(_, h)| h.reads_first_tap_alone(taps));
        words.check_taps(taps as u32)?;
        let (execution, width, hidden) = (words.execution.clone(), words.width, words.hidden);
        for (_, h) in &heads {
            if let Some(&n) = h.hidden().iter().find(|&&n| n != hidden) {
                return Err(refuse(format!(
                    "head {:?} reads {n} values a word, the encoder gives {hidden}",
                    h.spec().name,
                )));
            }
        }
        let mut poolings: Vec<WordPooling> = Vec::new();
        for p in heads.iter().flat_map(|(_, h)| h.poolings()) {
            if !poolings.contains(&p) {
                poolings.push(p);
            }
        }
        let m = &bundle.manifest.model;
        Ok(Arc::new(HeadGroup {
            model: ModelRef { id: m.id.clone(), revision: m.revision.clone(), sha256: bundle.manifest_sha256.clone() },
            execution,
            width,
            whole: heads.iter().any(|(s, _)| s.whole_view()),
            taps,
            alone,
            hidden,
            rows: AtomicU64::new(0),
            scope,
            words,
            heads,
            poolings,
            cache: Mutex::new(None),
            word_cache: Mutex::new(None),
        }))
    }

    /// Rows the encoder has read: one a window, however many steps
    /// decoded from it.
    pub fn rows(&self) -> u64 {
        self.rows.load(Ordering::Relaxed)
    }

    /// The steps' heads, in the order opened.
    pub fn steps(&self) -> Vec<HeadStep> {
        self.heads.iter().map(|(s, _)| *s).collect()
    }

    /// The backend, device and precision the group's encoder runs at.
    pub fn execution(&self) -> &Execution {
        &self.execution
    }

    /// Where each step's word-BiLSTM adapter runs, in the order opened:
    /// `None` for a head without one.
    pub fn lstm_devices(&self) -> Vec<(HeadStep, Option<Device>)> {
        self.heads.iter().map(|(s, h)| (*s, h.lstm_device())).collect()
    }

    /// Whether the group reads the whole view as one sequence.
    pub fn reads_whole_view(&self) -> bool {
        self.whole
    }

    pub(crate) fn head(&self, step: HeadStep) -> Result<&GroupHead, String> {
        self.heads
            .iter()
            .find(|(s, _)| *s == step)
            .map(|(_, h)| &**h)
            .ok_or_else(|| format!("{} was not opened with this group", step.name()))
    }

    /// `subwords`, when they are this model's pieces.
    fn own<'a>(&self, subwords: Option<&'a Subwords>) -> Option<&'a Subwords> {
        subwords.filter(|s| s.model.sha256 == self.model.sha256)
    }

    /// The read the plan makes of `tokens` (of `sentences`' sequences, or
    /// of the whole view), from the cache when it was made before. The
    /// failure says whether the encoder's ask for a session was only
    /// refused for now.
    fn read(
        &self,
        view: &View,
        tokens: &Tokens,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<(Vec<Vec<usize>>, Features), RunFailure> {
        let all = Tokens { spans: tokens.spans.clone(), sentence: None };
        let (read, seqs) = if self.whole {
            (&all, HeadRunner::sequences(view, &all, None)?)
        } else {
            (tokens, HeadRunner::sequences(view, tokens, sentences)?)
        };
        let (starts, ends) = tokens.spans.columns();
        let mut h = Fnv1a::new();
        h.str(view.text()).u64(view.id().0 as u64);
        for &x in starts.iter().chain(ends) {
            h.u64(x as u64);
        }
        let key = h.finish();
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(c) = &*cache
            && c.key == key
            && c.seqs == seqs
        {
            return Ok((seqs, Arc::clone(&c.features)));
        }
        let _guard = self.scope.enter();
        let mut words = self.words.lock();
        words.set_taps(self.taps, self.alone);
        let before = words.rows();
        let f = Arc::new(words.token_features_pooled(view, read, &seqs, self.own(subwords), &self.poolings)?);
        self.rows.fetch_add(words.rows() - before, Ordering::Relaxed);
        *cache = Some(Cached { key, seqs: seqs.clone(), features: Arc::clone(&f) });
        Ok((seqs, f))
    }

    /// The words of each sentence (`HeadRunner::sequences`) as every
    /// sentence-scoped head reads them: the read itself, or its slices
    /// for each sentence when the read is of the whole view.
    pub(crate) fn input<'a>(
        &self,
        view: &'a View,
        tokens: &'a Tokens,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<Input<'a>, RunFailure> {
        let (read, features) = self.read(view, tokens, sentences, subwords)?;
        if !self.whole {
            return Ok(Input::new(view, tokens, read, self.poolings.clone(), features).with_taps(self.taps));
        }
        let seqs = HeadRunner::sequences(view, tokens, sentences)?;
        let mut ranges = Vec::with_capacity(seqs.len());
        for s in &seqs {
            let (Some(&a), Some(&b)) = (s.first(), s.last()) else { return Err("an empty sentence".into()) };
            if b + 1 - a != s.len() || read.first().is_none_or(|w| b >= w.len()) {
                return Err("a sentence whose tokens are not a run of the view's".into());
            }
            ranges.push(a..b + 1);
        }
        let sliced = self.slices(&features, &ranges);
        Ok(Input::new(view, tokens, seqs, self.poolings.clone(), Arc::new(sliced)).with_taps(self.taps))
    }

    /// Each pooling's features of each of `ranges` of a whole-view read's
    /// one sequence, every layer tap kept.
    fn slices(&self, features: &[Vec<Vec<f32>>], ranges: &[std::ops::Range<usize>]) -> Vec<Vec<Vec<f32>>> {
        let (taps, hidden) = (self.taps, self.hidden);
        let slice = |whole: &Vec<f32>, r: &std::ops::Range<usize>| -> Vec<f32> {
            let stride = whole.len() / taps;
            (0..taps)
                .flat_map(|t| whole[t * stride + r.start * hidden..t * stride + r.end * hidden].iter().copied())
                .collect()
        };
        features.iter().map(|per| ranges.iter().map(|r| slice(&per[0], r)).collect()).collect()
    }

    /// The whole view's tokens as one sequence, as a whole-view head
    /// reads them; the group must read the whole view.
    pub(crate) fn whole<R>(
        &self,
        view: &View,
        tokens: &Tokens,
        subwords: Option<&Subwords>,
        decode: impl FnOnce(&Input<'_>) -> Result<R, String>,
    ) -> Result<R, RunFailure> {
        if !self.whole {
            return Err("the group reads a sentence at a time".into());
        }
        let all = Tokens { spans: tokens.spans.clone(), sentence: None };
        let (seqs, features) = self.read(view, tokens, None, subwords)?;
        let input = Input::new(view, &all, seqs, self.poolings.clone(), features).with_taps(self.taps);
        Ok(decode(&input)?)
    }

    /// V1 sentence-only input. Keep different source rows out of the
    /// lexical feature cache; the downstream heads need lexical row indices.
    /// When the source and lexical span streams really coincide and there is
    /// no preexisting subword stream, the ordinary whole-view read is reusable.
    pub(crate) fn source_sentences<R>(
        &self,
        view: &View,
        lexical: &Tokens,
        subwords: Option<&Subwords>,
        decode: impl FnOnce(&Input<'_>) -> Result<R, String>,
    ) -> Result<R, RunFailure> {
        let source = turbo_tokenize::sentence_input::source_boundary_tokens(view);
        if source.spans.columns() == lexical.spans.columns()
            && source.spans.view() == lexical.spans.view()
            && subwords.is_none()
        {
            return self.whole(view, lexical, None, decode);
        }
        let head = self.head(HeadStep::Sentences)?;
        let taps = head.taps();
        let poolings = vec![head.spec().word_pooling];
        let seqs = HeadRunner::sequences(view, &source, None)?;
        let features = {
            let _guard = self.scope.enter();
            let mut words = self.words.lock();
            words.set_taps(taps, false);
            let before = words.rows();
            let features = words.token_features_pooled(view, &source, &seqs, None, &poolings)?;
            self.rows.fetch_add(words.rows() - before, Ordering::Relaxed);
            features
        };
        let input = Input::new(view, &source, seqs, poolings, Arc::new(features)).with_taps(taps);
        Ok(decode(&input)?)
    }

    /// The features of `input` the head of `step` reads: its pooling,
    /// its last layer taps.
    pub(crate) fn features_for(&self, step: HeadStep, input: &Input<'_>) -> Result<Vec<Vec<f32>>, String> {
        let h = self.head(step)?;
        let f = input.features(h.spec().word_pooling)?;
        Ok(tail_taps(f, self.taps, h.taps()).into_owned())
    }
}

mod word_read;

#[cfg(test)]
#[path = "group_tests.rs"]
pub(crate) mod tests;
