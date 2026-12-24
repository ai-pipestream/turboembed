//! One encoder pass, many heads (#1517): [`MultiTask`] reads each window of a
//! document's words through the bundle's encoder once, pools the states every
//! head asks for from that one read (`WordEncoder::token_features_pooled`),
//! and decodes each output layer on the host.
//!
//! The heads of the token-anchored syntax layers (part of speech, morphology,
//! lemmas, dependencies) read each sentence with the punctuation the tokens
//! leave out (`multi/marks.rs`), and share that one read. Only beside a head
//! that reads the tokens alone is a sentence with punctuation read twice.
//!
//! Without a sentence head (or when prior sentences are supplied), each layer
//! matches its single-head annotator ([`crate::PosTagger`],
//! [`crate::EntityTagger`], [`crate::DependencyParser`], [`crate::Lemmatizer`],
//! [`crate::WordTagger`]). When [`Sentences`] is among the outputs and no prior
//! sentences are given, the encoder runs once over the whole view, each
//! [`Sentences`] output decodes its own [`SentenceBoundary`] head, and the
//! other heads' sequences are sliced by the first [`SentenceBoundary`] head.

use std::marker::PhantomData;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use turbo::bundle::Bundle;
use turbo::head::{BiaffineParser, EditTreeLemmatizer, SentenceBoundary, TokenSplitter, TokenTagger};
use turbo::manifest::{HeadSpec, LicenseClass, WordPooling};
use turbo::status::Error as CoreError;
use turbo_analysis::{Annotator, Error, Execution, Fnv1a, ModelRef, Refs, TagSet, View};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Sentences, Subwords, Tokens, Words};

use crate::annotate::{HeadRunner, forms_of, model_ref, open_words, refuse, tail_taps};
use crate::segment::sentence_ranges;
use crate::words::WordEncoder;

/// A loaded head and the label set its layer names.
// A model holds a handful of heads, loaded once and read in place: boxing
// the larger ones would add a pointer hop to every run to save bytes that
// do not matter. The variants' sizes differ by target, so the lint fires
// on some and not on others.
#[allow(clippy::large_enum_variant)]
pub enum Head {
    /// A token tagger, `set` its tags or, under BIO and BILOU, its kinds.
    Tagger {
        tagger: TokenTagger,
        set: Arc<TagSet>,
    },
    Parser {
        parser: BiaffineParser,
        relations: Arc<TagSet>,
    },
    /// A lemmatizer and the tagger its `pos_input` names.
    Lemma {
        lemmatizer: EditTreeLemmatizer,
        pos: Option<TokenTagger>,
    },
    /// A sentence boundary head.
    Sentence {
        boundary: SentenceBoundary,
    },
    /// A token split head writing syntactic words.
    Split {
        splitter: TokenSplitter,
    },
}

fn spec_taps(spec: &HeadSpec) -> usize {
    spec.layer_mix.map_or(1, |m| m.layers as usize)
}

fn pooling_of(poolings: &[WordPooling], pooling: WordPooling) -> Result<usize, String> {
    poolings.iter().position(|&q| q == pooling).ok_or_else(|| "a pooling no head asked for".into())
}

fn slice_tapped(seq: &[f32], taps: usize, hidden: usize, r: &std::ops::Range<usize>) -> Vec<f32> {
    let stride = seq.len() / taps;
    (0..taps).flat_map(|t| seq[t * stride + r.start * hidden..t * stride + r.end * hidden].iter().copied()).collect()
}

impl Head {
    pub fn spec(&self) -> &HeadSpec {
        match self {
            Head::Tagger { tagger, .. } => tagger.spec(),
            Head::Parser { parser, .. } => parser.spec(),
            Head::Lemma { lemmatizer, .. } => lemmatizer.spec(),
            Head::Sentence { boundary } => boundary.spec(),
            Head::Split { splitter } => splitter.spec(),
        }
    }

    /// The values a word each head reads, its own and its tagger's.
    pub fn hidden(&self) -> Vec<usize> {
        match self {
            Head::Tagger { tagger, .. } => vec![tagger.hidden()],
            Head::Parser { parser, .. } => vec![parser.hidden()],
            Head::Lemma { lemmatizer, pos } => {
                std::iter::once(lemmatizer.hidden()).chain(pos.as_ref().map(TokenTagger::hidden)).collect()
            }
            Head::Sentence { boundary } => vec![boundary.hidden()],
            Head::Split { splitter } => vec![splitter.hidden()],
        }
    }

    /// The poolings the head reads, its tagger's included.
    pub fn poolings(&self) -> Vec<WordPooling> {
        let own = self.spec().word_pooling;
        match self {
            Head::Lemma { pos: Some(t), .. } => vec![own, t.spec().word_pooling],
            _ => vec![own],
        }
    }

    /// Whether the head, and its tagger, each read the first of `taps`
    /// layers and no other, through a word reader that takes that layer
    /// alone (`annotate::first_tap_alone`). A sentence or split head
    /// reads its taps through a scorer of its own, and says no.
    pub fn reads_first_tap_alone(&self, taps: usize) -> bool {
        let one = |s: &HeadSpec| crate::annotate::first_tap_alone(s, taps);
        match self {
            Head::Tagger { tagger, .. } => one(tagger.spec()),
            Head::Parser { parser, .. } => one(parser.spec()),
            Head::Lemma { lemmatizer, pos } => one(lemmatizer.spec()) && pos.as_ref().is_none_or(|t| one(t.spec())),
            Head::Sentence { .. } | Head::Split { .. } => false,
        }
    }

    /// The layer taps the head reads, its tagger's included.
    pub fn taps(&self) -> Vec<usize> {
        match self {
            Head::Tagger { tagger, .. } => vec![tagger.taps()],
            Head::Parser { parser, .. } => vec![parser.taps()],
            Head::Lemma { lemmatizer, pos } => {
                std::iter::once(lemmatizer.taps()).chain(pos.as_ref().map(TokenTagger::taps)).collect()
            }
            Head::Sentence { boundary } => vec![spec_taps(boundary.spec())],
            Head::Split { splitter } => vec![spec_taps(splitter.spec())],
        }
    }

    /// Moves every word-BiLSTM adapter of the head (and its POS tagger) to `device` at `precision`.
    pub fn on_device_at(
        &mut self,
        device: turbo::device::Device,
        precision: turbo::device::Precision,
    ) -> Result<(), CoreError> {
        match self {
            Head::Tagger { tagger, .. } => tagger.on_device_at(device, precision),
            Head::Parser { parser, .. } => parser.on_device_at(device, precision),
            Head::Lemma { lemmatizer, pos } => {
                lemmatizer.on_device_at(device, precision)?;
                if let Some(t) = pos {
                    t.on_device_at(device, precision)?;
                }
                Ok(())
            }
            Head::Sentence { boundary } => boundary.on_device_at(device, precision),
            Head::Split { splitter } => splitter.on_device_at(device, precision),
        }
    }

    /// Where the head's own word-BiLSTM adapter runs, or `None` without one.
    pub fn lstm_device(&self) -> Option<turbo::device::Device> {
        match self {
            Head::Tagger { tagger, .. } => tagger.lstm_device(),
            Head::Parser { parser, .. } => parser.lstm_device(),
            Head::Lemma { lemmatizer, .. } => lemmatizer.lstm_device(),
            Head::Sentence { boundary } => boundary.lstm_device(),
            Head::Split { splitter } => splitter.lstm_device(),
        }
    }
}

/// Whole-view sequences, forms, and pooled features for whole-view passes.
struct Whole<'a> {
    seqs: Vec<Vec<usize>>,
    forms: Vec<Vec<&'a str>>,
    features: Vec<Vec<Vec<f32>>>,
}

/// One document's words as every head reads them: sequences of token
/// indices (or, from [`Input::of_words`], of syntactic word indices),
/// their forms, and pooled features.
pub struct Input<'a> {
    pub view: &'a View,
    pub tokens: &'a Tokens,
    pub seqs: Vec<Vec<usize>>,
    pub forms: Vec<Vec<&'a str>>,
    /// The units the sequences index: every token, or every word.
    pub count: usize,
    /// Whether the sequences index the syntactic words, not the tokens.
    pub on_words: bool,
    poolings: Vec<WordPooling>,
    features: Arc<Vec<Vec<Vec<f32>>>>,
    taps: usize,
    language: Option<&'a str>,
    whole: Option<Whole<'a>>,
    marked: Option<(&'a Words, Box<Input<'a>>)>,
}

impl<'a> Input<'a> {
    /// The words of `seqs` over `tokens`, `features[p]` their features under `poolings[p]`.
    pub fn new(
        view: &'a View,
        tokens: &'a Tokens,
        seqs: Vec<Vec<usize>>,
        poolings: Vec<WordPooling>,
        features: Arc<Vec<Vec<Vec<f32>>>>,
    ) -> Input<'a> {
        let (forms, count) = (forms_of(view, tokens, &seqs), tokens.spans.len());
        Input {
            view,
            tokens,
            seqs,
            forms,
            count,
            on_words: false,
            poolings,
            features,
            taps: 1,
            language: None,
            whole: None,
            marked: None,
        }
    }

    /// The syntactic `words` of `seqs` (word indices, [`word_sequences`]),
    /// each read by its own form as a treebank's words are in training:
    /// `features[p]` their features under `poolings[p]`. The word-anchored
    /// layers decode from it, the token-anchored ones refuse it.
    pub fn of_words(
        view: &'a View,
        tokens: &'a Tokens,
        words: &'a Words,
        seqs: Vec<Vec<usize>>,
        poolings: Vec<WordPooling>,
        features: Arc<Vec<Vec<Vec<f32>>>>,
    ) -> Input<'a> {
        let forms = word_forms(view, tokens, words, &seqs);
        let count = words.tokens.len();
        Input {
            view,
            tokens,
            seqs,
            forms,
            count,
            on_words: true,
            poolings,
            features,
            taps: 1,
            language: None,
            whole: None,
            marked: None,
        }
    }

    /// Gives a token input the read of the same sentences with the marks the
    /// tokens leave out: `words` is [`marked_words`] and `read` an input
    /// [`of_words`](Input::of_words) over it. The token-anchored
    /// layers that read the marks ([`HeadLayer::WITH_MARKS`]) are decoded
    /// from `read` where there is one, and no other layer.
    pub fn with_marks(mut self, words: &'a Words, read: Input<'a>) -> Input<'a> {
        self.marked = Some((words, Box::new(read)));
        self
    }

    /// Sets the number of encoder layer taps present in `features`.
    pub fn with_taps(mut self, taps: usize) -> Input<'a> {
        self.taps = taps;
        self
    }

    /// Each sequence's features under `pooling`.
    pub fn features(&self, pooling: WordPooling) -> Result<&[Vec<f32>], String> {
        Ok(&self.features[pooling_of(&self.poolings, pooling)?])
    }

    /// Every pooling's features of every sequence, shared with the read.
    pub fn shared_features(&self) -> Arc<Vec<Vec<Vec<f32>>>> {
        Arc::clone(&self.features)
    }

    pub fn tapped(&self, pooling: WordPooling, taps: usize) -> Result<std::borrow::Cow<'_, [Vec<f32>]>, String> {
        Ok(tail_taps(self.features(pooling)?, self.taps, taps))
    }
}

mod layers;
mod marks;
mod word_layers;
pub use layers::*;
pub use marks::{READS_MARKS, marked_words};
pub(crate) use marks::{lemmas_on_tokens, marked_input, read_marked, tags_on_tokens};
pub use word_layers::{word_forms, word_sequences};

pub(crate) fn wrong_head<T>() -> Result<T, String> {
    Err("the head is of another kind than its layer".into())
}

fn language_of<'a>(spec: &HeadSpec, input: &Input<'a>) -> Option<&'a str> {
    spec.language.as_ref().and(input.language)
}

/// Writes the layers `W` from one encoder pass, each from its own head.
pub struct MultiTask<W: Outputs> {
    words: Mutex<WordEncoder>,
    heads: Vec<Head>,
    poolings: Vec<WordPooling>,
    model: ModelRef,
    execution: Execution,
    width: usize,
    tier: Option<LicenseClass>,
    language: Option<String>,
    out: PhantomData<fn() -> W>,
}

impl<W: Outputs> MultiTask<W> {
    /// The heads of the bundle at `dir` for each output of `W`.
    pub fn open(dir: &Path, names: &[Option<&str>], o: &EncoderOptions) -> Result<MultiTask<W>, CoreError> {
        Self::open_with_language(dir, names, o, None)
    }

    /// As [`open`](Self::open), selecting a language for every head.
    pub fn open_language(
        dir: &Path,
        names: &[Option<&str>],
        o: &EncoderOptions,
        language: &str,
    ) -> Result<MultiTask<W>, CoreError> {
        Self::open_with_language(dir, names, o, Some(language.to_owned()))
    }

    fn open_with_language(
        dir: &Path,
        names: &[Option<&str>],
        o: &EncoderOptions,
        language: Option<String>,
    ) -> Result<MultiTask<W>, CoreError> {
        if names.len() != W::N {
            return Err(refuse(format!("{} head names for {} outputs", names.len(), W::N)));
        }
        let bundle = Bundle::open(dir)?;
        let mut heads = W::open(&bundle, names)?;
        for (i, h) in heads.iter().enumerate() {
            if h.spec().kind == turbo::manifest::HeadKind::SourceSentenceBoundaryV1 {
                return Err(refuse(
                    "source boundary V1 needs its own input rows; use SentenceTagger or the progressive sentence step"
                        .into(),
                ));
            }
            if heads[..i].iter().any(|o| o.spec().name == h.spec().name) {
                return Err(refuse(format!("head {:?} is named for two outputs", h.spec().name)));
            }
        }
        if let Some(selected) = language.as_deref() {
            // A lemma head's POS dependency reads the selection too.
            let specs = heads.iter().flat_map(|head| {
                let pos = match head {
                    Head::Lemma { pos: Some(t), .. } => Some(t.spec()),
                    _ => None,
                };
                std::iter::once(head.spec()).chain(pos)
            });
            for spec in specs.filter(|spec| spec.language.is_some()) {
                let input = spec.language.as_ref().expect("filtered language input");
                if !input.languages.iter().any(|known| known == selected) {
                    return Err(refuse(format!(
                        "unknown language {selected:?} for head {:?}: one of {}",
                        spec.name,
                        input.languages.join(", ")
                    )));
                }
            }
        }
        let taps = heads.iter().flat_map(Head::taps).max().unwrap_or(1);
        let words = open_words(dir, o, taps)?;
        for h in &heads {
            if let Some(&n) = h.hidden().iter().find(|&&n| n != words.hidden()) {
                let name = &h.spec().name;
                return Err(refuse(format!(
                    "head {name:?} reads {n} values a word, the encoder gives {}",
                    words.hidden()
                )));
            }
        }
        let (dev, prec) = words.lstm_target();
        for h in &mut heads {
            h.on_device_at(dev, prec)?;
        }
        let mut poolings: Vec<WordPooling> = Vec::new();
        for p in heads.iter().flat_map(Head::poolings) {
            if !poolings.contains(&p) {
                poolings.push(p);
            }
        }
        Ok(MultiTask {
            model: model_ref(&bundle),
            execution: words.execution().clone(),
            width: words.width(),
            tier: bundle.manifest.license_tier(),
            words: Mutex::new(words),
            heads,
            poolings,
            language,
            out: PhantomData,
        })
    }

    /// Each output's head, in output order.
    pub fn heads(&self) -> &[Head] {
        &self.heads
    }

    /// The bundle's licence tier (`Manifest::license_tier`): the strictest
    /// class of its encoder and of every head's training corpora.
    pub fn license_tier(&self) -> Option<LicenseClass> {
        self.tier
    }

    /// Rows the encoder has read so far.
    pub fn rows(&self) -> u64 {
        self.words.lock().unwrap_or_else(PoisonError::into_inner).rows()
    }

    /// Every output layer over the tokens of the view (`WordEncoder::reads`).
    pub fn layers(
        &self,
        view: &View,
        tokens: &Tokens,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<W, String> {
        let boundary = if sentences.is_none() && tokens.sentence.is_none() {
            self.heads.iter().find_map(|h| if let Head::Sentence { boundary } = h { Some(boundary) } else { None })
        } else {
            None
        };
        let marks = if W::WITH_MARKS.contains(&true) { marked_words(view, tokens)? } else { None };
        let Some(boundary) = boundary else {
            let seqs = HeadRunner::sequences(view, tokens, sentences)?;
            let mut words = self.words.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(marks) = marks.as_ref().filter(|_| !W::WITH_MARKS.contains(&false)) {
                // No head reads the tokens alone.
                let read = read_marked(&mut words, view, tokens, marks, &seqs, subwords, &self.poolings)?;
                drop(words);
                let read = Input { language: self.language.as_deref(), ..read };
                let input = Input::new(view, tokens, seqs, Vec::new(), Arc::default()).with_marks(marks, read);
                return W::write(&self.heads, &input);
            }
            let read = words.token_features_pooled(view, tokens, &seqs, subwords, &self.poolings);
            let (taps, features) = (words.taps(), Arc::new(read.map_err(|failure| failure.detail)?));
            let marked = self.marked(&mut words, view, tokens, marks.as_ref(), &seqs, false, &features)?;
            drop(words);
            let input = Input {
                language: self.language.as_deref(),
                marked,
                ..Input::new(view, tokens, seqs, self.poolings.clone(), features).with_taps(taps)
            };
            return W::write(&self.heads, &input);
        };
        let all = Tokens { spans: tokens.spans.clone(), sentence: None };
        let whole_seqs = HeadRunner::sequences(view, &all, None)?;
        let mut words = self.words.lock().unwrap_or_else(PoisonError::into_inner);
        let (hidden, taps) = (words.hidden(), words.taps());
        let whole_features = words
            .token_features_pooled(view, &all, &whole_seqs, subwords, &self.poolings)
            .map_err(|failure| failure.detail)?;
        let whole_forms = forms_of(view, &all, &whole_seqs);
        let p = pooling_of(&self.poolings, boundary.spec().word_pooling)?;
        let bf = tail_taps(&whole_features[p], taps, spec_taps(boundary.spec()));
        let ranges = sentence_ranges(boundary, &bf, &whole_forms).map_err(|e| e.to_string())?;
        let seqs: Vec<Vec<usize>> = ranges.iter().map(|r| whole_seqs[0][r.clone()].to_vec()).collect();
        let forms = ranges.iter().map(|r| whole_forms[0][r.clone()].to_vec()).collect();
        let features: Arc<Vec<Vec<Vec<f32>>>> = Arc::new(
            whole_features
                .iter()
                .map(|wf| ranges.iter().map(|r| slice_tapped(&wf[0], taps, hidden, r)).collect())
                .collect(),
        );
        let marked = self.marked(&mut words, view, tokens, marks.as_ref(), &seqs, true, &features)?;
        drop(words);
        let whole = Some(Whole { seqs: whole_seqs, forms: whole_forms, features: whole_features });
        let input = Input {
            view,
            tokens,
            seqs,
            forms,
            count: tokens.spans.len(),
            on_words: false,
            poolings: self.poolings.clone(),
            features,
            taps,
            language: self.language.as_deref(),
            whole,
            marked,
        };
        W::write(&self.heads, &input)
    }

    /// The read with the marks the tokens leave out, beside the token read:
    /// a sentence without a mark keeps the token read's `features`.
    #[allow(clippy::too_many_arguments)]
    fn marked<'a>(
        &'a self,
        encoder: &mut WordEncoder,
        view: &'a View,
        tokens: &'a Tokens,
        words: Option<&'a Words>,
        seqs: &[Vec<usize>],
        whole: bool,
        features: &[Vec<Vec<f32>>],
    ) -> Result<Option<(&'a Words, Box<Input<'a>>)>, String> {
        let Some(words) = words else { return Ok(None) };
        let unmarked = |_: &mut WordEncoder, plain: &[usize]| {
            Ok(features.iter().map(|per| plain.iter().map(|&s| per[s].clone()).collect()).collect())
        };
        let read = marked_input(encoder, view, tokens, words, seqs, &self.poolings, (!whole).then_some(unmarked))?;
        Ok(Some((words, Box::new(Input { language: self.language.as_deref(), ..read }))))
    }
}

impl<W: Outputs> Annotator for MultiTask<W> {
    const ID: &'static str = "turbo-tagger-multitask";
    type Reads = (View, Tokens, Option<Subwords>, Option<Sentences>);
    type Writes = W;

    fn annotate(&self, (view, tokens, subwords, sentences): Refs<'_, Self>) -> Result<W, Error> {
        self.layers(view, tokens, sentences, subwords)
            .map_err(|detail| Error::Annotator { annotator: Self::ID, detail })
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.execution.clone())
    }

    fn config_hash(&self) -> u64 {
        let mut h = Fnv1a::new();
        for (head, &with_marks) in self.heads.iter().zip(W::WITH_MARKS) {
            h.str(&head.spec().name);
            if with_marks {
                h.str(READS_MARKS);
            }
        }
        if let Some(language) = &self.language {
            h.str(language);
        }
        h.u64(self.width as u64).finish()
    }
}
