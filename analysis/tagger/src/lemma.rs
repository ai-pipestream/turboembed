//! The lemma annotator over a bundle's edit-tree lemmatizer head
//! (`HEAD_EDIT_TREE_LEMMATIZER`): each sentence's words are pooled on the
//! device as for the taggers; with a `pos_input`, the named tagger head
//! tags them first on the host; the core's `EditTreeLemmatizer` then picks
//! each word's tree and applies it.
//!
//! A [`LemmaDictionary`] may stand over the head: where it lists a lemma
//! for a word and its tag, that lemma is written and the head's is not. A
//! dictionary is any `Fn(form, tag) -> Option<String>`, so a Morfologik or
//! WordNet Morphy lookup plugs in as a closure; a lookup that answers a
//! miss with a placeholder (Morphy's `"O"`) maps it to None.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use turbo::bundle::Bundle;
use turbo::head::run::{LemmaTags, lemmatize_sequences_language};
use turbo::head::{EditTreeLemmatizer, TokenTagger};
use turbo::manifest::{HeadKind, WordPooling};
use turbo::status::Error as CoreError;
use turbo_analysis::{Annotator, Error, Execution, Fnv1a, Layer, ModelRef, Refs, View};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Lemmas, Sentences, Strs, Subwords, Tokens};

use crate::annotate::{HeadRunner, find_head, forms_of, model_ref, open_words, outside, refuse, tail_taps};
use crate::multi::{READS_MARKS, lemmas_on_tokens, marked_words, read_marked};
use crate::words::WordEncoder;

pub use turbo::head::run::LemmaDictionary;

/// A dictionary and the name that keys it in the config hash.
struct Dictionary {
    id: String,
    lookup: Box<dyn LemmaDictionary>,
}

/// Writes the lemma layer from an edit-tree lemmatizer head.
pub struct Lemmatizer {
    words: Mutex<WordEncoder>,
    head: EditTreeLemmatizer,
    /// The tagger the head's `pos_input` names.
    pos: Option<TokenTagger>,
    dictionary: Option<Dictionary>,
    model: ModelRef,
    execution: Execution,
    width: usize,
}

impl Lemmatizer {
    /// The head named `name` in the bundle at `dir`, or with no name the
    /// one head whose `layer` is the lemma layer's id, and the tagger
    /// head its `pos_input` names.
    pub fn open(dir: &Path, name: Option<&str>, o: &EncoderOptions) -> Result<Lemmatizer, CoreError> {
        let bundle = Bundle::open(dir)?;
        let spec = find_head(&bundle, name, Lemmas::ID, HeadKind::EditTreeLemmatizer)?;
        let mut head = EditTreeLemmatizer::load(&bundle, &spec.name)?;
        let mut pos = match &spec.pos_input {
            Some(p) => Some(TokenTagger::load(&bundle, &p.head)?),
            None => None,
        };
        let taps = head.taps().max(pos.as_ref().map_or(1, TokenTagger::taps));
        let words = open_words(dir, o, taps)?;
        for hidden in std::iter::once(head.hidden()).chain(pos.as_ref().map(TokenTagger::hidden)) {
            if hidden != words.hidden() {
                return Err(refuse(format!(
                    "the head reads {hidden} values a word, the encoder gives {}",
                    words.hidden()
                )));
            }
        }
        let (dev, prec) = words.lstm_target();
        head.on_device_at(dev, prec)?;
        if let Some(t) = &mut pos {
            t.on_device_at(dev, prec)?;
        }
        Ok(Lemmatizer {
            model: model_ref(&bundle),
            execution: words.execution().clone(),
            width: words.width(),
            words: Mutex::new(words),
            head,
            pos,
            dictionary: None,
        })
    }

    /// This lemmatizer with `lookup` over the head, `id` naming it in the
    /// config hash (a dictionary file's digest, say).
    pub fn with_dictionary(mut self, id: &str, lookup: impl LemmaDictionary + 'static) -> Lemmatizer {
        self.dictionary = Some(Dictionary { id: id.to_owned(), lookup: Box::new(lookup) });
        self
    }

    pub fn head(&self) -> &EditTreeLemmatizer {
        &self.head
    }

    /// The tagger the head reads tags from, if it reads any.
    pub fn pos(&self) -> Option<&TokenTagger> {
        self.pos.as_ref()
    }

    /// Each sequence of words lemmatized.
    pub fn lemmatize(&self, sequences: &[Vec<&str>]) -> Result<Vec<Vec<String>>, CoreError> {
        let mut words = self.words.lock().unwrap_or_else(PoisonError::into_inner);
        let mut read = |poolings: &[WordPooling]| words.features_pooled(sequences, poolings);
        let (head, pos) = self.features(&mut read)?;
        drop(words);
        self.lemmas_of(&head, pos.as_deref(), sequences)
    }

    /// Rows the encoder has read so far: one a window, however many
    /// poolings the heads take from it.
    pub fn rows(&self) -> u64 {
        self.words.lock().unwrap_or_else(PoisonError::into_inner).rows()
    }

    /// The word features the head reads and, when the tagger pools words
    /// another way, the tagger's, both from one read of each window.
    #[allow(clippy::type_complexity)]
    fn features<E>(
        &self,
        read: &mut dyn FnMut(&[WordPooling]) -> Result<Vec<Vec<Vec<f32>>>, E>,
    ) -> Result<(Vec<Vec<f32>>, Option<Vec<Vec<f32>>>), E> {
        let pooling = self.head.spec().word_pooling;
        match &self.pos {
            Some(t) if t.spec().word_pooling != pooling => {
                let mut out = read(&[pooling, t.spec().word_pooling])?;
                let pos = out.pop().expect("two poolings");
                Ok((out.pop().expect("two poolings"), Some(pos)))
            }
            _ => Ok((read(&[pooling])?.pop().expect("one pooling"), None)),
        }
    }

    /// Each sequence's lemmas from its features, `forms` its words' text.
    fn lemmas_of(
        &self,
        head: &[Vec<f32>],
        pos: Option<&[Vec<f32>]>,
        forms: &[Vec<&str>],
    ) -> Result<Vec<Vec<String>>, CoreError> {
        let dictionary = self.dictionary.as_ref().map(|d| d.lookup.as_ref());
        let have = self.head.taps().max(self.pos.as_ref().map_or(1, TokenTagger::taps));
        let head = tail_taps(head, have, self.head.taps());
        let pos = match (&self.pos, pos) {
            (Some(t), Some(pf)) => Some(tail_taps(pf, have, t.taps())),
            (Some(t), None) if t.taps() != self.head.taps() => Some(tail_taps(&head, self.head.taps(), t.taps())),
            _ => None,
        };
        lemmas_with(&self.head, self.pos.as_ref(), dictionary, &head, pos.as_deref(), forms, None)
    }

    /// The lemma layer over every token of the view, the pieces from
    /// `subwords` when the encoder reads them (`WordEncoder::reads`). A
    /// sentence is read with the punctuation its tokens leave out, as the
    /// head was trained, and the marks' lemmas are left out
    /// (`multi/marks.rs`).
    pub fn lemmas(
        &self,
        view: &View,
        tokens: &Tokens,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<Lemmas, String> {
        let seqs = HeadRunner::sequences(view, tokens, sentences)?;
        let mut words = self.words.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(marked) = marked_words(view, tokens)? {
            let mut read = None;
            let mut features = |poolings: &[WordPooling]| -> Result<Vec<Vec<Vec<f32>>>, String> {
                let input = read_marked(&mut words, view, tokens, &marked, &seqs, subwords, poolings)?;
                let of = poolings.iter().map(|&p| input.features(p).map(<[_]>::to_vec)).collect();
                read = Some(input);
                of
            };
            let (head, pos) = self.features(&mut features)?;
            drop(words);
            let read = read.expect("features reads once");
            let lemmas = self.lemmas_of(&head, pos.as_deref(), &read.forms).map_err(|e| e.to_string())?;
            return Ok(lemmas_on_tokens(&marked, &lemma_strs(read.count, "word", &read.seqs, lemmas)?));
        }
        let mut read = |poolings: &[WordPooling]| words.token_features_pooled(view, tokens, &seqs, subwords, poolings);
        let (head, pos) = self.features(&mut read).map_err(|failure| failure.detail)?;
        drop(words);
        let forms = forms_of(view, tokens, &seqs);
        let lemmas = self.lemmas_of(&head, pos.as_deref(), &forms).map_err(|e| e.to_string())?;
        lemma_layer(tokens, &seqs, lemmas)
    }
}

impl Annotator for Lemmatizer {
    const ID: &'static str = "turbo-tagger-lemmas";
    type Reads = (View, Tokens, Option<Subwords>, Option<Sentences>);
    type Writes = (Lemmas,);

    fn annotate(&self, (view, tokens, subwords, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        crate::annotate::one_layer(Self::ID, self.lemmas(view, tokens, sentences, subwords))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.execution.clone())
    }

    fn config_hash(&self) -> u64 {
        let dictionary = self.dictionary.as_ref().map_or("", |d| d.id.as_str());
        Fnv1a::new()
            .str(&self.head.spec().name)
            .u64(self.width as u64)
            .u64(self.dictionary.is_some() as u64)
            .str(dictionary)
            .str(READS_MARKS)
            .finish()
    }
}

/// Each sequence's lemmas by `lem`, from its features (`pos` the
/// `pos_tagger`'s, when it pools words another way), `forms` its words' text;
/// `dictionary` over the head where it lists a lemma.
pub(crate) fn lemmas_with(
    lem: &EditTreeLemmatizer,
    pos_tagger: Option<&TokenTagger>,
    dictionary: Option<&dyn LemmaDictionary>,
    head: &[Vec<f32>],
    pos: Option<&[Vec<f32>]>,
    forms: &[Vec<&str>],
    language: Option<&str>,
) -> Result<Vec<Vec<String>>, CoreError> {
    lemmatize_sequences_language(lem, LemmaTags { pos_tagger, pos, given: None }, dictionary, head, forms, language)
}

/// Each unit's lemma from each sequence's lemmas, over the `n` tokens or
/// words (`what`) the sequences index.
pub(crate) fn lemma_strs(n: usize, what: &str, seqs: &[Vec<usize>], lemmas: Vec<Vec<String>>) -> Result<Strs, String> {
    let mut of: Vec<Option<String>> = vec![None; n];
    for (s, l) in seqs.iter().zip(lemmas) {
        for (&i, lemma) in s.iter().zip(l) {
            of[i] = Some(lemma);
        }
    }
    let mut lemma = Strs::default();
    for l in of {
        lemma.push(&l.ok_or_else(|| outside(what))?);
    }
    Ok(lemma)
}

/// The lemma layer from each sequence's lemmas.
pub(crate) fn lemma_layer(tokens: &Tokens, seqs: &[Vec<usize>], lemmas: Vec<Vec<String>>) -> Result<Lemmas, String> {
    Ok(Lemmas { lemma: lemma_strs(tokens.spans.len(), "token", seqs, lemmas)? })
}
