//! The read of a document's syntactic words (`turbo:words`) behind the
//! word-anchored head steps (#4476).
//!
//! A bundle's part-of-speech, morphology, lemma and dependency heads are
//! trained on a treebank's words. When the request runs the bundle's
//! token split head, those steps read its words: each word tokenized on
//! its own by its form (`WordEncoder::features_pooled`), the read the
//! trainer makes, in the windows the group's plan gives the tokens.
//!
//! The words hold the punctuation the search tokens leave out (#4495),
//! each mark a word of the sentence it belongs to
//! (`Words::of_token_runs`), so a sentence is read as a treebank writes
//! it, `She did n't answer .`, and its marks get tags and `punct` arcs.
//!
//! Where the words of a sequence are its tokens, their features are the
//! token read's and nothing is read again: a sentence with no split and
//! no punctuation costs no encoder row, and one sentence at a time only
//! the sentences holding a split or a mark are read a second time. Over
//! the whole view one split or mark changes the one sequence, which is
//! read again whole.
//!
//! Without a split head the same steps read words too
//! ([`HeadGroup::marked_input`]): each token is one, and so is each mark.
//! Where the group has no other head the tokens are not read beside them:
//! a sentence with a mark is read by its words and any other by its
//! tokens, each once.

use std::sync::{Arc, PoisonError};

use turbo_analysis::{Fnv1a, Key, View};
use turbo_analysis_embed::RunFailure;
use turbo_analysis_layers::{Sentences, Subwords, Tokens, Words};
use turbo_tagger::annotate::HeadRunner;
use turbo_tagger::multi::{Input, word_forms, word_sequences};

use super::{Cached, Features, HeadGroup};

/// The tokens of each sentence with no features read for them.
fn unread<'a>(view: &'a View, tokens: &'a Tokens, sentences: Option<&Sentences>) -> Result<Input<'a>, String> {
    let seqs = HeadRunner::sequences(view, tokens, sentences)?;
    Ok(Input::new(view, tokens, seqs, Vec::new(), Features::default()))
}

impl HeadGroup {
    /// The words of each sentence as the word-anchored heads read them:
    /// `words`' sequences over the token read's sentences, with the token
    /// read's features where a sequence's words are its tokens.
    pub(crate) fn word_input<'a>(
        &self,
        view: &'a View,
        tokens: &'a Tokens,
        words: &'a Words,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<Input<'a>, RunFailure> {
        if words.tokens_key.id() != Key::<Tokens>::DEFAULT.id() {
            return Err("the words index another token layer than the one read".into());
        }
        words.check_against(view.text(), tokens)?;
        // A group of these steps alone reads each sentence once, here.
        let on_tokens = if self.reads_tokens() {
            self.input(view, tokens, sentences, subwords)?
        } else {
            unread(view, tokens, sentences)?
        };
        let seqs = word_sequences(view.text(), tokens, words, &on_tokens.seqs)?;
        let forms = word_forms(view, tokens, words, &seqs);
        let changed: Vec<usize> = (0..seqs.len()).filter(|&s| forms[s] != on_tokens.forms[s]).collect();
        let features = if changed.is_empty() && self.reads_tokens() {
            on_tokens.shared_features()
        } else {
            self.read_words(&on_tokens, subwords, &seqs, &forms, &changed)?
        };
        Ok(Input::of_words(view, tokens, words, seqs, self.poolings.clone(), features).with_taps(self.taps))
    }

    /// Whether a head of the group reads the tokens themselves. A head that
    /// reads the whole view does.
    fn reads_tokens(&self) -> bool {
        self.heads.iter().any(|(step, _)| !step.reads_marks())
    }

    /// The tokens' sentences for the word-reading steps of a request
    /// without a split head: each to be read with the marks its tokens
    /// leave out, `words` those of `turbo_tagger::multi::marked_words`.
    pub(crate) fn marked_input<'a>(
        &self,
        view: &'a View,
        tokens: &'a Tokens,
        words: &'a Words,
        sentences: Option<&Sentences>,
        subwords: Option<&Subwords>,
    ) -> Result<Input<'a>, RunFailure> {
        let read = self.word_input(view, tokens, words, sentences, subwords)?;
        Ok(unread(view, tokens, sentences)?.with_marks(words, read))
    }

    /// The features of `forms`, each sequence's words: the `changed`
    /// sequences read by their words (the whole view as one sequence when
    /// the group reads it so), the others the token read's, or where the
    /// group makes none read by their tokens here.
    fn read_words(
        &self,
        on_tokens: &Input<'_>,
        subwords: Option<&Subwords>,
        seqs: &[Vec<usize>],
        forms: &[Vec<&str>],
        changed: &[usize],
    ) -> Result<Features, RunFailure> {
        // The token read's key (the view and its token spans), since the
        // unchanged sequences are its features, then the word forms.
        let (view, (starts, ends)) = (on_tokens.view, on_tokens.tokens.spans.columns());
        let mut h = Fnv1a::new();
        h.str(view.text()).u64(view.id().0 as u64);
        for &x in starts.iter().chain(ends) {
            h.u64(x as u64);
        }
        h.u64(u64::from(self.whole)).u64(seqs.len() as u64);
        for seq in forms {
            h.u64(seq.len() as u64);
            for form in seq {
                h.str(form);
            }
        }
        let key = h.finish();
        let mut cache = self.word_cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(c) = &*cache
            && c.key == key
            && c.seqs == seqs
        {
            return Ok(Arc::clone(&c.features));
        }
        // What the encoder reads: the whole view's words as one sequence,
        // or each changed sentence's.
        let read: Vec<Vec<&str>> = if self.whole {
            vec![forms.iter().flatten().copied().collect()]
        } else {
            changed.iter().map(|&s| forms[s].clone()).collect()
        };
        let _guard = self.scope.enter();
        let mut encoder = self.words.lock();
        encoder.set_taps(self.taps, self.alone);
        let before = encoder.rows();
        let fresh = encoder.features_pooled(&read, &self.poolings).map_err(|e| RunFailure::of(&e))?;
        let plain: Vec<usize> = (0..seqs.len()).filter(|s| !changed.contains(s)).collect();
        let by_tokens = if self.reads_tokens() || plain.is_empty() {
            None
        } else {
            let plain: Vec<Vec<usize>> = plain.iter().map(|&s| on_tokens.seqs[s].clone()).collect();
            Some(encoder.token_features_pooled(
                on_tokens.view,
                on_tokens.tokens,
                &plain,
                self.own(subwords),
                &self.poolings,
            )?)
        };
        self.rows.fetch_add(encoder.rows() - before, std::sync::atomic::Ordering::Relaxed);
        drop(encoder);
        let features: Vec<Vec<Vec<f32>>> = if self.whole {
            // The sentences' words are runs of the one sequence, in order.
            let mut ranges = Vec::with_capacity(seqs.len());
            let mut at = 0;
            for s in seqs {
                ranges.push(at..at + s.len());
                at += s.len();
            }
            self.slices(&fresh, &ranges)
        } else {
            let mut by_tokens = by_tokens.map(Vec::into_iter);
            let mut out = Vec::with_capacity(self.poolings.len());
            for (&pooling, fresh) in self.poolings.iter().zip(fresh) {
                let mut per = vec![Vec::new(); seqs.len()];
                match by_tokens.as_mut().and_then(Iterator::next) {
                    Some(own) => plain.iter().zip(own).for_each(|(&s, f)| per[s] = f),
                    None if plain.is_empty() => {}
                    None => {
                        let shared = on_tokens.features(pooling)?;
                        plain.iter().for_each(|&s| per[s] = shared[s].clone());
                    }
                }
                for (&s, f) in changed.iter().zip(fresh) {
                    per[s] = f;
                }
                out.push(per);
            }
            out
        };
        let features = Arc::new(features);
        *cache = Some(Cached { key, seqs: seqs.to_vec(), features: Arc::clone(&features) });
        Ok(features)
    }
}
