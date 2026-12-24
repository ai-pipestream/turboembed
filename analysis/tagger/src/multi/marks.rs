//! The read behind [`Dependencies<Tokens>`](turbo_analysis_layers::Dependencies):
//! each sentence with the punctuation its tokens leave out.
//!
//! A parser is trained on a treebank's words, commas and full stops among
//! them, and a comma is what tells it that `watched` in `followed Fogg,
//! watched him and sent a telegram` starts a second verb of a list. The
//! search tokens hold no punctuation, so a parser that reads them alone
//! reads a sentence no treebank has. With no split head to give words,
//! each token is one word here and every punctuation mark between the
//! tokens another (`Words::from_tokens_and_marks`). The parse is of those
//! words, and `Words::project_dependencies` leaves the marks out of the
//! tree it gives the tokens.

use std::sync::Arc;

use turbo::manifest::WordPooling;
use turbo_analysis::{Layer as _, View};
use turbo_analysis_layers::{Tokens, Words};

use super::{Input, slice_tapped, word_forms, word_sequences};
use crate::annotate::forms_of;
use crate::words::WordEncoder;

/// Each pooling's features of each sequence.
type Features = Vec<Vec<Vec<f32>>>;

/// Hashed into the configuration of a step that parses this read, so a
/// tree made from the tokens alone is not taken for one of its own.
pub const READS_MARKS: &str = "words and marks";

/// The tokens and the marks they leave out as words, or `None` where they
/// leave none out: the tokens are then all a parser needs.
pub fn marked_words(view: &View, tokens: &Tokens) -> Result<Option<Words>, String> {
    let words = Words::from_tokens_and_marks(view.text(), tokens)?;
    Ok((words.len() > tokens.spans.len()).then_some(words))
}

/// The input over `words` ([`marked_words`]) for the token sequences
/// `token_seqs`. A sequence with no mark takes its features from
/// `unmarked`, which is given those sequences' indices; the others are
/// read by their words. With no `unmarked` the sequences are the runs of
/// one read of the whole view.
pub(crate) fn marked_input<'a>(
    encoder: &mut WordEncoder,
    view: &'a View,
    tokens: &'a Tokens,
    words: &'a Words,
    token_seqs: &[Vec<usize>],
    poolings: &[WordPooling],
    unmarked: Option<impl FnOnce(&mut WordEncoder, &[usize]) -> Result<Features, String>>,
) -> Result<Input<'a>, String> {
    let seqs = word_sequences(view.text(), tokens, words, token_seqs)?;
    let forms = word_forms(view, tokens, words, &seqs);
    let taps = encoder.taps();
    let features: Features = if let Some(unmarked) = unmarked {
        let token_forms = forms_of(view, tokens, token_seqs);
        let (marked, plain): (Vec<usize>, Vec<usize>) = (0..seqs.len()).partition(|&s| forms[s] != token_forms[s]);
        let read: Vec<Vec<&str>> = marked.iter().map(|&s| forms[s].clone()).collect();
        let fresh = encoder.features_pooled(&read, poolings).map_err(|e| e.to_string())?;
        let kept = if plain.is_empty() { vec![Vec::new(); poolings.len()] } else { unmarked(encoder, &plain)? };
        fresh
            .into_iter()
            .zip(kept)
            .map(|(fresh, kept)| {
                let mut per = vec![Vec::new(); seqs.len()];
                for (&s, f) in marked.iter().zip(fresh).chain(plain.iter().zip(kept)) {
                    per[s] = f;
                }
                per
            })
            .collect()
    } else {
        let hidden = encoder.hidden();
        let fresh = encoder.features_pooled(&[forms.concat()], poolings).map_err(|e| e.to_string())?;
        let mut at = 0;
        let ranges: Vec<_> = seqs
            .iter()
            .map(|s| {
                at += s.len();
                at - s.len()..at
            })
            .collect();
        fresh.iter().map(|f| ranges.iter().map(|r| slice_tapped(&f[0], taps, hidden, r)).collect()).collect()
    };
    Ok(Input::of_words(view, tokens, words, seqs, poolings.to_vec(), Arc::new(features)).with_taps(taps))
}
