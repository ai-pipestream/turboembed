//! The word-anchored layers a bundle's tagging heads write when they read
//! the syntactic words (`turbo:words`) in place of the tokens (#4476):
//! [`WordPosTags`], [`MorphFeatures<Words>`], [`WordDependencies`] and
//! [`WordLemmas`], each from the head that writes the token-anchored
//! layer of the same id.
//!
//! A head trained on a Universal Dependencies treebank learned from the
//! treebank's words: `did` and `n't`, `de` and `el`. The search tokens
//! keep `didn't` and `del` whole. With a token split head's words to
//! read, each word is tokenized on its own by its form
//! (`WordEncoder::features_pooled`), which is the read the trainer makes
//! of a treebank's words, and every row of a layer is one word.
//!
//! A treebank's words include its punctuation, which the search tokens
//! leave out. The split head's layer holds each such mark as a word
//! outside every token (`Words::from_splits_and_marks`), so a sentence is
//! read with its commas and its full stop, and a parser has the words its
//! `punct` arcs go to (#4495).

use turbo::bundle::Bundle;
use turbo::manifest::{HeadKind, HeadSpec};
use turbo::status::Error as CoreError;
use turbo_analysis::{Ix, IxRange, View};
use turbo_analysis_layers::{
    Dependencies, Lemmas, MorphFeatures, PosTags, Strs, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};

use super::layers::{HeadLayer, anchored, decode_lemmas, decode_parses, decode_tags};
use super::{Head, Input};
use crate::annotate::{outside, tags_of};
use crate::lemma::lemma_strs;
use crate::parse::dep_layer;

/// Each token sequence's syntactic words, as word indices in order: the
/// words whose tokens the sequence holds, and the marks that are its own
/// (`Words::of_token_runs`): the punctuation between its tokens, and of
/// the punctuation around it what belongs to it and not to the sequence
/// before or after. A sequence is a run of tokens
/// (`HeadRunner::sequences`); a word whose tokens lie in two sequences is
/// refused, and so is a word in none.
pub fn word_sequences(
    text: &str,
    tokens: &Tokens,
    words: &Words,
    token_seqs: &[Vec<usize>],
) -> Result<Vec<Vec<usize>>, String> {
    let ranges = &words.tokens;
    let mut runs = Vec::with_capacity(token_seqs.len());
    for seq in token_seqs {
        let (Some(&a), Some(&b)) = (seq.first(), seq.last()) else { return Err("an empty sentence".into()) };
        if b + 1 - a != seq.len() {
            return Err("a sentence whose tokens are not a run of the view's".into());
        }
        let first = ranges.partition_point(|r| r.end.get() <= a);
        let last = first + ranges[first..].partition_point(|r| r.start.get() <= b);
        if ranges[first..last].iter().any(|r| r.start.get() < a || r.end.get() > b + 1) {
            return Err("a word crosses a sentence boundary".into());
        }
        runs.push(IxRange::new(a as u32, b as u32 + 1));
    }
    let of = words.of_token_runs(text, tokens, &runs)?;
    if of.iter().map(IxRange::len).sum::<usize>() != ranges.len() {
        return Err(outside("word"));
    }
    Ok(of.iter().map(|r| (r.start.get()..r.end.get()).collect()).collect())
}

/// Each word sequence's forms: a word's explicit form, its subspan of
/// its token, or its token's text (`Words::form`).
pub fn word_forms<'a>(view: &'a View, tokens: &Tokens, words: &'a Words, seqs: &[Vec<usize>]) -> Vec<Vec<&'a str>> {
    let text = view.text();
    seqs.iter().map(|s| s.iter().map(|&w| words.form(Ix::new(w as u32), text, tokens)).collect()).collect()
}

impl HeadLayer for WordPosTags {
    const KIND: HeadKind = PosTags::KIND;
    fn open(bundle: &Bundle, spec: &HeadSpec) -> Result<Head, CoreError> {
        PosTags::open(bundle, spec)
    }
    fn write(head: &Head, input: &Input<'_>) -> Result<Self, String> {
        let unit = anchored::<Self>(input, true)?;
        let (set, decoded) = decode_tags(head, input)?;
        let (tags, prob) = tags_of(input.count, &input.seqs, &decoded).ok_or_else(|| outside(unit))?;
        Ok(WordPosTags { tagset: set.clone(), tags, prob: Some(prob) })
    }
}

impl HeadLayer for MorphFeatures<Words> {
    const KIND: HeadKind = MorphFeatures::<Tokens>::KIND;
    fn open(bundle: &Bundle, spec: &HeadSpec) -> Result<Head, CoreError> {
        MorphFeatures::<Tokens>::open(bundle, spec)
    }
    fn write(head: &Head, input: &Input<'_>) -> Result<Self, String> {
        let unit = anchored::<Self>(input, true)?;
        let (set, decoded) = decode_tags(head, input)?;
        let (tags, _) = tags_of(input.count, &input.seqs, &decoded).ok_or_else(|| outside(unit))?;
        let mut feats = Strs::default();
        for &t in &tags {
            feats.push(set.label(t));
        }
        Ok(MorphFeatures::new(feats))
    }
}

impl HeadLayer for WordDependencies {
    const KIND: HeadKind = Dependencies::<Tokens>::KIND;
    fn open(bundle: &Bundle, spec: &HeadSpec) -> Result<Head, CoreError> {
        Dependencies::<Tokens>::open(bundle, spec)
    }
    fn write(head: &Head, input: &Input<'_>) -> Result<Self, String> {
        let unit = anchored::<Self>(input, true)?;
        let (relations, parses) = decode_parses(head, input)?;
        dep_layer(input.count, unit, &input.seqs, &parses, relations)
    }
}

impl HeadLayer for WordLemmas {
    const KIND: HeadKind = Lemmas::KIND;
    fn open(bundle: &Bundle, spec: &HeadSpec) -> Result<Head, CoreError> {
        Lemmas::open(bundle, spec)
    }
    fn write(head: &Head, input: &Input<'_>) -> Result<Self, String> {
        let unit = anchored::<Self>(input, true)?;
        Ok(WordLemmas { lemma: lemma_strs(input.count, unit, &input.seqs, decode_lemmas(head, input)?)? })
    }
}
