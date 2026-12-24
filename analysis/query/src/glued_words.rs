//! Words that an invisible separator joins to a comparison inside one
//! token (`know<U+2060>less<U+2060>than 3 hours`). The filter takes only
//! the words of the comparison, so the others stay in the free text and
//! in the residual terms, as in the spaced form (#4292).

use turbo_analysis::{Error, Span, Spans, View};
use turbo_analysis_layers::Tokens;
use turbo_chunker::terms::{IndexedTerms, Vocabulary};
use turbo_stopword::Stopwords;

use crate::one_pass_filters::{CUE_SEPARATORS, cue_parts};

/// A word no filter covers inside a token that a filter reaches into.
pub(crate) struct GluedWord {
    /// The token, as the caller numbers its tokens.
    pub(crate) token: usize,
    /// The word in the source.
    pub(crate) span: Span,
    /// The word as the index has it, folded and stemmed as a token is.
    pub(crate) term: String,
    pub(crate) is_stopword: bool,
}

/// The words of `tokens` (a number and a source span each, in order) that
/// `filters` leave uncovered. `normalize` runs the lexical annotators of
/// the caller's tokens over the words in `view`, and a word they have no
/// term for drops out, as such a token does.
pub(crate) fn glued_words(
    src: &str,
    view: &View,
    tokens: impl Iterator<Item = (usize, Span)>,
    filters: &[Span],
    normalize: impl FnOnce(&Tokens) -> Result<(Vocabulary, IndexedTerms, Stopwords), Error>,
) -> Result<Vec<GluedWord>, Error> {
    if !src.contains(CUE_SEPARATORS) {
        return Ok(Vec::new());
    }
    let mut words = Vec::new();
    let mut spans = Spans::new(view.id());
    for (token, span) in tokens {
        if !filters.iter().any(|f| f.overlaps(span)) {
            continue;
        }
        for (at, part) in cue_parts(&src[span.range()]) {
            let start = span.start + at as u32;
            let word = Span::new(start, start + part.len() as u32);
            let mapped =
                if view.id() == turbo_analysis::ViewId::SOURCE { word } else { view.alignment().span_to_child(word) };
            if !mapped.is_empty() && !filters.iter().any(|f| f.overlaps(word)) {
                words.push((token, word));
                spans.push(mapped);
            }
        }
    }
    if words.is_empty() {
        return Ok(Vec::new());
    }
    let (vocab, indexed, stopwords) = normalize(&Tokens { spans, sentence: None })?;
    let term = |i: usize| indexed.term.get(i).copied().flatten().map(|ix| vocab.get(ix).to_owned());
    let stop = |i: usize| stopwords.stop.get(i).copied().unwrap_or(false);
    Ok(words
        .into_iter()
        .enumerate()
        .filter_map(|(i, (token, span))| Some(GluedWord { token, span, term: term(i)?, is_stopword: stop(i) }))
        .collect())
}
