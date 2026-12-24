//! The content words around each mention of a document, which the context
//! signal of the score compares with a candidate's own words.
//!
//! A document's words are held once, and a sentence's words once per
//! sentence. A mention adds only its own words, which count as no context.
//! Memory therefore grows with the text and not with text times mentions.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::Arc;

use turbo_analysis::Span;
use turbo_analysis_layers::Sentences;

use crate::providers::{KbProvider, RawCandidate};
use crate::scorer::context_overlap;
use crate::similarity::extract_context_terms;

type Terms = Arc<HashSet<String>>;

/// The words around the mentions of one document, in the order the mentions
/// were pushed.
pub(crate) struct MentionContexts<'a> {
    text: &'a str,
    /// The start and end column of the sentences, sorted and disjoint.
    sentences: Option<(&'a [u32], &'a [u32])>,
    document: Terms,
    /// The words of every stretch of text a mention has asked for.
    stretches: HashMap<(usize, usize), Terms>,
    mentions: Vec<MentionContext>,
}

struct MentionContext {
    own: HashSet<String>,
    local: Terms,
    /// Whether the document has any word that is not the mention's own.
    any: bool,
}

impl<'a> MentionContexts<'a> {
    pub(crate) fn new(text: &'a str, sentences: Option<&'a Sentences>, mentions: usize) -> Self {
        let document: Terms = Arc::new(extract_context_terms(text).into_iter().collect());
        let stretches = HashMap::from([((0, text.len()), Arc::clone(&document))]);
        let sentences = sentences.map(|s| s.spans.columns());
        Self { text, sentences, document, stretches, mentions: Vec::with_capacity(mentions) }
    }

    /// Adds a mention of `envelope` over `fragments`. Its local context is
    /// the sentence that holds it, else the stretch `window` gives, else the
    /// whole document. A window is cut to the text, and one that ends before
    /// it starts holds no words.
    pub(crate) fn push(
        &mut self,
        envelope: Span,
        fragments: impl Iterator<Item = Span>,
        window: impl FnOnce() -> Option<Range<usize>>,
    ) {
        let text = self.text;
        let own: HashSet<String> =
            fragments.flat_map(|f| extract_context_terms(text.get(f.range()).unwrap_or_default())).collect();
        let cut = |w: Range<usize>| {
            let start = w.start.min(text.len());
            start..w.end.clamp(start, text.len())
        };
        let stretch = self.sentence_of(envelope).or_else(|| window().map(cut));
        let stretch = stretch.filter(|r| text.get(r.clone()).is_some());
        let stretch = stretch.unwrap_or(0..text.len());
        let local = self
            .stretches
            .entry((stretch.start, stretch.end))
            .or_insert_with(|| Arc::new(extract_context_terms(&text[stretch]).into_iter().collect()));
        let local = Arc::clone(local);
        let any = has_other(&local, &own) || has_other(&self.document, &own);
        self.mentions.push(MentionContext { own, local, any });
    }

    fn sentence_of(&self, envelope: Span) -> Option<Range<usize>> {
        let (starts, ends) = self.sentences?;
        let i = starts.partition_point(|&s| s <= envelope.start).checked_sub(1)?;
        (envelope.end <= ends[i]).then(|| starts[i] as usize..ends[i] as usize)
    }

    /// [`crate::context_overlap_score`] of every candidate of every mention.
    pub(crate) fn scores(&self, candidates: &[Vec<RawCandidate>], providers: &[&dyn KbProvider]) -> Vec<Vec<f64>> {
        debug_assert_eq!(candidates.len(), self.mentions.len());
        let of = |(m, cands): (&MentionContext, &Vec<RawCandidate>)| {
            let near = |t: &str| m.local.contains(t) && !m.own.contains(t);
            let anywhere = |t: &str| self.document.contains(t) && !m.own.contains(t);
            cands.iter().map(|c| context_overlap(c, m.any, near, anywhere, providers)).collect()
        };
        self.mentions.iter().zip(candidates).map(of).collect()
    }
}

/// Whether `terms` holds a word that `own` does not.
fn has_other(terms: &HashSet<String>, own: &HashSet<String>) -> bool {
    terms.len() > own.len() || terms.iter().any(|t| !own.contains(t))
}

#[cfg(test)]
mod tests {
    use turbo_analysis::{Spans, ViewId};

    use super::*;
    use crate::context_overlap_score;

    const TEXT: &str = "Solar panel output fell. The grid operator bought battery storage from Solar panel makers. \
                        Wind and grid storage grew";

    struct Kb;

    impl KbProvider for Kb {
        fn provider_id(&self) -> &str {
            "kb"
        }
        fn generate_candidates(
            &self,
            _: &str,
            _: Option<(&turbo_vector_index::Space, &[f32])>,
            _: usize,
            _: f64,
        ) -> Vec<RawCandidate> {
            Vec::new()
        }
        fn lookup_by_id(&self, _: &str) -> Option<RawCandidate> {
            None
        }
        fn term_idf(&self, term: &str) -> f64 {
            term.len() as f64
        }
        fn fingerprint(&self) -> u64 {
            0
        }
    }

    fn candidate(words: &str) -> RawCandidate {
        RawCandidate {
            kb_id: "id".into(),
            provider_id: "kb".into(),
            canonical_name: "name".into(),
            matched_alias: "name".into(),
            alias_prior: 1.0,
            popularity_prior: 0.5,
            match_similarity: 1.0,
            entity_types: Vec::new(),
            context_terms: words.split_whitespace().map(str::to_owned).collect(),
            related_ids: Vec::new(),
            vector_score: None,
        }
    }

    fn sentences(ends: &[usize]) -> Sentences {
        let mut spans = Spans::new(ViewId::SOURCE);
        let mut start = 0;
        for &end in ends {
            spans.push(Span::new(start, end as u32));
            start = end as u32 + 1;
        }
        Sentences { spans }
    }

    fn at(needle: &str, nth: usize) -> Span {
        let start = TEXT.match_indices(needle).nth(nth).unwrap().0;
        Span::new(start as u32, (start + needle.len()) as u32)
    }

    fn words(text: &str) -> HashSet<String> {
        extract_context_terms(text).into_iter().collect()
    }

    /// Each score equals the one over two sets built for that mention alone.
    #[test]
    fn scores_equal_those_over_sets_built_per_mention() {
        let first = TEXT.find(". ").unwrap() + 1;
        let second = TEXT.rfind(". ").unwrap() + 1;
        let sents = sentences(&[first, second]);
        // The last stretch lies in no sentence: a window, then none.
        let mentions = [
            (vec![at("Solar panel", 0)], 0..first, None),
            (vec![at("Solar panel", 1)], first + 1..second, None),
            (vec![at("battery", 0), at("makers", 0)], first + 1..second, None),
            (vec![at("grid", 1)], second + 1..TEXT.len(), Some(second + 1..TEXT.len())),
            (vec![at("Wind", 0)], 0..TEXT.len(), None),
        ];
        let mut contexts = MentionContexts::new(TEXT, Some(&sents), mentions.len());
        for (frags, _, window) in &mentions {
            let envelope = Span::new(frags[0].start, frags[frags.len() - 1].end);
            contexts.push(envelope, frags.iter().copied(), || window.clone());
        }
        let candidates: Vec<RawCandidate> =
            ["", "solar", "grid storage", "battery makers output", "wind solar panel grew", "absent"]
                .map(candidate)
                .to_vec();
        let got = contexts.scores(&vec![candidates.clone(); mentions.len()], &[&Kb]);
        for ((frags, local, _), got) in mentions.iter().zip(got) {
            let own: HashSet<String> = frags.iter().flat_map(|f| words(&TEXT[f.range()])).collect();
            let local = words(&TEXT[local.clone()]).difference(&own).cloned().collect();
            let document = words(TEXT).difference(&own).cloned().collect();
            let want: Vec<f64> =
                candidates.iter().map(|c| context_overlap_score(c, &local, &document, &[&Kb])).collect();
            assert_eq!(got, want, "mention {frags:?}");
        }
    }

    /// A document that is only the mention gives no context.
    #[test]
    fn a_mention_that_is_the_whole_text_has_no_context() {
        let mut contexts = MentionContexts::new("Solar panel", None, 1);
        contexts.push(Span::new(0, 11), [Span::new(0, 11)].into_iter(), || None);
        let cand = candidate("solar panel energy");
        let want = context_overlap_score(&cand, &HashSet::new(), &HashSet::new(), &[&Kb]);
        assert_eq!(contexts.scores(&[vec![cand]], &[&Kb]), [[want]]);
    }

    /// A window that ends before it starts holds no words, and one that runs
    /// past the text is cut to it. Neither is read as the whole document.
    #[test]
    fn a_window_is_cut_to_the_text_and_one_that_ends_before_it_starts_holds_no_words() {
        let span = at("battery", 0);
        let cand = candidate("grid storage operator");
        let score = |window: Range<usize>| {
            let mut contexts = MentionContexts::new(TEXT, None, 1);
            contexts.push(span, [span].into_iter(), || Some(window));
            contexts.scores(&[vec![cand.clone()]], &[&Kb])[0][0]
        };
        let own = words("battery");
        let document: HashSet<String> = words(TEXT).difference(&own).cloned().collect();
        let over = |local: &str| context_overlap_score(&cand, &words(local), &document, &[&Kb]);
        let tail = TEXT.rfind("Wind").unwrap();
        assert_ne!(over(""), over(&TEXT[tail..]));
        assert_ne!(over(&TEXT[tail..]), over(TEXT));
        assert_eq!(score(span.end as usize..span.start as usize), over(""));
        assert_eq!(score(tail..TEXT.len() + 9), over(&TEXT[tail..]));
        assert_eq!(score(TEXT.len() + 1..TEXT.len() + 9), over(""));
    }

    /// The words held grow with the text, not with text times mentions.
    #[test]
    fn mentions_share_the_words_of_the_document_and_of_their_sentence() {
        let held = |mentions: usize| {
            let text: String = (0..mentions).map(|i| format!("alpha{i} beta{i} gamma{i} ")).collect();
            let mut contexts = MentionContexts::new(&text, None, mentions);
            for i in 0..mentions {
                let start = text.find(&format!("beta{i} ")).unwrap() as u32;
                let span = Span::new(start, start + format!("beta{i}").len() as u32);
                contexts.push(span, [span].into_iter(), || None);
            }
            let shared: usize = contexts.stretches.values().map(|s| s.len()).sum();
            shared + contexts.mentions.iter().map(|m| m.own.len()).sum::<usize>()
        };
        assert_eq!(held(50), 200);
        assert_eq!(held(200), 800);
    }
}
