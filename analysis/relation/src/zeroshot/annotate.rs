//! Candidate selection, relation scoring, and output layers.
//!
//! The step scores only when at least one candidate pair qualifies. Its
//! first pass uses the full text and all labels. The encoder limit covers
//! the complete prompt, including labels and special tokens. When
//! `within_sentence` is enabled and `Sentences` is present, encoder context
//! overflow triggers retries for sentences with candidates, splitting
//! their label lists as needed.
//!
//! Candidates are the ordered pairs of distinct mentions (within one
//! sentence when the configuration asks and the document has sentences)
//! that at least one label admits by its domain and range. A symmetric
//! label admits a pair when either order fits. Pairs are visited head first
//! in entity layer order, then tail, then labels in request order. This
//! keeps the output order stable.

use std::sync::Arc;

use turbo_analysis::{
    Annotator, Edge, Edges, Error, Ix, Layer, ModelRef, Refs, Span, Spans, Tag, TagConcept, TagSet, View,
};
use turbo_analysis_layers::{Entities, Sentences};

use super::{Mention, RelationError, RelationLabel, RelationScorer, ZeroShotRelationConfig, check};
use crate::layer::Relations;

/// Writes `turbo:relations` and `Edges<Entities, Entities>` for the
/// caller's relation labels, scored by `S`.
pub struct ZeroShotRelationAnnotator<S: RelationScorer> {
    config: ZeroShotRelationConfig,
    scorer: S,
    kinds: Arc<TagSet>,
    hash: u64,
}

impl<S: RelationScorer> ZeroShotRelationAnnotator<S> {
    /// The annotator, or the reason the labels or limits are refused.
    pub fn new(config: ZeroShotRelationConfig, scorer: S) -> Result<Self, RelationError> {
        check(&config, &scorer)?;
        let names: Vec<&str> = config.labels.iter().map(|l| l.name.as_str()).collect();
        let concepts: Vec<TagConcept> =
            config.labels.iter().map(|l| TagConcept::new(l.iri.as_deref(), l.scheme.as_deref())).collect();
        let kinds = TagSet::try_with_concepts("relation", &names, concepts)
            .expect("check() validated relation label concept IRIs and scheme ids");
        let hash = config_hash(&config, scorer.model_ref(), scorer.confirm_sentence_scores());
        Ok(ZeroShotRelationAnnotator { config, scorer, kinds, hash })
    }

    pub fn config(&self) -> &ZeroShotRelationConfig {
        &self.config
    }

    /// The relations of one view's entities.
    pub fn extract(
        &self,
        view: &View,
        entities: &Entities,
        sentences: Option<&Sentences>,
    ) -> Result<(Relations, Edges<Entities, Entities>), RelationError> {
        check_inputs(view, entities, sentences)?;
        // Mention i is entity `rows[i]`; the doubtful entities are none.
        let least = self.config.min_entity_score;
        let rows: Vec<u32> =
            (0..entities.spans.len()).filter(|&e| !entities.is_below(e, least)).map(|e| e as u32).collect();
        let n = rows.len();
        let max = self.config.max_mentions.min(self.scorer.max_mentions());
        if n > max {
            let limit = if self.config.max_mentions <= self.scorer.max_mentions() {
                "max_mentions"
            } else {
                "scorer max_mentions"
            };
            return Err(RelationError::OverLimit { limit, max, got: n });
        }
        let tags: Vec<Tag> = rows.iter().map(|&e| entities.kind[e as usize]).collect();
        let mentions: Vec<Mention<'_>> = rows
            .iter()
            .zip(&tags)
            .map(|(&e, &tag)| Mention { span: entities.spans.get(Ix::new(e)), kind: entities.kinds.label(tag) })
            .collect();
        let sentence = sentence_of(&mentions, sentences.filter(|_| self.config.within_sentence));
        let labels = &self.config.labels;
        let words = labels.len().div_ceil(64);
        let kinds = Kinds::new(&entities.kinds, &tags, labels, words)?;
        // Entities in text order put each sentence's mentions in one run;
        // otherwise every mention is scanned against every other.
        let mut run = vec![(0usize, n); n];
        if sentence.is_sorted() {
            let mut lo = 0;
            while lo < n {
                let hi = lo + sentence[lo..].iter().take_while(|&&x| x == sentence[lo]).count();
                run[lo..hi].fill((lo, hi));
                lo = hi;
            }
        }
        let mut pairs = Vec::new();
        for h in 0..n {
            if sentence[h] == Some(usize::MAX) {
                continue;
            }
            for t in run[h].0..run[h].1 {
                if h != t && sentence[h] == sentence[t] && kinds.any(h, t) {
                    pairs.push((h as u32, t as u32));
                }
            }
            if pairs.len() > self.config.max_pairs {
                let (max, got) = (self.config.max_pairs, pairs.len());
                return Err(RelationError::OverLimit { limit: "max_pairs", max, got });
            }
        }
        let names: Vec<&str> = labels.iter().map(|l| l.name.as_str()).collect();
        let mut out = Vec::with_capacity(pairs.len() * names.len());
        if !pairs.is_empty() {
            let result = self.scorer.score(view.text(), &mentions, &pairs, &names, &mut out);
            match (result, sentences.filter(|_| self.config.within_sentence)) {
                (Err(RelationError::OverLimit { limit: "encoder max_sequence", .. }), Some(sentences)) => {
                    super::windows::score(
                        &self.scorer,
                        view.text(),
                        &mentions,
                        &pairs,
                        super::windows::Schema { config: &self.config, kinds: &kinds },
                        sentences,
                        &mut out,
                    )?;
                }
                (result, _) => result?,
            }
        }
        if out.len() != pairs.len() * names.len() {
            return Err(RelationError::BadScorerOutput(format!(
                "{} scores for {} pairs and {} labels",
                out.len(),
                pairs.len(),
                names.len()
            )));
        }
        if let Some(s) = out.iter().find(|s| !(0.0..=1.0).contains(*s)) {
            return Err(RelationError::BadScorerOutput(format!("a score outside [0, 1]: {s}")));
        }
        Ok(self.build_relations(entities.spans.view(), (&mentions, &rows), &pairs, &kinds, &out))
    }

    fn build_relations(
        &self,
        view: turbo_analysis::ViewId,
        (mentions, rows): (&[Mention<'_>], &[u32]),
        pairs: &[(u32, u32)],
        kinds: &Kinds,
        out: &[f32],
    ) -> (Relations, Edges<Entities, Entities>) {
        let labels = &self.config.labels;
        let ok = |l: usize, h: usize, t: usize| kinds.admits(l, h, t);
        let rev = |h: u32, t: u32| pairs.binary_search(&(t, h)).ok();
        let score = |p: usize, l: usize| f64::from(out[p * labels.len() + l]);
        let mut rel = Relations {
            spans: Spans::new(view),
            subject: Vec::new(),
            object: Vec::new(),
            kind: Vec::new(),
            kinds: Arc::clone(&self.kinds),
            score: Vec::new(),
        };
        for (p, &(h, t)) in pairs.iter().enumerate() {
            let r = rev(h, t);
            for (l, label) in labels.iter().enumerate() {
                let best = if label.symmetric {
                    if h > t && r.is_some() {
                        continue;
                    }
                    let forward = ok(l, h as usize, t as usize).then(|| score(p, l));
                    let back = r.filter(|_| ok(l, t as usize, h as usize)).map(|q| score(q, l));
                    match (forward, back) {
                        (None, None) => continue,
                        (a, b) => a.unwrap_or(0.0).max(b.unwrap_or(0.0)),
                    }
                } else if ok(l, h as usize, t as usize) {
                    score(p, l)
                } else {
                    continue;
                };
                if (best as f32) < label.threshold.unwrap_or(self.config.threshold) as f32 {
                    continue;
                }
                let (head, tail) = if label.symmetric { (h.min(t), h.max(t)) } else { (h, t) };
                let (a, b) = (mentions[head as usize].span, mentions[tail as usize].span);
                rel.spans.push(Span::new(a.start.min(b.start), a.end.max(b.end)));
                rel.subject.push(Ix::new(rows[head as usize]));
                rel.object.push(Ix::new(rows[tail as usize]));
                rel.kind.push(Tag(l as u16));
                rel.score.push(best);
            }
        }
        let edges = (0..rel.subject.len()).map(|i| Edge::new(rel.subject[i], rel.object[i], rel.kind[i], rel.score[i]));
        let edges = Edges::new(Arc::clone(&self.kinds), edges.collect::<Vec<_>>());
        (rel, edges)
    }
}

/// Which labels admit each mention as head and as tail, as bit sets over
/// the labels, worked out once per distinct kind the mentions hold and
/// kept per mention: the size follows the mentions, not the entity tag
/// set. `admits(l, h, t)` is a
/// mask test, and `any(h, t)` whether some label admits the pair in some
/// order it allows.
pub(super) struct Kinds {
    words: usize,
    /// Mention i's head and tail label sets, `words` words each.
    head: Vec<u64>,
    tail: Vec<u64>,
    symmetric: Vec<u64>,
}

impl Kinds {
    /// The sets of the mentions, whose kinds are `tags` of `kinds`.
    fn new(kinds: &TagSet, tags: &[Tag], labels: &[RelationLabel], words: usize) -> Result<Kinds, RelationError> {
        let mut present: Vec<u16> = tags.iter().map(|k| k.0).collect();
        present.sort_unstable();
        present.dedup();
        let size = present
            .len()
            .checked_mul(words)
            .ok_or_else(|| RelationError::InvalidInput(format!("{} kinds by {words} label words", present.len())))?;
        let (mut head, mut tail) = (vec![0u64; size], vec![0u64; size]);
        let mut symmetric = vec![0u64; words];
        let fits = |allowed: &Option<Vec<String>>, tag: Tag| {
            let name = kinds.label(tag);
            let iri = kinds.iri(tag);
            allowed.as_ref().is_none_or(|a| a.iter().any(|x| x == name || iri == Some(x.as_str())))
        };
        for (l, label) in labels.iter().enumerate() {
            let (w, bit) = (l / 64, 1u64 << (l % 64));
            if label.symmetric {
                symmetric[w] |= bit;
            }
            for (u, &k) in present.iter().enumerate() {
                let tag = Tag(k);
                if fits(&label.domain, tag) {
                    head[u * words + w] |= bit;
                }
                if fits(&label.range, tag) {
                    tail[u * words + w] |= bit;
                }
            }
        }
        // Each mention's own copy of its kind's sets, so a pair test reads
        // them directly. Both sizes are bounded by the mentions.
        let n = tags.len();
        n.checked_mul(words)
            .ok_or_else(|| RelationError::InvalidInput(format!("{n} mentions by {words} label words")))?;
        let (mut mh, mut mt) = (Vec::with_capacity(n * words), Vec::with_capacity(n * words));
        for k in tags {
            let u = present.binary_search(&k.0).unwrap_or(0) * words;
            mh.extend_from_slice(&head[u..u + words]);
            mt.extend_from_slice(&tail[u..u + words]);
        }
        Ok(Kinds { words, head: mh, tail: mt, symmetric })
    }

    pub(super) fn admits(&self, l: usize, h: usize, t: usize) -> bool {
        let (w, bit) = (l / 64, 1u64 << (l % 64));
        self.head[h * self.words + w] & self.tail[t * self.words + w] & bit != 0
    }

    fn any(&self, h: usize, t: usize) -> bool {
        if self.words == 1 {
            let (hh, ht, th, tt) = (self.head[h], self.head[t], self.tail[h], self.tail[t]);
            return hh & tt | self.symmetric[0] & ht & th != 0;
        }
        let (hh, ht) = (h * self.words, t * self.words);
        (0..self.words).any(|w| {
            let forward = self.head[hh + w] & self.tail[ht + w];
            let back = self.symmetric[w] & self.head[ht + w] & self.tail[hh + w];
            forward | back != 0
        })
    }
}

/// The inputs hold together before anything is indexed: the entities and
/// sentences in the view given, their own columns consistent, and their
/// spans inside the view's text on character boundaries.
fn check_inputs(view: &View, entities: &Entities, sentences: Option<&Sentences>) -> Result<(), RelationError> {
    let bad = RelationError::InvalidInput;
    if entities.spans.view() != view.id() {
        return Err(bad(format!("entities in view {:?}, the text in view {:?}", entities.spans.view(), view.id())));
    }
    entities.check().map_err(|d| bad(format!("entities: {d}")))?;
    in_text(&entities.spans, view.text()).map_err(|d| bad(format!("entities: {d}")))?;
    if let Some(s) = sentences {
        if s.spans.view() != view.id() {
            return Err(bad(format!("sentences in view {:?}, the text in view {:?}", s.spans.view(), view.id())));
        }
        s.check().map_err(|d| bad(format!("sentences: {d}")))?;
        in_text(&s.spans, view.text()).map_err(|d| bad(format!("sentences: {d}")))?;
    }
    Ok(())
}

/// Every span and fragment of `spans` inside `text`, on character
/// boundaries.
fn in_text<L>(spans: &Spans<L>, text: &str) -> Result<(), String> {
    let (starts, ends) = spans.columns();
    let mut columns = vec![(starts, ends)];
    if let Some((fs, fe, _)) = spans.fragment_columns() {
        columns.push((fs, fe));
    }
    for (starts, ends) in columns {
        for (&a, &b) in starts.iter().zip(ends) {
            if a > b || !text.is_char_boundary(a as usize) || !text.is_char_boundary(b as usize) {
                return Err(format!("span {a}..{b} outside a text of {} bytes or inside a character", text.len()));
            }
        }
    }
    Ok(())
}

/// The sentence each mention starts in: `None` for every mention when
/// pairs may cross sentences, `Some(usize::MAX)` for a mention outside
/// every sentence (it pairs with nothing). Sentences are in text order,
/// so one binary search each.
fn sentence_of(mentions: &[Mention<'_>], sentences: Option<&Sentences>) -> Vec<Option<usize>> {
    let Some(s) = sentences else { return vec![None; mentions.len()] };
    mentions
        .iter()
        .map(|m| {
            let sentence = s.spans.covering_at(m.span.start).filter(|&i| m.span.end <= s.spans.get(i).end);
            Some(sentence.map_or(usize::MAX, |i| i.get()))
        })
        .collect()
}

fn config_hash(c: &ZeroShotRelationConfig, model: Option<ModelRef>, confirm: bool) -> u64 {
    let mut h = turbo_analysis::Fnv1a::new();
    for (s, v) in [(c.threshold.to_bits(), 0u8), (c.within_sentence as u64, 1), (c.max_labels as u64, 2)] {
        h.u8(v).u64(s);
    }
    h.u64(c.max_mentions as u64).u64(c.max_pairs as u64);
    for l in &c.labels {
        h.str(&l.name).u64(l.threshold.map_or(u64::MAX, f64::to_bits)).bytes(&[
            l.symmetric as u8,
            l.domain.is_some() as u8,
            l.range.is_some() as u8,
        ]);
        for kinds in [&l.domain, &l.range].into_iter().flatten() {
            h.usize(kinds.len());
            kinds.iter().for_each(|k| {
                h.str(k);
            });
        }
    }
    match model {
        None => {
            h.u8(0);
        }
        Some(m) => {
            h.u8(1);
            [m.id, m.revision, m.sha256].iter().for_each(|s| {
                h.str(s);
            });
        }
    }
    if confirm {
        h.str("sentence-context-v2");
    }
    if c.min_entity_score != 0.0 {
        h.str("min-entity-score").u64(c.min_entity_score.to_bits());
    }
    if c.labels.iter().any(|l| l.iri.is_some() || l.scheme.is_some()) {
        h.str("concepts-v1");
        for l in &c.labels {
            for opt in [&l.iri, &l.scheme] {
                match opt {
                    None => {
                        h.u8(0);
                    }
                    Some(v) => {
                        h.u8(1).str(v);
                    }
                }
            }
        }
    }
    h.finish()
}

impl<S: RelationScorer + 'static> Annotator for ZeroShotRelationAnnotator<S> {
    const ID: &'static str = "turbo:zero-shot-relations";
    type Reads = (View, Entities, Option<Sentences>);
    type Writes = (Relations, Edges<Entities, Entities>);

    fn annotate(&self, (view, entities, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let fail = |detail: String| Error::Annotator { annotator: Self::ID, detail };
        if entities.spans.view() != view.id() || sentences.is_some_and(|s| s.spans.view() != view.id()) {
            return Err(fail("the entities and sentences are not in the view read".into()));
        }
        let (relations, edges) = self.extract(view, entities, sentences).map_err(|e| e.into_error(Self::ID))?;
        relations.check().map_err(fail)?;
        Ok((relations, edges))
    }

    fn config_hash(&self) -> u64 {
        self.hash
    }

    fn execution(&self) -> Option<turbo_analysis::Execution> {
        self.scorer.execution()
    }

    fn model(&self) -> Option<ModelRef> {
        self.scorer.model_ref()
    }
}
