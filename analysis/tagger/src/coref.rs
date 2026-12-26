//! An annotator over a bundle's coreference ranker head: [`CorefTagger`]
//! reads the mentions of the entity layer (as a [`crate::SpanTagger`]
//! writes them from a span classifier head, or any entity layer), links
//! each to its antecedent, and writes the chains as groups of entities
//! and each link as an edge from the mention to its antecedent.
//!
//! The view's tokens are read as one sequence of words, as the sentence
//! tagger reads them, since a chain crosses sentences. Mentions are taken
//! in order of first token then last; entities over the same tokens are
//! one mention, so they share a chain. Two that share no text are not: the
//! head reads words, so of the names of two cities in one token
//! (`Paris-Berlin`) the first is scored and the other is a chain of its
//! own, as is a mention longer than the head's `span.max_words`.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use turbo::bundle::Bundle;
use turbo::head::CorefRanker;
use turbo::head::coref::chains;
use turbo::head::tagger::Work;
use turbo::manifest::{HeadKind, HeadSpec};
use turbo::status::Error as CoreError;
use turbo_analysis::{
    Annotator, Edge, Edges, Error, Execution, Fnv1a, Groups, Ix, Layer, ModelRef, Refs, TagSet, View,
};
use turbo_analysis_embed::EncoderOptions;
use turbo_analysis_layers::{Entities, Subwords, Tokens};

use crate::annotate::{HeadRunner, find_head, model_ref, open_words, refuse};
use crate::words::WordEncoder;

/// The layer id a coreference head names.
pub const COREF_LAYER: &str = "turboembed:coref";

/// A coreference ranker head and the edge kind its links name.
pub struct CorefHead {
    head: CorefRanker,
    kinds: Arc<TagSet>,
}

/// The chains and links of one view.
pub type Resolution = (Groups<Entities>, Edges<Entities, Entities>);

/// Writes coreference chains over the entity layer from a
/// HEAD_COREF_RANKER head, reading the words through the bundle's
/// encoder itself.
pub struct CorefTagger {
    head: CorefHead,
    words: Mutex<WordEncoder>,
    model: ModelRef,
    execution: Execution,
    width: usize,
}

impl CorefTagger {
    /// The head named `name` in the bundle at `dir`, or with no name the
    /// one head whose `layer` is `turboembed:coref`.
    pub fn open(dir: &Path, name: Option<&str>, o: &EncoderOptions) -> Result<CorefTagger, CoreError> {
        let bundle = Bundle::open(dir)?;
        let spec = find_head(&bundle, name, COREF_LAYER, HeadKind::CorefRanker)?;
        let mut head = CorefHead::load(&bundle, spec)?;
        let words = open_words(dir, o, spec.layer_mix.map_or(1, |m| m.layers as usize))?;
        if words.hidden() != head.head.hidden() {
            return Err(refuse(format!(
                "the head reads {} values a word, the encoder gives {}",
                head.head.hidden(),
                words.hidden()
            )));
        }
        let (dev, prec) = words.lstm_target();
        head.on_device_at(dev, prec)?;
        Ok(CorefTagger {
            execution: words.execution().clone(),
            width: words.width(),
            model: model_ref(&bundle),
            words: Mutex::new(words),
            head,
        })
    }

    pub fn head(&self) -> &CorefRanker {
        &self.head.head
    }

    /// Rows the encoder has read so far.
    pub fn rows(&self) -> u64 {
        self.words.lock().unwrap_or_else(PoisonError::into_inner).rows()
    }

    /// [`CorefHead::resolve_with`] over the encoder's own read of the
    /// view's tokens as one sequence.
    pub fn resolve(
        &self,
        view: &View,
        tokens: &Tokens,
        entities: &Entities,
        subwords: Option<&Subwords>,
    ) -> Result<Resolution, String> {
        let pooling = self.head.head.spec().word_pooling;
        self.head.resolve_with(view, tokens, (entities, 0.0), |all, seqs| {
            self.words.lock().unwrap_or_else(PoisonError::into_inner).token_features(view, all, seqs, subwords, pooling)
        })
    }
}

impl CorefHead {
    /// The coreference ranker head `spec` of `bundle`.
    pub fn load(bundle: &Bundle, spec: &HeadSpec) -> Result<CorefHead, CoreError> {
        Ok(CorefHead { head: CorefRanker::load(bundle, &spec.name)?, kinds: TagSet::new(&spec.name, &["antecedent"]) })
    }

    pub fn head(&self) -> &CorefRanker {
        &self.head
    }

    pub fn on_device_at(
        &mut self,
        device: turbo::device::Device,
        precision: turbo::device::Precision,
    ) -> Result<(), CoreError> {
        self.head.on_device_at(device, precision)
    }

    /// The chains of `entities` (every entity in one, singletons
    /// included, in order of first member) and the link from each linked
    /// mention's entities to its antecedent's first entity, scored by the
    /// antecedent's softmax probability among the mention's candidates.
    ///
    /// The view's tokens are read as one sequence: `features` is handed
    /// those tokens (without a sentence column) and that one sequence and
    /// returns its word features under the head's pooling and taps; it is
    /// not called when no mention is scored.
    ///
    /// The second of `entities` is the least score an entity needs to be
    /// scored as a mention, for entities of a recognizer that reports what
    /// it doubts with a low score ([`Entities::is_below`]); one below it is
    /// a chain by itself, or in that of an entity over the same tokens that
    /// it shares text with. 0 takes every entity.
    pub fn resolve_with(
        &self,
        view: &View,
        tokens: &Tokens,
        (entities, least): (&Entities, f64),
        features: impl FnOnce(&Tokens, &[Vec<usize>]) -> Result<Vec<Vec<f32>>, String>,
    ) -> Result<Resolution, String> {
        let all = Tokens { spans: tokens.spans.clone(), sentence: None };
        let seqs = HeadRunner::sequences(view, &all, None)?;
        let n = tokens.spans.len();
        entities.check().map_err(|e| format!("the entities: {e}"))?;
        if entities.spans.view() != view.id() {
            return Err(format!("entities over {:?}, tokens over {:?}", entities.spans.view(), view.id()));
        }
        if entities.tokens.iter().any(|r| r.end.get() > n || r.start >= r.end) {
            return Err("an entity outside the tokens, or of no tokens".into());
        }
        let max = self.head.spec().span.map_or(0, |s| s.max_words);
        // Each distinct token range in order, and each entity's place.
        let mut ranges: Vec<(u32, u32)> = (0..entities.tokens.len())
            .filter(|&e| !entities.is_below(e, least))
            .map(|e| &entities.tokens[e])
            .map(|r| (r.start.get() as u32, r.end.get() as u32 - 1))
            .collect();
        ranges.sort_unstable();
        ranges.dedup();
        let scored: Vec<(u32, u32)> = ranges.iter().copied().filter(|&(i, j)| j - i < max).collect();
        let mut links: Vec<Option<(u32, f64)>> = vec![None; scored.len()];
        if !scored.is_empty() {
            let features = features(&all, &seqs)?;
            let Some(features) = features.first() else { return Err("no features for the view's words".into()) };
            let ids: Vec<u32> = (0..n as u32).collect();
            let (mut g, mut scores, mut best, mut w) = (Vec::new(), Vec::new(), Vec::new(), Work::default());
            self.head.mentions(features, &ids, &scored, &mut g, &mut w).map_err(|e| e.to_string())?;
            self.head.scores(&g, &mut scores).map_err(|e| e.to_string())?;
            self.head.decode(&scores, &mut best).map_err(|e| e.to_string())?;
            let k = self.head.antecedents();
            for (a, b) in best.iter().enumerate() {
                let Some(b) = *b else { continue };
                let row = &scores[a * k..][..k.min(a)];
                let m = row.iter().fold(0f32, |x, &y| x.max(y)) as f64;
                let z = (-m).exp() + row.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>();
                let s = row[a - 1 - b as usize] as f64;
                links[a] = Some((b, (s - m).exp() / z));
            }
        }
        // Chains over the scored mentions; the rest stand alone.
        let antecedents: Vec<Option<u32>> = links.iter().map(|l| l.map(|(b, _)| b)).collect();
        let chain = chains(&antecedents).map_err(|e| e.to_string())?;
        let place = |r: (u32, u32)| scored.binary_search(&r).ok();
        let entity_range = |e: usize| {
            let r = &entities.tokens[e];
            (r.start.get() as u32, r.end.get() as u32 - 1)
        };
        let span = |e: usize| entities.spans.get(Ix::new(e as u32));
        let meet = |a: usize, b: usize| span(a).overlaps(span(b));
        // The entity each scored range is read for, the first that is not
        // below `least`, and the range of each entity that is that one or
        // shares its text.
        let mut first_entity: Vec<Option<usize>> = vec![None; scored.len()];
        for e in (0..entities.tokens.len()).filter(|&e| !entities.is_below(e, least)) {
            if let Some(p) = place(entity_range(e)) {
                first_entity[p].get_or_insert(e);
            }
        }
        let mention: Vec<Option<usize>> = (0..entities.tokens.len())
            .map(|e| place(entity_range(e)).filter(|&p| first_entity[p].is_some_and(|first| meet(first, e))))
            .collect();
        let mut groups: Vec<Vec<Ix<Entities>>> = Vec::new();
        let mut group_of: Vec<Option<usize>> = vec![None; scored.len()];
        let mut alone: Vec<(u32, u32, usize)> = Vec::new();
        let mut order: Vec<usize> = (0..entities.tokens.len()).collect();
        order.sort_by_key(|&e| (entity_range(e), e));
        for e in order {
            let r = entity_range(e);
            let Some(p) = mention[e] else {
                // Not scored: entities over one range with the same text
                // are one chain. The ranges come in order, so those over
                // this one are the last.
                let mut same = alone.iter().rev().take_while(|(i, j, _)| (*i, *j) == r);
                match same.find(|(_, _, g)| meet(groups[*g][0].get(), e)) {
                    Some(&(_, _, g)) => groups[g].push(Ix::new(e as u32)),
                    None => {
                        alone.push((r.0, r.1, groups.len()));
                        groups.push(vec![Ix::new(e as u32)]);
                    }
                }
                continue;
            };
            let root = chain[p] as usize;
            let g = *group_of[root].get_or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
            groups[g].push(Ix::new(e as u32));
        }
        let mut rows = Vec::new();
        for (e, p) in mention.iter().enumerate() {
            let Some(p) = *p else { continue };
            if let Some((b, score)) = links[p] {
                let to = first_entity[b as usize].ok_or("an antecedent with no entity")?;
                rows.push(Edge::new(Ix::new(e as u32), Ix::new(to as u32), turbo_analysis::Tag(0), score));
            }
        }
        Ok((Groups::new(groups), Edges::new(self.kinds.clone(), rows)))
    }
}

impl Annotator for CorefTagger {
    const ID: &'static str = "turbo-tagger-coref";
    type Reads = (View, Tokens, Entities, Option<Subwords>);
    type Writes = (Groups<Entities>, Edges<Entities, Entities>);

    fn annotate(&self, (view, tokens, entities, subwords): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.resolve(view, tokens, entities, subwords)
            .map_err(|detail| Error::Annotator { annotator: Self::ID, detail })
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.execution.clone())
    }

    fn config_hash(&self) -> u64 {
        Fnv1a::new().str(&self.head.head.spec().name).u64(self.width as u64).finish()
    }
}
