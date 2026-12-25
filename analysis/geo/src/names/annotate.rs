//! The name finder as an analysis step: the gazetteer's names in a view,
//! written as entities.

use std::cell::RefCell;
use std::sync::Arc;

use turbo_analysis::{Annotator, Error, Refs, Spans, Tag, TagSet, View, ViewId};
use turbo_analysis_layers::{Entities, PLACE_NAMES, Tokens};

use super::{NameFinder, NameKind, NameMatch, NamePolicy, NameScratch};

/// Writes `turbo:entities` of type `location` for the gazetteer names a
/// [`NameFinder`] finds in a view, without overlaps (leftmost, then the
/// longest), so [`GeocodeAnnotator`](crate::GeocodeAnnotator) and
/// [`GeoEntityLinker`](crate::GeoEntityLinker) can resolve mentions no
/// name finder model tagged. An entity's tokens are the view's tokens
/// inside its span (a token that crosses the span's edge, such as one
/// with punctuation attached, is not among them).
///
/// [`with_policy`](NameAnnotator::with_policy) says which of the names are
/// written; without it all are, and their scores are 0, as for the
/// dictionary name finder: nothing but the name was looked at. With
/// [`NamePolicy::Prose`] an entity's score is how often a name that a text
/// uses like this one is a place, and a name that is more likely the start
/// of a newspaper's or a person's name is written with a low one. Around
/// such a name the longer one is an entity as well, of type `organization`
/// (`Glasgow School of Art`, `University of Leeds`) or `person` (`Lord
/// Halifax`), with a score of its own and the location inside its span: both
/// readings are there, and the caller decides.
///
/// This makes no name finder of the step. It reports an organisation or a
/// person only where the name of a place of the gazetteer stands inside
/// theirs, so most of those in a text are not among its entities; a name
/// finder model is for that.
///
/// [`with_kinds`](NameAnnotator::with_kinds) leaves the longer names out. A
/// step after this one that takes every location for a place needs
/// [`with_min_score`](NameAnnotator::with_min_score) and [`PLACE_SCORE`](super::PLACE_SCORE).
///
/// The finder borrows its image for as long as the step lives, so the
/// image is `'static`: a buffer or a mapped file kept for the process
/// (`Box::leak`), as a model is.
pub struct NameAnnotator {
    finder: NameFinder<'static>,
    kinds: Vec<NameKind>,
    labels: Arc<TagSet>,
    policy: NamePolicy,
    min_score: f64,
}

/// The tag set of the entities, with the names of `kinds` in their order.
fn labels(kinds: &[NameKind]) -> Arc<TagSet> {
    TagSet::new(PLACE_NAMES, &kinds.iter().map(|k| k.label()).collect::<Vec<_>>())
}

impl NameAnnotator {
    pub fn new(finder: NameFinder<'static>) -> NameAnnotator {
        let kinds = vec![NameKind::Location];
        NameAnnotator { finder, labels: labels(&kinds), kinds, policy: NamePolicy::All, min_score: 0.0 }
    }

    /// Writes the names `policy` admits: [`NamePolicy::Prose`] for
    /// documents, where most matches are words and first names. That one
    /// writes every [`NameKind`]; call [`with_kinds`](NameAnnotator::with_kinds)
    /// after this for fewer.
    pub fn with_policy(mut self, policy: NamePolicy) -> NameAnnotator {
        self.policy = policy;
        let all = [NameKind::Location, NameKind::Organization, NameKind::Person];
        self.with_kinds(if policy == NamePolicy::Prose { &all } else { &all[..1] })
    }

    /// Writes only the names of these kinds: `&[NameKind::Location]` for a
    /// caller that wants the places and no organisation or person around
    /// one. The places are the same with the others beside them or without.
    pub fn with_kinds(mut self, kinds: &[NameKind]) -> NameAnnotator {
        self.kinds.clear();
        for &kind in kinds {
            if !self.kinds.contains(&kind) {
                self.kinds.push(kind);
            }
        }
        self.labels = labels(&self.kinds);
        self
    }

    /// Writes only the names of [`NamePolicy::Prose`] with a score of
    /// `min_score` or more, a number from 0 to 1. [`PLACE_SCORE`](super::PLACE_SCORE) leaves the
    /// names that are read as places, and 0, the least when this is not
    /// called, leaves the doubtful ones beside them. No other policy has
    /// scores, so it writes all its names whatever `min_score` is.
    pub fn with_min_score(mut self, min_score: f64) -> NameAnnotator {
        self.min_score = min_score;
        self
    }

    fn find(&self, text: &str, scratch: &mut NameScratch, found: &mut Vec<NameMatch>) {
        match self.policy {
            NamePolicy::All => self.finder.find(text, scratch, found),
            NamePolicy::Prose => {
                self.finder.find_in_prose(text, scratch, found);
                found.retain(|m| m.score >= self.min_score);
            }
        }
        found.retain(|m| self.kinds.contains(&m.kind));
    }

    fn entities(&self, view: ViewId, tokens: &Tokens, found: &[NameMatch]) -> Entities {
        let mut entities = Entities {
            spans: Spans::with_capacity(view, found.len()),
            tokens: Vec::with_capacity(found.len()),
            kind: Vec::with_capacity(found.len()),
            kinds: self.labels.clone(),
            score: Vec::with_capacity(found.len()),
        };
        for m in found {
            entities.spans.push(m.span);
            entities.tokens.push(tokens.spans.within(m.span));
            let kind = self.kinds.iter().position(|&k| k == m.kind);
            entities.kind.push(Tag(kind.unwrap_or_default() as u16));
            entities.score.push(m.score);
        }
        entities
    }
}

thread_local! {
    /// One scratch per thread, so a document allocates no buffers once they
    /// have grown.
    static SCRATCH: RefCell<(NameScratch, Vec<NameMatch>)> = RefCell::new((NameScratch::new(), Vec::new()));
}

impl Annotator for NameAnnotator {
    const ID: &'static str = PLACE_NAMES;
    type Reads = (View, Tokens);
    type Writes = (Entities,);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<(Entities,), Error> {
        if tokens.spans.view() != view.id() {
            return Err(Error::Annotator { annotator: Self::ID, detail: "the tokens are in another view".into() });
        }
        SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut guard) => {
                let (scratch, found) = &mut *guard;
                found.clear();
                self.find(view.text(), scratch, found);
                Ok((self.entities(view.id(), tokens, found),))
            }
            // Only a step run from inside another's annotate gets here.
            Err(_) => {
                let mut found = Vec::new();
                self.find(view.text(), &mut NameScratch::new(), &mut found);
                Ok((self.entities(view.id(), tokens, &found),))
            }
        })
    }

    fn config_hash(&self) -> u64 {
        let names = self.finder.matcher.fingerprint() ^ self.finder.keys() as u64;
        match self.policy {
            NamePolicy::All => names,
            NamePolicy::Prose => {
                let mut hash = turbo_analysis::Fnv1a::with_seed(names);
                hash.str("prose-14").u64(self.min_score.to_bits());
                for kind in &self.kinds {
                    hash.str(kind.label());
                }
                hash.finish()
            }
        }
    }
}
