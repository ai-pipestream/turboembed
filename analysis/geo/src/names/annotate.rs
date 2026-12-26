//! The name finder as an analysis step: the gazetteer's names in a view,
//! written as entities.

use std::cell::RefCell;
use std::sync::Arc;

use turbo_analysis::{Annotator, Error, Refs, Spans, Tag, TagSet, View, ViewId};
use turbo_analysis_layers::{Entities, PLACE_NAMES, Tokens};

use super::{NameFinder, NameKind, NameMatch, NamePolicy, NameScratch, PLACE_SCORE};

/// Writes `turbo:entities` of type `location` for the gazetteer names a
/// [`NameFinder`] finds in a view, without overlaps (leftmost, then the
/// longest), so [`GeocodeAnnotator`](crate::GeocodeAnnotator) and
/// [`GeoEntityLinker`](crate::GeoEntityLinker) can resolve mentions no
/// name finder model tagged. An entity's tokens are the tokens its name
/// is in: those that overlap its span. `London's` is one token to the
/// UAX #29 word tokenizer, so it is the token of `London` there, though the
/// span is that of the name. Two names inside one token have the same one.
/// Only a name with no token over it, as in a caller's own tokens that
/// leave a part of the text out, has an empty range.
///
/// [`with_policy`](NameAnnotator::with_policy) says which of the names are
/// written; without it all are, and their scores are 0, as for the
/// dictionary name finder: nothing but the name was looked at. With
/// [`NamePolicy::Prose`] the names that the text uses as places are, each
/// with a score of [`PLACE_SCORE`] or more: how often a name that a text
/// uses like this one is a place.
///
/// [`with_both_readings`](NameAnnotator::with_both_readings) asks for the
/// doubtful names too. A name that is more likely the start of a newspaper's
/// or a person's is then written with a low score, and around it the longer
/// name is an entity as well, of type `organization` (`Glasgow School of
/// Art`, `University of Leeds`) or `person` (`Lord Halifax`), with a score of
/// its own and the location inside its span. The caller decides between the
/// two, and has to look at the scores: `GeocodeAnnotator` and
/// [`DocumentRegionAnnotator`](crate::DocumentRegionAnnotator) do not, and
/// take the Windsor of `Kevin Windsor` for the city.
///
/// This makes no name finder of the step. It reports an organisation or a
/// person only where the name of a place of the gazetteer stands inside
/// theirs, so most of those in a text are not among its entities; a name
/// finder model is for that.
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
        NameAnnotator { finder, labels: labels(&kinds), kinds, policy: NamePolicy::All, min_score: PLACE_SCORE }
    }

    /// Writes the names `policy` admits: [`NamePolicy::Prose`] for
    /// documents, where most matches are words and first names. Of those it
    /// writes the names that are read as places, unless
    /// [`with_both_readings`](NameAnnotator::with_both_readings) asks for more.
    pub fn with_policy(mut self, policy: NamePolicy) -> NameAnnotator {
        self.policy = policy;
        self
    }

    /// Writes all that [`NamePolicy::Prose`] gives, whatever its score: the
    /// doubtful place names and the organisations and persons around a
    /// place. The same as [`with_min_score`](NameAnnotator::with_min_score)
    /// of 0 and [`with_kinds`](NameAnnotator::with_kinds) of every
    /// [`NameKind`]. No other policy gives more by it.
    ///
    /// Read the scores before anything that takes every entity for certain:
    /// the geocoder and the region vote, `EntityLinker`,
    /// `EntityConsolidator` and the salience step of `turbo-entity-linker`,
    /// `ChunkEntityHeaders` of the chunker, `RelationTagger` and
    /// `CorefTagger` as steps, and the matcher. The linker even replaces a
    /// score of 0.01 by that of its link. Keep the default of this step
    /// before those, or leave out the entities that
    /// [`Entities::is_below`] the layer's
    /// [`least_entity_score`](crate::least_entity_score). That is 0 for a
    /// copy of the layer in another view (`turbo_analysis::ProjectView`),
    /// which has the provenance of the copy: ask for the least score of the
    /// layer it was made of.
    pub fn with_both_readings(self) -> NameAnnotator {
        self.with_min_score(0.0).with_kinds(&[NameKind::Location, NameKind::Organization, NameKind::Person])
    }

    /// Writes the names of these kinds, and only the locations when this is
    /// not called. The score of an organisation or a person is less than
    /// [`PLACE_SCORE`], so those need a lower
    /// [`with_min_score`](NameAnnotator::with_min_score) too. The locations
    /// are the same with the others beside them or without.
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
    /// `min_score` or more, a number from 0 to 1. [`PLACE_SCORE`], the least
    /// when this is not called, leaves the names that are read as places,
    /// and 0 leaves the doubtful ones beside them. No other policy has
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
            entities.tokens.push(tokens.spans.overlapping_range(m.span));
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
    /// `1`: the tokens of an entity are those that overlap its name. They
    /// were those inside it, and `London's` gave `London` none.
    const VERSION: &'static str = "1";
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
            NamePolicy::All if self.kinds == [NameKind::Location] => names,
            NamePolicy::All => {
                let mut hash = turbo_analysis::Fnv1a::with_seed(names);
                for kind in &self.kinds {
                    hash.str(kind.label());
                }
                hash.finish()
            }
            NamePolicy::Prose => {
                let mut hash = turbo_analysis::Fnv1a::with_seed(names);
                hash.str("prose-17").u64(self.min_score.to_bits());
                for kind in &self.kinds {
                    hash.str(kind.label());
                }
                hash.finish()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored configuration of the step without a policy keeps its hash.
    #[test]
    fn the_hash_of_every_name_is_that_of_the_names() {
        let image = turbo_glossary::ImageBuf::copy_from(&crate::BundledGazetteer::get().name_image().unwrap());
        let bytes = Box::leak(Box::new(image)).bytes();
        let step = NameAnnotator::new(NameFinder::from_bytes(bytes).unwrap());
        let names = step.finder.matcher.fingerprint() ^ step.finder.keys() as u64;
        assert_eq!(step.config_hash(), names);
        assert_ne!(step.with_policy(NamePolicy::Prose).config_hash(), names);
    }
}
