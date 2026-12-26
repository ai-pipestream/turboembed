//! The country names of a view as entities, beside those of another step.

use std::sync::Arc;

use turbo_analysis::{
    Annotator, Bound, Error, FilterableLayer, Ix, Layer, Refs, Span, Spans, Tag, TagConcept, TagSet, View,
};
use turbo_analysis_layers::{COUNTRY_NAMES, Entities, PLACE_NAMES, PLACE_SCORE, ScoreError, Tokens};

use super::{CountryMention, CountryWord, find_countries};
use crate::geocode::DEFAULT_LOCATION_TYPE;

pub use turbo_analysis_layers::NATIONALITY_TYPE;

/// Writes `turbo:entities` for the country names, the names of regions and
/// the nationality words of a view ([`find_countries`]): type `location` for
/// the first two and [`NATIONALITY_TYPE`] for the last, each with its score.
///
/// On its own it writes a layer of these. [`after`](CountryAnnotator::after)
/// makes it write one layer of them and of the entities of another step, so
/// the readers behind it have one layer to read:
///
/// ```no_run
/// # use turbo_analysis::{Analyzer, Bound};
/// # use turbo_geo::{CountryAnnotator, NameAnnotator, NamePolicy};
/// # fn steps(places: NameAnnotator) -> Result<Analyzer, turbo_analysis::Error> {
/// Analyzer::builder()
///     .add(turbo_tokenize::uax29::UntypedWordTokenizer::default())
///     .step(Bound::new(places.with_policy(NamePolicy::Prose)).write(0, "places"))
///     .step(CountryAnnotator::new().after("places"))
///     .build()
/// # }
/// ```
///
/// The other step's entities all stay as they are, and in text order. A
/// place that is one of them is not written again: `Mexico` in `Mexico
/// City`, or `Singapore`, which is a city of the gazetteer too and gets the
/// better of the two scores. Neither is a country name inside an
/// organisation. A name that the place-name step doubts, with a score below
/// [`PLACE_SCORE`], hides nothing.
///
/// A name that the text does not use as a country's, such as a part of a
/// longer one (`Bank of England`) or `Chad` in a story about a boy, has a
/// score below [`PLACE_SCORE`] and is written only when
/// [`with_min_score`](CountryAnnotator::with_min_score) asks for it.
pub struct CountryAnnotator {
    min_score: f64,
}

impl Default for CountryAnnotator {
    fn default() -> CountryAnnotator {
        CountryAnnotator::new()
    }
}

impl CountryAnnotator {
    pub fn new() -> CountryAnnotator {
        CountryAnnotator { min_score: PLACE_SCORE }
    }

    /// Writes the names of countries and regions with a score of `min_score`
    /// or more, a number from 0 to 1, in place of [`PLACE_SCORE`]. It says
    /// nothing of the nationality words, which are no places and are all
    /// written.
    pub fn with_min_score(mut self, min_score: f64) -> Result<CountryAnnotator, ScoreError> {
        self.min_score = ScoreError::check(min_score)?;
        Ok(self)
    }

    /// The step for a pipeline where another step writes the instance
    /// `entities` of `turbo:entities`: reads that one, and writes the
    /// default instance with the entities of both.
    pub fn after(self, entities: &'static str) -> Bound<CountryAnnotator> {
        Bound::new(self).read(2, entities)
    }

    fn admits(&self, mention: &CountryMention) -> bool {
        mention.word == CountryWord::Nationality || mention.score >= self.min_score
    }
}

/// The entities of the other step, for the questions a mention asks.
struct Others<'e> {
    entities: &'e Entities,
    /// The entities in text order.
    order: Vec<Ix<Entities>>,
    /// For each in that order the furthest end of the sure ones up to it.
    sure_end: Vec<u32>,
    /// The least score of a sure one.
    least: f64,
}

impl Others<'_> {
    fn new(entities: &Entities) -> Others<'_> {
        // The scores of a model have another meaning.
        let own = [PLACE_NAMES, COUNTRY_NAMES].contains(&entities.kinds.name.as_str());
        let least = if own { PLACE_SCORE } else { 0.0 };
        let mut order: Vec<Ix<Entities>> = entities.spans.iter().map(|(ix, _)| ix).collect();
        order.sort_by_key(|&ix| entities.spans.get(ix));
        let mut end = 0;
        let sure_end = order.iter().map(|&ix| {
            if !entities.is_below(ix.get(), least) {
                end = end.max(entities.spans.get(ix).end);
            }
            end
        });
        Others { entities, sure_end: sure_end.collect(), order, least }
    }

    /// Whether a sure entity shares text with `span` and is not a part of it.
    /// `Columbia` does not hide `British Columbia`, and `Mexico City` hides
    /// `Mexico`.
    fn hides(&self, span: Span) -> bool {
        let of = |ix: Ix<Entities>| self.entities.spans.get(ix);
        let first = self.order.partition_point(|&ix| of(ix).start < span.start);
        let last = self.order.partition_point(|&ix| of(ix).start < span.end);
        let is_part = |ix: Ix<Entities>| of(ix) != span && of(ix).end <= span.end;
        let sure = |ix: Ix<Entities>| !self.entities.is_below(ix.get(), self.least);
        first > 0 && self.sure_end[first - 1] > span.start
            || self.order[first..last].iter().any(|&ix| sure(ix) && !is_part(ix))
    }

    /// The entity of the type `kind` on just `span`.
    fn same(&self, span: Span, kind: Tag) -> Option<Ix<Entities>> {
        let first = self.order.partition_point(|&ix| self.entities.spans.get(ix) < span);
        let on_it = self.order[first..].iter().take_while(|&&ix| self.entities.spans.get(ix) == span);
        on_it.copied().find(|ix| self.entities.kind[ix.get()] == kind)
    }
}

/// The labels of `before`, if any, with the two of this step behind them
/// where it lacks them, and the tags of these two. Its name tells the
/// readers whether a least score says something about the entities
/// ([`COUNTRY_NAMES`]); with `doubtful` names it always does.
fn labels(before: Option<&TagSet>, doubtful: bool) -> (Arc<TagSet>, Tag, Tag) {
    let (name, had) = before.map_or((COUNTRY_NAMES, &[][..]), |kinds| (kinds.name.as_str(), kinds.labels()));
    let name = if doubtful && name != PLACE_NAMES { COUNTRY_NAMES } else { name };
    let mut labels: Vec<&str> = had.iter().map(|l| &**l).collect();
    let mut tag = |label: &'static str| {
        let at = labels.iter().position(|l| l.eq_ignore_ascii_case(label));
        Tag(at.unwrap_or_else(|| {
            labels.push(label);
            labels.len() - 1
        }) as u16)
    };
    let (location, nationality) = (tag(DEFAULT_LOCATION_TYPE), tag(NATIONALITY_TYPE));
    let mut concepts = before.map_or(Vec::new(), |kinds| kinds.concepts().to_vec());
    if !concepts.is_empty() {
        concepts.resize_with(labels.len(), TagConcept::default);
    }
    let kinds = TagSet::try_with_concepts(name, &labels, concepts);
    (kinds.expect("the concepts of a tag set are valid"), location, nationality)
}

impl Annotator for CountryAnnotator {
    const ID: &'static str = COUNTRY_NAMES;
    type Reads = (View, Tokens, Option<Entities>);
    type Writes = (Entities,);

    fn annotate(&self, (view, tokens, others): Refs<'_, Self>) -> Result<(Entities,), Error> {
        let fail = |detail: String| Error::Annotator { annotator: Self::ID, detail };
        if tokens.spans.view() != view.id() || others.is_some_and(|o| o.spans.view() != view.id()) {
            return Err(fail("the tokens or the entities are in another view".into()));
        }
        others.map_or(Ok(()), Layer::check).map_err(fail)?;
        let (kinds, location, nationality) = labels(others.map(|o| &*o.kinds), self.min_score < PLACE_SCORE);
        let mut out = match others {
            Some(o) => o.retain_indices(&o.spans.iter().map(|(ix, _)| ix).collect::<Vec<_>>()),
            None => Entities {
                spans: Spans::new(view.id()),
                tokens: Vec::new(),
                kind: Vec::new(),
                kinds: kinds.clone(),
                score: Vec::new(),
            },
        };
        out.kinds = kinds;
        let others = others.map(Others::new);
        for mention in find_countries(view.text()) {
            if !self.admits(&mention) {
                continue;
            }
            let place = mention.word != CountryWord::Nationality;
            let kind = if place { location } else { nationality };
            if let Some(others) = &others {
                if let Some(same) = others.same(mention.span, kind) {
                    let score = &mut out.score[same.get()];
                    // A score of 0 is that of a step that gives none.
                    if *score > 0.0 {
                        *score = score.max(mention.score);
                    }
                    continue;
                }
                if place && others.hides(mention.span) {
                    continue;
                }
            }
            out.spans.push(mention.span);
            // The tokenizer keeps `Australia's` in one token.
            out.tokens.push(tokens.spans.overlapping_range(mention.span));
            out.kind.push(kind);
            out.score.push(mention.score);
        }
        let mut order: Vec<Ix<Entities>> = out.spans.iter().map(|(ix, _)| ix).collect();
        order.sort_by_key(|&ix| out.spans.get(ix));
        Ok((out.retain_indices(&order),))
    }

    fn config_hash(&self) -> u64 {
        turbo_analysis::Fnv1a::new().str("countries-1").u64(self.min_score.to_bits()).finish()
    }
}

#[cfg(test)]
mod tests {
    use turbo_analysis::{IxRange, ViewId};

    use super::*;

    #[test]
    fn only_a_sure_name_that_is_no_part_hides_a_country() {
        // (start, end, score) of an entity and whether it hides 4..12.
        for (start, end, score, hides) in [
            (4, 12, 0.9, true),
            (4, 12, 0.3, false),
            (4, 17, 0.9, true),
            (4, 17, 0.3, false),
            (0, 6, 0.9, true),
            (0, 6, 0.3, false),
            (0, 4, 0.9, false),
            (8, 12, 0.9, false),
            (8, 14, 0.9, true),
            (12, 14, 0.9, false),
        ] {
            let mut spans = Spans::new(ViewId::SOURCE);
            spans.push(Span::new(start, end));
            let entities = Entities {
                spans,
                tokens: vec![IxRange::new(0, 0)],
                kind: vec![Tag(0)],
                kinds: TagSet::new(PLACE_NAMES, &[DEFAULT_LOCATION_TYPE]),
                score: vec![score],
            };
            assert_eq!(Others::new(&entities).hides(Span::new(4, 12)), hides, "{start}..{end} {score}");
        }
    }
}
