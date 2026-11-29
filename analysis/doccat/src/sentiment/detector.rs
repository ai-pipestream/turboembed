//! `SentimentME` at prediction, and the annotator that writes its
//! outcomes as `turbo:categories`.

use std::cell::RefCell;
use std::sync::Arc;

use turbo_analysis::{Annotator, Bound, Error, Layer, ModelRef, Refs, Tag, TagSet, View};
use turbo_analysis_layers::{Categories, Tokens};
use turbo_maxent::best_outcome;

use super::SENTIMENT;
use super::model::SentimentModel;

/// The buffers one call of [`SentimentMe::probabilities`] reuses.
#[derive(Debug, Default)]
pub struct Scratch {
    extra: Vec<String>,
    probabilities: Vec<f64>,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }
}

/// `SentimentME` over a [`SentimentModel`].
#[derive(Debug, Clone)]
pub struct SentimentMe {
    model: SentimentModel,
    /// The model's outcomes by index, for the layer.
    outcomes: Arc<TagSet>,
}

impl SentimentMe {
    pub fn new(model: SentimentModel) -> SentimentMe {
        let names: Vec<&str> = (0..model.maxent().num_outcomes()).map(|i| model.label(i)).collect();
        let outcomes = TagSet::new(<Categories>::ID, &names);
        SentimentMe { model, outcomes }
    }

    pub fn model(&self) -> &SentimentModel {
        &self.model
    }

    /// `probabilities(tokens)`: the maxent model's probability of each
    /// outcome, by outcome index, for the factory's context of `tokens`.
    pub fn probabilities<'s>(&self, tokens: &[&str], s: &'s mut Scratch) -> &'s [f64] {
        let maxent = self.model.maxent();
        s.probabilities.resize(maxent.num_outcomes(), 0.0);
        let context = self.model.factory().context(tokens, &mut s.extra);
        maxent.eval(&context, &mut s.probabilities);
        &s.probabilities
    }

    /// `getBestSentiment`: the label of the first highest probability.
    pub fn best_sentiment(&self, probabilities: &[f64]) -> &str {
        self.model.label(best_outcome(probabilities))
    }

    /// `predict(String[])`: the best label for `tokens`.
    pub fn predict(&self, tokens: &[&str], s: &mut Scratch) -> &str {
        let i = best_outcome(self.probabilities(tokens, s));
        self.model.label(i)
    }

    /// The outcomes best first: by probability in descending total order,
    /// ties in outcome order, so the first is `getBestSentiment`'s.
    pub fn rank(&self, probabilities: &[f64], order: &mut Vec<usize>) {
        order.clear();
        order.extend(0..probabilities.len());
        order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    }

    /// The `turbo:categories` layer of `tokens`: the best outcome
    /// (`getBestSentiment`) and every outcome's probability.
    pub fn categories(&self, tokens: &[&str], s: &mut Scratch) -> Categories {
        let probabilities = self.probabilities(tokens, s);
        let best = Tag(best_outcome(probabilities) as u16);
        Categories::document(Arc::clone(&self.outcomes), best, probabilities)
    }

    /// This annotator bound to write the [`SENTIMENT`] instance of
    /// `turbo:categories`.
    pub fn bound(self) -> Bound<SentimentMe> {
        Bound::new(self).write(0, SENTIMENT.name)
    }
}

thread_local! {
    /// The annotator's buffers, one set per thread.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

/// Reads a view's tokens and writes `turbo:categories`: the best outcome
/// and every outcome's probability. The default instance is
/// written unless the step is bound otherwise ([`SentimentMe::bound`]).
impl Annotator for SentimentMe {
    const ID: &'static str = "turbo-doccat:sentiment";
    type Reads = (View, Tokens);
    type Writes = (Categories,);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<(Categories,), Error> {
        if tokens.spans.view() != view.id() {
            return Err(Error::Annotator { annotator: Self::ID, detail: "tokens are not in the given view".into() });
        }
        let words = crate::layer::extract_tokens(Self::ID, tokens, view.text())?;
        Ok((SCRATCH.with_borrow_mut(|s| self.categories(&words, s)),))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.model.model_ref().clone())
    }
}

#[cfg(test)]
mod tests {
    use turbo_analysis::{Analyzer, Document, Key, Provenance, Span, Spans, ViewId};
    use turbo_train::{JavaString, Manifest, ModelPackage, WritableModel, write_gis_writable};

    use super::*;
    use crate::sentiment::model::{COMPONENT, MODEL_ENTRY, TOKEN_FACTORY};

    struct TwoOutcomeGis {
        labels: [JavaString; 2],
        features: [JavaString; 2],
        pattern: [u32; 2],
        weights: [[f64; 2]; 2],
    }

    impl WritableModel for TwoOutcomeGis {
        fn outcome_labels(&self) -> &[JavaString] {
            &self.labels
        }

        fn pred_labels(&self) -> &[JavaString] {
            &self.features
        }

        fn pattern(&self, _: usize) -> &[u32] {
            &self.pattern
        }

        fn parameters(&self, p: usize) -> &[f64] {
            &self.weights[p]
        }
    }

    fn fixture_sentiment_me() -> SentimentMe {
        let gis = TwoOutcomeGis {
            labels: [JavaString::new("positive"), JavaString::new("negative")],
            features: [JavaString::new("good"), JavaString::new("bad")],
            pattern: [0, 1],
            weights: [[2.0, -2.0], [-2.0, 2.0]],
        };
        let mut manifest = Manifest::new(COMPONENT, "en", 1_700_000_000_000);
        manifest.set("factory", TOKEN_FACTORY);
        let mut package = ModelPackage::new(manifest);
        package.add_entry(MODEL_ENTRY, write_gis_writable(&gis).unwrap());
        let model = SentimentModel::from_trained_archive(package.to_bytes()).unwrap();
        SentimentMe::new(model)
    }

    fn single_token_doc(word: &str) -> Document {
        let mut doc = Document::new(word);
        let mut spans = Spans::new(ViewId::SOURCE);
        spans.push(Span::new(0, word.len() as u32));
        doc.add(&Key::DEFAULT, Tokens { spans, sentence: None }, Provenance::by("test")).unwrap();
        let topic_tags = TagSet::new(<Categories>::ID, &["sports", "finance"]);
        doc.add(&Key::DEFAULT, Categories::document(topic_tags, Tag(0), &[0.8, 0.2]), Provenance::by("test")).unwrap();
        doc
    }

    #[test]
    fn bound_writes_canonical_sentiment_key_beside_default_categories() {
        assert_eq!(crate::sentiment::SENTIMENT.name, "sentiment");
        assert_eq!(crate::SENTIMENT.name, "sentiment");

        let analyzer = Analyzer::builder()
            .given(Key::<Tokens>::DEFAULT)
            .given(Key::<Categories>::DEFAULT)
            .step(fixture_sentiment_me().bound())
            .build()
            .unwrap();

        let mut docs = [single_token_doc("good"), single_token_doc("bad")];
        for result in analyzer.run(&mut docs) {
            result.unwrap();
        }

        let pos = docs[0].get_key(&crate::sentiment::SENTIMENT).unwrap();
        assert_eq!(pos.best_category(0), "positive");
        assert_eq!(docs[0].get_key(&Key::<Categories>::DEFAULT).unwrap().best_category(0), "sports");

        let neg = docs[1].get_key(&crate::SENTIMENT).unwrap();
        assert_eq!(neg.best_category(0), "negative");
        assert_eq!(docs[1].get_key(&Key::<Categories>::DEFAULT).unwrap().best_category(0), "sports");
    }
}
