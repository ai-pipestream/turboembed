//! TokenizerME as an annotator: reads the view and, when the document has
//! them, the sentences; writes the tokens and a confidence per token.

use turbo_analysis::{Annotator, Error, ModelRef, Refs, View};
use turbo_analysis_layers::{Confidence, Sentences, Tokens};

use super::model::COMPONENT_NAME;
use super::tokenizer::{Scratch, TokenizerMe};
use crate::unit::{check_view_len, tokenize_units_with};

impl Annotator for TokenizerMe {
    const ID: &'static str = "turbo-tokenize:maxent";
    const VERSION: &'static str = "1";
    type Reads = (View, Option<Sentences>);
    type Writes = (Tokens, Confidence<Tokens>);

    fn annotate(&self, (view, sentences): Refs<'_, Self>) -> Result<(Tokens, Confidence<Tokens>), Error> {
        let mut confidence = Vec::new();
        let tokens = self.annotate_into(view, sentences, &mut confidence)?;
        Ok((tokens, Confidence::new(confidence)))
    }

    /// The model file: `TokenizerME` and its language as the id, the
    /// OpenNLP version that trained it as the revision, and the file's
    /// SHA-256.
    fn model(&self) -> Option<ModelRef> {
        let m = &self.model;
        Some(ModelRef {
            id: format!("{COMPONENT_NAME}:{}", m.language()),
            revision: m.opennlp_version().to_string(),
            sha256: m.sha256().to_hex(),
        })
    }

    fn config_hash(&self) -> u64 {
        self.options.config_hash()
    }
}

impl TokenizerMe {
    /// The tokens of `view`, with each token's probability pushed onto
    /// `confidence`. A view past the `u32` byte limit is refused before
    /// `confidence` is reserved, so it costs no allocation that grows with
    /// its length.
    fn annotate_into(
        &self,
        view: &View,
        sentences: Option<&Sentences>,
        confidence: &mut Vec<f64>,
    ) -> Result<Tokens, Error> {
        let len = view.text().len();
        check_view_len(Self::ID, len)?;
        let mut scratch = Scratch::new();
        confidence.reserve_exact(len / 6);
        tokenize_units_with(
            Self::ID,
            view,
            sentences,
            |text, _, out| self.tokenize_with(text, &mut scratch, out),
            |p: f64| confidence.push(p),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenizerOptions;
    use crate::me::model::{MODEL_ENTRY, TokenizerModel};
    use turbo_analysis::{Document, Span, Spans};
    use turbo_train::{Event, Key, Manifest, ModelPackage, TrainingConfiguration, TrainingParameters};

    /// A tokenizer over a model of outcomes `T` and `F` from the
    /// workspace's GIS trainer. Its features are arbitrary: the tests only
    /// need it to run.
    fn trained_tokenizer() -> TokenizerMe {
        let events = [Event::from_strs("T", &["a"]), Event::from_strs("F", &["b"])];
        let mut params = TrainingParameters::new();
        params.put(Key::ITERATIONS, 1);
        params.put(Key::CUTOFF, 0);
        let (model, _) =
            turbo_train::gis::train_events(&events, &params, &mut TrainingConfiguration::default()).unwrap();
        let mut manifest = Manifest::new(COMPONENT_NAME, "en", 0);
        manifest.set("useAlphaNumericOptimization", "false");
        let mut package = ModelPackage::new(manifest);
        package.add_entry(MODEL_ENTRY, turbo_train::write_gis(&model).unwrap());
        let model = TokenizerModel::from_trained_archive(package.to_bytes()).unwrap();
        TokenizerMe::new(model, TokenizerOptions::default())
    }

    /// One sentence over the `é` that starts `view`.
    fn first_char_sentence(view: &View) -> Sentences {
        let mut spans = Spans::new(view.id());
        spans.push(Span::new(0, 2));
        Sentences { spans }
    }

    #[test]
    fn rejects_oversized_view_with_or_without_sentences() {
        let tokenizer = trained_tokenizer();
        let doc = Document::new("é a");
        let view = doc.get::<View>().unwrap();
        let sentences = first_char_sentence(view);
        crate::unit::VIEW_BYTE_LIMIT.set(view.text().len());

        for sentences in [None, Some(&sentences)] {
            let (tokens, _) = tokenizer.annotate((view, sentences)).unwrap();
            assert_eq!(tokens.spans.iter().next().unwrap().1, Span::new(0, 2));
        }

        crate::unit::VIEW_BYTE_LIMIT.set(view.text().len() - 1);
        for sentences in [None, Some(&sentences)] {
            assert_eq!(
                tokenizer.annotate((view, sentences)).err(),
                Some(Error::Annotator { annotator: TokenizerMe::ID, detail: "view text is 4 bytes, past 3".into() }),
            );
        }
    }

    #[test]
    fn oversized_view_is_refused_before_confidence_is_reserved() {
        let tokenizer = trained_tokenizer();
        // 9 UTF-8 bytes in 8 chars: a limit of 8 refuses it by bytes and
        // would not by chars, and a sixth of its length reserves a slot.
        let doc = Document::new("é abcdef");
        let view = doc.get::<View>().unwrap();
        let sentences = first_char_sentence(view);
        crate::unit::VIEW_BYTE_LIMIT.set(view.text().len() - 1);
        for sentences in [None, Some(&sentences)] {
            let mut confidence = Vec::new();
            assert_eq!(
                tokenizer.annotate_into(view, sentences, &mut confidence).err(),
                Some(Error::Annotator { annotator: TokenizerMe::ID, detail: "view text is 9 bytes, past 8".into() }),
            );
            assert_eq!(confidence.capacity(), 0, "confidence was reserved for a refused view");
        }
    }
}
