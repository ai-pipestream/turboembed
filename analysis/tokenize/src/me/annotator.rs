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
        let len = view.text().len();
        check_view_len(Self::ID, len)?;
        let mut scratch = Scratch::new();
        let mut confidence = Vec::with_capacity(len / 6);
        let tokens = tokenize_units_with(
            Self::ID,
            view,
            sentences,
            |text, _, out| self.tokenize_with(text, &mut scratch, out),
            |p: f64| confidence.push(p),
        )?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TokenizerOptions;
    use crate::me::model::{MODEL_ENTRY, TokenizerModel};
    use turbo_analysis::{Document, Span, Spans};
    use turbo_train::{Event, Key, Manifest, ModelPackage, TrainingConfiguration, TrainingParameters};

    #[test]
    fn rejects_oversized_view_with_or_without_sentences() {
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
        let tokenizer = TokenizerMe::new(model, TokenizerOptions::default());

        let doc = Document::new("é a");
        let view = doc.get::<View>().unwrap();
        let mut spans = Spans::new(view.id());
        spans.push(Span::new(0, 2));
        let sentences = Sentences { spans };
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
}
