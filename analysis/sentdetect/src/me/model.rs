//! A sentence detector model: OpenNLP's `SentenceModel` with the settings
//! `SentenceDetectorFactory` reads from it.

use turbo_analysis::ModelRef;
use turbo_maxent::{Dictionary, JavaString, MaxentModel, ModelFile};

use crate::abbreviation::AbbreviationIndex;
use crate::context::Limits;
use crate::eos::{EndOfSentence, default_eos_characters};
use crate::error::ModelError;

/// The classifier's entry in the model archive.
pub const MODEL_ENTRY: &str = "sent.model";
/// The abbreviation dictionary's entry, when the model has one.
pub const ABBREVIATIONS_ENTRY: &str = "abbreviations.dictionary";
/// The one factory class whose behaviour this port reproduces.
pub const FACTORY: &str = "opennlp.tools.sentdetect.SentenceDetectorFactory";

/// An opened `SentenceDetectorME` model.
///
/// A nonempty manifest punctuation list is authoritative. If absent or
/// empty, use the same language defaults as the native trainer.
#[derive(Debug)]
pub struct SentenceModel {
    language: String,
    use_token_end: bool,
    eos: EndOfSentence,
    maxent: MaxentModel,
    split: usize,
    abbreviations: Option<Dictionary>,
    index: Option<AbbreviationIndex>,
    limits: Limits,
    model_ref: ModelRef,
}

impl SentenceModel {
    /// Opens a trained `SentenceDetectorME` archive produced by `turbo-train-components`
    /// (`TrainedSentenceModel::package`).
    pub fn from_trained_archive(bytes: Vec<u8>) -> Result<SentenceModel, ModelError> {
        SentenceModel::open(ModelFile::from_trained_archive(bytes)?)
    }

    /// Reads the model from an opened model file, checking what OpenNLP
    /// checks: the component, the factory, a `useTokenEnd` property and the
    /// outcomes `s` and `n`.
    pub fn open(file: ModelFile) -> Result<SentenceModel, ModelError> {
        if file.component_name() != "SentenceDetectorME" {
            return Err(ModelError::Component(file.component_name().into()));
        }
        let manifest = file.manifest();
        if let Some(factory) = manifest.get("factory")
            && factory != FACTORY
        {
            return Err(ModelError::Factory(factory.into()));
        }
        // Boolean.valueOf: true for "true" in any case, false otherwise.
        let use_token_end =
            manifest.get("useTokenEnd").ok_or(ModelError::MissingUseTokenEnd)?.eq_ignore_ascii_case("true");
        let eos = EndOfSentence::from_chars(
            manifest
                .get("eosCharacters")
                .filter(|chars| !chars.is_empty())
                .unwrap_or_else(|| default_eos_characters(file.language())),
        )
        .map_err(ModelError::EosCharacters)?;
        let maxent = file.maxent(MODEL_ENTRY)?;
        let split = maxent.outcome_index("s");
        let (Some(split), Some(_), 2) = (split, maxent.outcome_index("n"), maxent.num_outcomes()) else {
            return Err(ModelError::Outcomes(maxent.outcomes().map(JavaString::to_string_lossy).collect()));
        };
        let abbreviations = file.dictionary(ABBREVIATIONS_ENTRY)?;
        let index = abbreviations.as_ref().map(AbbreviationIndex::new);
        // Only a one-token entry can equal a word, which is one token.
        let longest_entry = abbreviations.as_ref().map_or(0, |d| {
            d.entries()
                .filter_map(|mut tokens| match (tokens.next(), tokens.next()) {
                    (Some(token), None) => Some(token.encode_utf16().count()),
                    _ => None,
                })
                .max()
                .unwrap_or(0)
        });
        let limits =
            Limits { feature: maxent.predicates().map(<[u8]>::len).max().unwrap_or(0), abbreviation: longest_entry };
        let model_ref = ModelRef {
            id: format!("turbo:SentenceDetectorME:{}", file.language()),
            revision: file.opennlp_version().into(),
            sha256: file.sha256().to_hex(),
        };
        Ok(SentenceModel {
            language: file.language().into(),
            use_token_end,
            eos,
            maxent,
            split,
            abbreviations,
            index,
            limits,
            model_ref,
        })
    }

    /// The manifest's `Language`.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Whether a sentence starts after the whitespace that follows its
    /// end character (`useTokenEnd`), or right after the end character.
    pub fn use_token_end(&self) -> bool {
        self.use_token_end
    }

    /// The characters that can end a sentence.
    pub fn eos(&self) -> &EndOfSentence {
        &self.eos
    }

    /// The classifier.
    pub fn maxent(&self) -> &MaxentModel {
        &self.maxent
    }

    /// The index of outcome `s` (a split); the other outcome is `n`.
    pub fn split_outcome(&self) -> usize {
        self.split
    }

    /// The abbreviation dictionary, when the model has one.
    pub fn abbreviations(&self) -> Option<&Dictionary> {
        self.abbreviations.as_ref()
    }

    pub(crate) fn abbreviation_index(&self) -> Option<&AbbreviationIndex> {
        self.index.as_ref()
    }

    /// The longest predicate and the longest one-token dictionary entry,
    /// beyond which the context generator need not build a word.
    pub(crate) fn limits(&self) -> Limits {
        self.limits
    }

    /// What layers record as their model: `turbo:SentenceDetectorME:`
    /// and the language, the OpenNLP version that trained it, and the
    /// SHA-256 of the model file.
    pub fn model_ref(&self) -> &ModelRef {
        &self.model_ref
    }

    #[cfg(test)]
    pub(crate) fn test_model() -> SentenceModel {
        Self::test_model_with("en", ".!?")
    }

    #[cfg(test)]
    pub(crate) fn test_model_with(language: &str, punctuation: &str) -> SentenceModel {
        let mut raw = Vec::new();
        let push_utf = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u16).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_utf(&mut raw, "TURBO-QN-1");
        raw.extend_from_slice(&2i32.to_le_bytes());
        push_utf(&mut raw, "s");
        push_utf(&mut raw, "n");
        raw.extend_from_slice(&1i32.to_le_bytes());
        let len = punctuation.chars().count();
        push_utf(&mut raw, &format!("{len} 0"));
        raw.extend_from_slice(&(len as i32).to_le_bytes());
        for ch in punctuation.chars() {
            push_utf(&mut raw, &format!("eos={ch}"));
        }
        for _ in 0..len {
            raw.extend_from_slice(&5.0f64.to_le_bytes());
        }
        let maxent = MaxentModel::from_trained_bytes(&raw).unwrap();
        SentenceModel {
            language: language.into(),
            use_token_end: true,
            eos: EndOfSentence::from_chars(punctuation).unwrap(),
            maxent,
            split: 0,
            abbreviations: None,
            index: None,
            limits: Limits { feature: 16, abbreviation: 0 },
            model_ref: ModelRef {
                id: "turbo:SentenceDetectorME:en".into(),
                revision: "test".into(),
                sha256: String::new(),
            },
        }
    }
}
