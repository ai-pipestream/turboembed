//! Query wrappers around the language detectors and the grammar
//! annotator.

use turbo_analysis::{Annotator, Bound, Error, ModelRef, Refs, View};
use turbo_analysis_layers::{Language, LanguageSpans, Money, Numbers, Ordinals, Quantities, Sentences, Tokens};
use turbo_grammar::{GRAMMAR, GrammarAnnotator};
use turbo_langspan::{NgramDetector, ScriptDetector};

use super::normalize_language_code;

/// Script-only evidence until the trained language head in #1525 is available.
pub fn default_span_detector() -> ScriptDetector {
    ScriptDetector
}

/// Query wrapper for script or trained n-gram language detection.
pub enum QuerySpanDetector {
    Script(ScriptDetector),
    Ngram(NgramDetector),
}

impl QuerySpanDetector {
    /// Wraps model-free script evidence for query processing.
    pub fn new(inner: ScriptDetector) -> Self {
        Self::Script(inner)
    }

    /// Wraps the trained n-gram language detector.
    pub fn with_ngram(inner: NgramDetector) -> Self {
        Self::Ngram(inner)
    }
}

impl Annotator for QuerySpanDetector {
    const ID: &'static str = ScriptDetector::ID;
    const VERSION: &'static str = ScriptDetector::VERSION;
    type Reads = (View, Option<Sentences>, Option<Tokens>);
    type Writes = (LanguageSpans, Language);

    fn model(&self) -> Option<ModelRef> {
        match self {
            Self::Script(inner) => inner.model(),
            Self::Ngram(inner) => inner.model(),
        }
    }

    fn config_hash(&self) -> u64 {
        match self {
            Self::Script(inner) => inner.config_hash(),
            Self::Ngram(inner) => inner.config_hash(),
        }
    }

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        match self {
            Self::Script(inner) => inner.annotate(input),
            Self::Ngram(inner) => inner.annotate(input),
        }
    }
}

/// Query wrapper around [`GrammarAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash.
pub struct QueryGrammarAnnotator {
    inner: GrammarAnnotator,
    config_hash: u64,
}

impl QueryGrammarAnnotator {
    pub fn english() -> Self {
        Self::from_inner(GrammarAnnotator::english())
    }

    pub fn spanish() -> Self {
        Self::from_inner(GrammarAnnotator::spanish())
    }

    pub fn dutch() -> Self {
        Self::from_inner(GrammarAnnotator::dutch())
    }

    pub fn italian() -> Self {
        Self::from_inner(GrammarAnnotator::italian())
    }

    pub fn portuguese() -> Self {
        Self::from_inner(GrammarAnnotator::portuguese())
    }

    pub fn for_language(lang: &str) -> Self {
        match normalize_language_code(lang).as_str() {
            "spa" | "es" => Self::spanish(),
            "nld" | "nl" => Self::dutch(),
            "ita" | "it" => Self::italian(),
            "por" | "pt" => Self::portuguese(),
            _ => Self::english(),
        }
    }

    fn from_inner(inner: GrammarAnnotator) -> Self {
        let _ = inner.find("", turbo_analysis::ViewId::SOURCE);
        let config_hash = inner.config_hash();
        Self { inner, config_hash }
    }

    pub fn bound(self) -> Bound<Self> {
        Bound::new(self).write(0, GRAMMAR).write(1, GRAMMAR).write(3, GRAMMAR)
    }
}

impl Annotator for QueryGrammarAnnotator {
    const ID: &'static str = "turbo-query:grammar";
    const VERSION: &'static str = GrammarAnnotator::VERSION;
    type Reads = (View, Tokens);
    type Writes = (Numbers, Quantities, Ordinals, Money);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        if !crate::model::has_grammar_trigger(view.text(), tokens) {
            return Ok((
                Numbers::new(view.id()),
                Quantities::new(view.id()),
                Ordinals::new(view.id()),
                Money::new(view.id()),
            ));
        }
        self.inner.annotate((view,))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}
