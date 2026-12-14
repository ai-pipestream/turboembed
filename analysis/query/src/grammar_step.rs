//! The query step that runs the profile language's number and unit
//! grammar: the one reader of a query's quantities and percentages.

use std::sync::LazyLock;

use turbo_analysis::{Annotator, Bound, Document, Error, Refs, View};
use turbo_analysis_layers::{Money, Numbers, Ordinals, Quantities, Tokens};
use turbo_grammar::{GRAMMAR, GrammarAnnotator};

use crate::lang_model::normalize_language_code;

/// The unit grammars a profile can run, each with one parser pool shared
/// by its steps and their skip checks.
static GRAMMARS: [LazyLock<GrammarAnnotator>; 5] = [
    LazyLock::new(GrammarAnnotator::english),
    LazyLock::new(GrammarAnnotator::spanish),
    LazyLock::new(GrammarAnnotator::dutch),
    LazyLock::new(GrammarAnnotator::italian),
    LazyLock::new(GrammarAnnotator::portuguese),
];

/// Query wrapper around [`GrammarAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash.
///
/// Every query gets its quantities and percentages from the grammar, so a
/// unit word reads in any case (`3 METER`) and in the profile language's
/// own words (`tres metros`, `drie meter`). Numbers, ordinals and money
/// are chosen only when the query has a grammar trigger
/// ([`crate::model::has_grammar_trigger`]); without one, money stays with
/// `turbo-numeric`'s money extractor in the cursor step, and a span the
/// grammar reads as money holds no quantity.
pub struct QueryGrammarAnnotator {
    grammar: usize,
    config_hash: u64,
}

impl QueryGrammarAnnotator {
    pub fn english() -> Self {
        Self::of(0)
    }

    pub fn spanish() -> Self {
        Self::of(1)
    }

    pub fn dutch() -> Self {
        Self::of(2)
    }

    pub fn italian() -> Self {
        Self::of(3)
    }

    pub fn portuguese() -> Self {
        Self::of(4)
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

    fn of(grammar: usize) -> Self {
        let inner = &*GRAMMARS[grammar];
        let _ = inner.find("", turbo_analysis::ViewId::SOURCE);
        Self { grammar, config_hash: inner.config_hash() }
    }

    pub fn bound(self) -> Bound<Self> {
        Bound::new(self).write(0, GRAMMAR).write(1, GRAMMAR).write(3, GRAMMAR)
    }

    /// When the step has nothing to do: the query has no grammar trigger
    /// and holds no quantity or percentage the grammar reads
    /// ([`GrammarAnnotator::reads_no_quantity`]).
    pub(crate) fn skip_when(&self) -> fn(&Document) -> bool {
        [skip::<0>, skip::<1>, skip::<2>, skip::<3>, skip::<4>][self.grammar]
    }
}

fn skip<const G: usize>(doc: &Document) -> bool {
    doc.get::<Tokens>().is_some_and(|t| !crate::model::has_grammar_trigger(doc.source(), t))
        && GRAMMARS[G].reads_no_quantity(doc.source())
}

impl Annotator for QueryGrammarAnnotator {
    const ID: &'static str = "turbo-query:grammar";
    const VERSION: &'static str = GrammarAnnotator::VERSION;
    type Reads = (View, Tokens);
    type Writes = (Numbers, Quantities, Ordinals, Money);

    fn annotate(&self, (view, tokens): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let inner = &*GRAMMARS[self.grammar];
        if crate::model::has_grammar_trigger(view.text(), tokens) {
            return inner.annotate((view,));
        }
        let quantities = inner.find_quantities(view.text(), view.id())?;
        Ok((Numbers::new(view.id()), quantities, Ordinals::new(view.id()), Money::new(view.id())))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}
