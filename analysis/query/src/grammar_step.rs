//! The query step that runs the profile language's number and unit
//! grammar for quantities and percentages.

use std::sync::LazyLock;

use turbo_analysis::{Annotator, Bound, Document, Error, Refs, View};
use turbo_analysis_layers::{Money, Numbers, Ordinals, Quantities, Tokens};
use turbo_grammar::{GRAMMAR, GrammarAnnotator, QuantityWords};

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

/// Each grammar's number and unit words, for the skip check.
static WORDS: [LazyLock<QuantityWords>; 5] = [
    LazyLock::new(|| GRAMMARS[0].quantity_words()),
    LazyLock::new(|| GRAMMARS[1].quantity_words()),
    LazyLock::new(|| GRAMMARS[2].quantity_words()),
    LazyLock::new(|| GRAMMARS[3].quantity_words()),
    LazyLock::new(|| GRAMMARS[4].quantity_words()),
];

/// Query wrapper around [`GrammarAnnotator`] with pre-warmed parser state and
/// forwarded configuration hash.
///
/// The grammar supplies quantities and percentages, so a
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
    /// and no token in the grammar's unit words follows a number
    /// ([`follows_a_number`]).
    pub(crate) fn skip_when(&self) -> fn(&Document) -> bool {
        [skip::<0>, skip::<1>, skip::<2>, skip::<3>, skip::<4>][self.grammar]
    }
}

fn skip<const G: usize>(doc: &Document) -> bool {
    doc.get::<Tokens>().is_some_and(|t| {
        !crate::model::has_grammar_trigger(doc.source(), t) && !follows_a_number(doc.source(), t, &WORDS[G])
    })
}

/// Whether a unit word of `words` follows a number: a token after a
/// numeric word or a number word, across any punctuation (`3 metros`,
/// `tres metros`, `½ teaspoon`, `20 (kg)`), or a symbol the tokenizer
/// keeps no token for right after one (`100%`, `85°`, `las dos %`). Each
/// token is one lookup, and so is each symbol between tokens; a number
/// word is looked up only after a unit word.
fn follows_a_number(text: &str, tokens: &Tokens, words: &QuantityWords) -> bool {
    let (starts, ends) = tokens.spans.columns();
    let number = |w: &str| w.chars().any(char::is_numeric) || words.is_number(w);
    (0..starts.len()).any(|i| {
        let (start, end) = (starts[i] as usize, ends[i] as usize);
        let gap = text[end..starts.get(i + 1).map_or(text.len(), |&s| s as usize)].trim_start();
        // The tokenizer can leave the symbol and adjacent punctuation
        // together in the gap (`100%, guaranteed`, `85°.`).
        if let Some(symbol) = gap.chars().next()
            && words.is_unit(&gap[..symbol.len_utf8()])
            && number(&text[start..end])
        {
            return true;
        }
        words.is_unit(&text[start..end]) && {
            let other = |c: char| !c.is_alphanumeric();
            number(text[..start].trim_end_matches(other).rsplit(other).next().unwrap_or_default())
        }
    })
}

/// Without a grammar trigger, only uppercase storage symbols identify
/// bytes. Keep a search such as `256 gb ssd` in free text. A trigger like
/// the joined number and unit in `16gb` keeps the full grammar's reading.
fn storage_case(text: &str, quantities: Quantities) -> Quantities {
    let ambiguous = |span: turbo_analysis::Span| {
        matches!(
            text[span.range()].as_bytes(),
            [.., b'k' | b'm' | b'g' | b't' | b'p', b'b' | b'B'] | [.., b'K' | b'M' | b'G' | b'T' | b'P', b'b']
        )
    };
    if !quantities.spans.iter().any(|(_, span)| ambiguous(span)) {
        return quantities;
    }
    let mut kept = Quantities::new(quantities.spans.view());
    for (i, span) in quantities.spans.iter() {
        if !ambiguous(span) {
            kept.push(quantities.get(i));
        }
    }
    kept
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
        let quantities = storage_case(view.text(), inner.find_quantities(view.text(), view.id())?);
        Ok((Numbers::new(view.id()), quantities, Ordinals::new(view.id()), Money::new(view.id())))
    }

    fn config_hash(&self) -> u64 {
        self.config_hash
    }
}

#[cfg(test)]
#[path = "grammar_step_tests.rs"]
mod tests;
