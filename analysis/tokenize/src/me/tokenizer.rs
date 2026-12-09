//! The maxent tokenizer: OpenNLP's `TokenizerME.tokenizePos`.

use turbo_analysis::Span;
use turbo_maxent::best_outcome;
use turbo_unicode::Utf16Cursor;

use crate::TokenizerOptions;

use super::context::{Features, UnitFacts, token_context};
use super::model::TokenizerModel;
use super::units::WhitespaceUnits;

/// The buffers one document's tokenization reuses: the features of the
/// current position, the model's output and the dictionary probe. Make
/// one per document (or per thread) and pass it to every call.
#[derive(Clone, Debug, Default)]
pub struct Scratch {
    features: Features,
    probs: Vec<f64>,
    lowered: String,
}

impl Scratch {
    pub fn new() -> Scratch {
        Scratch::default()
    }
}

/// TokenizerME over a loaded model.
#[derive(Debug, Clone)]
pub struct TokenizerMe {
    pub(crate) model: TokenizerModel,
    pub(crate) options: TokenizerOptions,
}

impl TokenizerMe {
    pub fn new(model: TokenizerModel, options: TokenizerOptions) -> TokenizerMe {
        TokenizerMe { model, options }
    }

    /// The loaded model. (`Annotator::model` gives its `ModelRef`.)
    pub fn tokenizer_model(&self) -> &TokenizerModel {
        &self.model
    }

    pub fn options(&self) -> TokenizerOptions {
        self.options
    }

    /// Appends the tokens of `text` to `out`, each a byte span of `text`
    /// with its probability, in the order `tokenizePos` returns them and
    /// with the values `probs()` gives. Allocates only what `out` and a
    /// fresh [`Scratch`] need; use [`tokenize_with`](Self::tokenize_with)
    /// to reuse the buffers.
    ///
    /// # Panics
    ///
    /// Panics if `text` exceeds `u32::MAX` UTF-8 bytes, before changing `out`.
    pub fn tokenize(&self, text: &str, out: &mut Vec<(Span, f64)>) {
        self.tokenize_with(text, &mut Scratch::new(), out);
    }

    /// [`tokenize`](Self::tokenize) with the caller's buffers.
    ///
    /// Each whitespace unit of one code unit, or one the alphanumeric
    /// check accepts, is a token with probability 1. In any other unit the
    /// model decides, at every UTF-16 position from the second, whether a
    /// token boundary falls there; a token's probability is the product
    /// of the best outcome's probability at every position inside it,
    /// its closing split included. When the model splits a unit that the
    /// abbreviation dictionary lists, the unit is emitted from the current
    /// token start to its end and the cursor jumps forward by the number
    /// of dots in the unit; decisions resume after the new token's first
    /// character. The emitted spans can overlap.
    ///
    /// The one difference from the Java: a split between the two halves
    /// of a character outside the Basic Multilingual Plane is not a UTF-8
    /// boundary, so it is not taken. The model is still evaluated there,
    /// and the token simply goes on, its probability multiplied by that
    /// decision's as at any other position: the two tokens Java returns on
    /// either side of that split, each of which can hold more than half a
    /// character, come out as one with the product of their probabilities.
    /// Likewise a token start that the abbreviation jump would put between
    /// two halves moves to the end of the character, and the cursor moves
    /// with it so the low half before the new start is not evaluated and a
    /// half-character token Java returns after the jump has no counterpart
    /// here.
    ///
    /// # Panics
    ///
    /// Panics if `text` exceeds `u32::MAX` UTF-8 bytes, before changing either buffer.
    pub fn tokenize_with(&self, text: &str, scratch: &mut Scratch, out: &mut Vec<(Span, f64)>) {
        crate::assert_span_text_len(text.len());
        let maxent = self.model.maxent();
        scratch.probs.resize(maxent.num_outcomes(), 0.0);
        let units = WhitespaceUnits::new(text, self.options.keep_newlines);
        for (start, end) in units {
            let unit = &text[start..end];
            if fewer_than_two_units(unit) || self.model.alphanumeric().is_some_and(|a| a.test(unit)) {
                out.push((span(start, end), 1.0));
            } else {
                self.split_unit(unit, start, scratch, out);
            }
        }
    }

    /// The model's loop over one unit at byte `base` of the text.
    fn split_unit(&self, unit: &str, base: usize, scratch: &mut Scratch, out: &mut Vec<(Span, f64)>) {
        let maxent = self.model.maxent();
        let Scratch { features, probs, lowered } = scratch;
        // The dictionary is asked about the unit as a whole, so once.
        let abbreviation = self.model.abbreviations().is_some_and(|d| d.contains_with(unit, lowered));
        let facts = UnitFacts::of(unit, abbreviation).with_affix_limits(self.model.affix_limits());
        let end = unit.len();
        // The current token's start, a byte offset in the unit; `end` when
        // the abbreviation jump went past the unit's end.
        let mut start = 0;
        let mut prob = 1.0;
        let mut at = Utf16Cursor::new(unit);
        at.step_forward();
        while !at.at_end() {
            token_context(&at, facts, features);
            maxent.eval_features(features.iter(), probs);
            let outcome = self.model.outcome(best_outcome(probs));
            prob *= probs[outcome.index];
            if outcome.split {
                if abbreviation {
                    if start < end {
                        out.push((span(base + start, base + end), prob));
                    }
                    let dots = unit.bytes().filter(|&b| b == b'.').count();
                    for _ in 0..dots {
                        at.step_forward();
                    }
                    let mut next = at;
                    next.step_forward();
                    if !next.char_start() {
                        next.step_forward();
                    }
                    start = next.byte_offset();
                    at = next;
                    // Fall through to the step below: the next decision
                    // is after the new token's first character, as after
                    // any other split, never at its start. This differs
                    // from OpenNLP until the fix is released there (#2479,
                    // `abbreviation-jump` in `turbo_goldens::expect::upstream`).
                } else if at.char_start() {
                    out.push((span(base + start, base + at.byte_offset()), prob));
                    start = at.byte_offset();
                } else {
                    // Between the halves of a pair: not taken.
                    at.step_forward();
                    continue;
                }
                prob = 1.0;
            }
            at.step_forward();
        }
        if start < end {
            out.push((span(base + start, base + end), prob));
        }
    }
}

/// `tok.length() < 2`: one character of at most three UTF-8 bytes, which
/// is one UTF-16 code unit.
#[inline]
fn fewer_than_two_units(unit: &str) -> bool {
    match unit.len() {
        1 => true,
        2 | 3 => unit.chars().nth(1).is_none(),
        _ => false,
    }
}

/// The offsets fit: [`TokenizerMe::tokenize_with`] checked the text's length.
#[inline]
fn span(start: usize, end: usize) -> Span {
    Span::new(start as u32, end as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    /// A model of outcomes `T` and `F` from the workspace's GIS trainer.
    /// Its features are arbitrary: the tests only need it to run.
    fn trained_model() -> TokenizerModel {
        use crate::me::model::{COMPONENT_NAME, MODEL_ENTRY};
        use turbo_train::{Event, Key, Manifest, ModelPackage, TrainingConfiguration, TrainingParameters};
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
        TokenizerModel::from_trained_archive(package.to_bytes()).unwrap()
    }

    #[test]
    fn oversized_text_panics_before_any_token() {
        let tokenizer = TokenizerMe::new(trained_model(), TokenizerOptions::default());
        let text = "ab cd";
        let mut scratch = Scratch::new();
        let mut out = vec![(Span::new(7, 8), 0.5)];
        crate::SPAN_BYTE_LIMIT.set(text.len());
        tokenizer.tokenize_with(text, &mut scratch, &mut out);
        assert!(out.len() > 1, "the model tokenizes text at the limit");

        crate::SPAN_BYTE_LIMIT.set(text.len() - 1);
        let mut out = vec![(Span::new(7, 8), 0.5)];
        for panic in [
            catch_unwind(AssertUnwindSafe(|| tokenizer.tokenize_with(text, &mut scratch, &mut out))).unwrap_err(),
            catch_unwind(AssertUnwindSafe(|| tokenizer.tokenize(text, &mut out))).unwrap_err(),
        ] {
            assert_eq!(
                panic.downcast_ref::<String>().map(String::as_str),
                Some("text is 5 bytes, past the 4-byte span limit")
            );
        }
        assert_eq!(out, [(Span::new(7, 8), 0.5)]);
    }

    #[test]
    fn short_units() {
        assert!(fewer_than_two_units("a"));
        assert!(fewer_than_two_units("\u{e9}"));
        assert!(fewer_than_two_units("\u{20ac}"));
        assert!(!fewer_than_two_units("\u{1f600}"), "a pair is two code units");
        assert!(!fewer_than_two_units("ab"));
        assert!(!fewer_than_two_units("a\u{e9}"));
    }
}
