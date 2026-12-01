//! Sentence and paragraph detection, ported from OpenNLP 3.x onto the
//! analysis API.
//!
//! - [`NewlineDetector`] writes one sentence per non-blank line, as
//!   OpenNLP's `NewlineSentenceDetector` does.
//! - [`ParagraphDetector`] writes the paragraphs of a view, runs of
//!   non-blank lines, as `turbo:structure` blocks.
//! - [`SentenceDetector`] splits a view into sentences with an OpenNLP
//!   maxent model ([`SentenceModel`]), as `SentenceDetectorME` does, and
//!   writes a probability per sentence.
//! - [`RuleSentenceDetector`] splits a view into sentences with the UAX #29
//!   sentence rules tailored per language ([`rules`]), for the languages
//!   that have no model.
//!
//! The maxent and rule detectors can consult a classified
//! [`AbbreviationInventory`] ([`inventory`]) on top of their own data.
//!
//! The newline, paragraph and rule detectors need no model. Every detector
//! uses the Unicode `White_Space` property as its whitespace, and works on
//! the bytes of the view it reads: every offset it writes is a UTF-8 byte
//! offset into that view, on a character boundary. Each has a plain
//! function underneath ([`newline_spans`], [`paragraph_spans`],
//! [`SentenceDetector::detect`], [`RuleSplitter::split`]) for callers
//! outside a pipeline. docs/segmentation.md describes them all.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

pub mod eos;
pub mod error;
pub mod features;
pub mod inventory;
pub mod me;
pub mod newline;
pub mod paragraph;
mod retain;
pub mod rules;

mod abbreviation;
pub mod context;
mod scan;
mod units;

pub use eos::{EndOfSentence, Position, Scanned};
pub use error::ModelError;
pub use features::Features;
pub use inventory::{
    Abbreviation, AbbreviationClass, AbbreviationClasses, AbbreviationError, AbbreviationInventories,
    AbbreviationInventory, AbbreviationPreset, ContextRule, Verdict,
};
pub use me::{Candidate, Decision, Scratch, SentenceDetector, SentenceModel};
pub use newline::{NewlineDetector, newline_spans};
pub use paragraph::{ParagraphDetector, paragraph_spans};
pub use rules::{
    LineBreaks, RuleScratch, RuleSentenceDetector, RuleSplitter, Rules, UNPUNCTUATED_SCRIPTS, UnpunctuatedSplitter,
    has_unpunctuated_script, is_unpunctuated_script, needs_unpunctuated_fallback,
};

use turbo_analysis::Error;

/// Refuses a text whose offsets would not fit in a `u32`.
fn check_len(annotator: &'static str, text: &str) -> Result<(), Error> {
    if u32::try_from(text.len()).is_ok() {
        Ok(())
    } else {
        Err(Error::Annotator {
            annotator,
            detail: format!("a text of {} bytes is past the u32 offset range", text.len()),
        })
    }
}

/// The configuration hash of a detector with no option: one FNV-1a step on
/// the number of its whitespace definition, 2 for Unicode `White_Space`.
/// The number is fixed so that stored provenance stays comparable across
/// builds; it changes only if the whitespace definition ever does.
const WHITESPACE_HASH: u64 = (turbo_analysis::FNV1A_OFFSET_BASIS ^ 2).wrapping_mul(turbo_analysis::FNV1A_PRIME);

/// `h` with the eight bytes of `x` folded in, FNV-1a: a configuration
/// hash extended with an abbreviation inventory's hash.
fn fold_hash(h: u64, x: u64) -> u64 {
    turbo_analysis::Fnv1a::with_seed(h).u64(x).finish()
}
