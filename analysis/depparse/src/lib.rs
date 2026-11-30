//! Typed dependency trees, arc-standard linear and feedforward neural
//! transition parsers, non-projective `SWAP` and pseudo-projective lifting,
//! bidirectional offset-tracked document annotation, and UAS/LAS evaluation.
//! Node indexes are zero-based; `None` is the artificial root's outgoing arc.
//!
//! Word and token graph indexes cannot be mixed:
//! ```compile_fail
//! use turbo_analysis::Ix;
//! use turbo_analysis_layers::{Tokens, Words};
//! use turbo_depparse::DependencyGraph;
//! fn invalid(graph: &DependencyGraph<Words>, token: Ix<Tokens>) {
//!     graph.children(token).unwrap();
//! }
//! ```

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

mod annotator;
mod context;
mod encoding;
mod evaluation;
pub use encoding::LabelEncoding;
mod graph;
mod held_out;
mod model;
mod projective;
mod sample;
mod swap;
mod training;
mod transition;

pub use annotator::{DependencyAnnotator, DependencyBackend};
pub use context::{DependencyContextGenerator, ParserInput};
pub use evaluation::{AttachmentScores, DependencyCrossValidator, DependencyEvaluator, DependencyParser};
pub use graph::{
    ArcDirection, DependencyArc, DependencyGraph, PathIndex, PathSearch, PathStep, ResolvedDependencyArc,
    ResolvedDependencyNode,
};
pub use held_out::{EvaluationSubset, HeldOutEvaluation};
pub use model::{DependencyModel, DependencyParserME};
pub use sample::{DependencyEventStream, DependencySample};
pub use swap::SwapOracle;
pub use training::TrainingMode;
pub use transition::{ArcStandardOracle, ArcStandardState, Position, Transition};

/// A checked public boundary, invalid model, or unavailable transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn error(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}

pub mod feedforward;
pub use feedforward::{
    Activation, FeatureLayout, FeedforwardContext, FeedforwardDependencyModel, FeedforwardDependencyParser,
    FeedforwardDependencyTrainer, FeedforwardEpoch, FeedforwardFeatureIds, FeedforwardSettings, NeuralWeights,
    Vocabulary,
};
