//! Language by span (code switching): the language and script of each
//! run of a text, for documents that change language part way.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

pub mod annotate;
mod calibrated;
pub mod decode;
pub mod detector;
pub mod gold;
mod script_only;
pub mod scripts;
pub mod units;

pub use annotate::summary;
pub use calibrated::{CalibratedSpanDetector, calibration_identity};
pub use detector::{NgramDetector, Run, Settings, SpanDetector, SpanScratch};
pub use script_only::ScriptDetector;
