//! Schema-driven extraction with one GLiNER2 encoder pass: entity types,
//! document classification tasks and structured record types together
//! (docs/schema-extract.md).

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

pub mod annotator;
mod config_hash;
pub mod decode;
mod evidence;
pub mod export;
pub mod layer;
pub mod model;
pub mod prompt;
pub mod schema;
pub mod window;

pub use annotator::SchemaAnnotator;
pub use decode::{Corroborate, Extraction, decode};
pub use layer::Records;
pub use model::{ExtractError, Gliner2Extractor};
pub use schema::{
    Cardinality, Check, ClassificationTask, EntityType, ExtractionSchema, FieldSpec, Label, Limits, SchemaError,
    Source, StructureSpec,
};
