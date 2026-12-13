//! Binary protobuf ingestion for `ai.pipestream.document.v1.Document` into
//! [`turbo_analysis::Document`] and typed `turbo-analysis-layers`
//! ([`Structure`], [`Tables`], [`LayoutBoxes`], [`KeyValuePairs`], and
//! [`Boilerplate<Structure>`]), with bidirectional [`ViewId::SOURCE`] item
//! provenance location.

mod convert;
mod convert_kv;
mod convert_tables;
mod convert_visit;
mod decode;
mod decode_items;
mod locate;
mod types;
mod types_items;
mod validate;
mod validate_arenas;
mod wire;

use std::fmt;

use turbo_analysis::{Document, Error, Key, Layer, Provenance, Span, ViewId};
use turbo_analysis_layers::{Boilerplate, KeyValuePairs, LayoutBoxes, Structure, Tables};

pub use locate::{CellCoord, LocatedItem, MediaTimeRange, SeededItem};
pub use types::{
    Alignment, BaseTextItem, BoundingBox, ContentLayer, CoordOrigin, DocItemLabel, DocumentOrigin, FieldItem,
    FieldRegionItem, FormItem, GraphCell, GraphCellLabel, GraphData, GraphLink, GraphLinkLabel, GroupItem, GroupLabel,
    KeyValueItem, MediaRef, PageItem, ParseIdentity, PictureItem, ProvenanceItem, RawDocument, RawTableCell, Size,
    TableData, TableItem, TabularChartMeta, TextItemBase, TextVariant, TimeSpan, TrackItem, TrackSource,
};

/// Provenance annotator identifier recorded on every layer seeded from
/// `ai.pipestream.document.v1.Document`.
pub const SEED_ANNOTATOR: &str = "turbo:pipestream-seed";

/// Error returned when decoding or validating an `ai.pipestream.document.v1.Document`
/// payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipestreamError {
    /// Corrupt, truncated, or non-UTF-8 protobuf wire framing.
    Wire(String),
    /// Structural, coordinate, grid, or `$ref` defect naming `self_ref`.
    Invalid { self_ref: String, detail: String },
    /// Invariant failure while assembling or inserting a target analysis layer.
    Layer { layer: &'static str, detail: String },
}

impl fmt::Display for PipestreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(msg) => write!(f, "protobuf wire error: {msg}"),
            Self::Invalid { self_ref, detail } => write!(f, "{self_ref}: {detail}"),
            Self::Layer { layer, detail } => write!(f, "layer {layer}: {detail}"),
        }
    }
}

impl std::error::Error for PipestreamError {}

/// Retained source metadata and bidirectional `self_ref` locator for an ingested
/// `ai.pipestream.document.v1.Document`.
#[derive(Clone, Debug, PartialEq)]
pub struct PipestreamLocator {
    pub name: String,
    pub origin: Option<DocumentOrigin>,
    pub parse: Option<ParseIdentity>,
    pub source_title: Option<String>,
    pub source_language: Option<String>,
    pub text: String,
    pub items: Vec<SeededItem>,
}

impl PipestreamLocator {
    /// Maps a [`ViewId::SOURCE`] UTF-8 byte `span` back to every overlapping
    /// [`SeededItem`] in reading order, with exact UTF-8 byte, UTF-16 code-unit,
    /// and Unicode scalar offsets within each item's own text.
    pub fn locate(&self, span: Span) -> Vec<LocatedItem<'_>> {
        locate::locate_items(&self.text, &self.items, span)
    }

    /// Maps `span` in `view` back to [`ViewId::SOURCE`] via `doc.map_span` and
    /// locates all overlapping [`SeededItem`]s.
    pub fn locate_in_view(&self, doc: &Document, view: ViewId, span: Span) -> Result<Vec<LocatedItem<'_>>, Error> {
        locate::locate_in_view(doc, view, &self.text, &self.items, span)
    }

    /// Returns every [`SeededItem`] recorded for `self_ref` (including cells or
    /// fields enclosed by `self_ref`), in reading order.
    pub fn items_for_ref(&self, self_ref: &str) -> Vec<&SeededItem> {
        locate::items_for_ref(&self.items, self_ref)
    }
}

/// Decoded, validated, and laid-out `ai.pipestream.document.v1.Document` ready
/// to populate a [`Document`].
pub struct PipestreamSeed {
    pub name: String,
    pub origin: Option<DocumentOrigin>,
    pub parse: Option<ParseIdentity>,
    pub source_title: Option<String>,
    pub source_language: Option<String>,
    pub text: String,
    pub items: Vec<SeededItem>,
    pub structure: Structure,
    pub tables: Tables,
    pub layout_boxes: LayoutBoxes,
    pub key_value_pairs: KeyValuePairs,
    pub boilerplate: Boilerplate<Structure>,
}

impl PipestreamSeed {
    /// Maps a [`ViewId::SOURCE`] UTF-8 byte `span` back to every overlapping
    /// [`SeededItem`] in reading order.
    pub fn locate(&self, span: Span) -> Vec<LocatedItem<'_>> {
        locate::locate_items(&self.text, &self.items, span)
    }

    /// Maps `span` in `view` back to [`ViewId::SOURCE`] via `doc.map_span` and
    /// locates all overlapping [`SeededItem`]s.
    pub fn locate_in_view(&self, doc: &Document, view: ViewId, span: Span) -> Result<Vec<LocatedItem<'_>>, Error> {
        locate::locate_in_view(doc, view, &self.text, &self.items, span)
    }

    /// Returns every [`SeededItem`] recorded for `self_ref`, in reading order.
    pub fn items_for_ref(&self, self_ref: &str) -> Vec<&SeededItem> {
        locate::items_for_ref(&self.items, self_ref)
    }

    /// Moves all five seeded layers onto a fresh [`Document`] over `self.text`
    /// under [`SEED_ANNOTATOR`] provenance, returning `(doc, locator)`.
    pub fn into_document(self) -> Result<(Document, PipestreamLocator), PipestreamError> {
        let mut doc = Document::new(self.text.as_str());
        let add_err = |layer: &'static str, e: Error| PipestreamError::Layer { layer, detail: e.to_string() };
        doc.add(&Key::<Structure>::DEFAULT, self.structure, Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(Structure::ID, e))?;
        doc.add(&Key::<Tables>::DEFAULT, self.tables, Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(Tables::ID, e))?;
        doc.add(&Key::<LayoutBoxes>::DEFAULT, self.layout_boxes, Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(LayoutBoxes::ID, e))?;
        doc.add(&Key::<KeyValuePairs>::DEFAULT, self.key_value_pairs, Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(KeyValuePairs::ID, e))?;
        doc.add(&Key::<Boilerplate<Structure>>::DEFAULT, self.boilerplate, Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(Boilerplate::<Structure>::ID, e))?;
        let locator = PipestreamLocator {
            name: self.name,
            origin: self.origin,
            parse: self.parse,
            source_title: self.source_title,
            source_language: self.source_language,
            text: self.text,
            items: self.items,
        };
        Ok((doc, locator))
    }
}

/// Decodes raw `ai.pipestream.document.v1.Document` protobuf wire bytes without
/// running layout conversion.
pub fn decode_document(bytes: &[u8]) -> Result<RawDocument, PipestreamError> {
    decode::decode_raw_document(bytes)
}

/// Decodes, validates, and lays out `ai.pipestream.document.v1.Document` wire
/// bytes into a [`PipestreamSeed`].
pub fn ingest(bytes: &[u8]) -> Result<PipestreamSeed, PipestreamError> {
    let raw = decode::decode_raw_document(bytes)?;
    convert::convert_document(raw)
}

/// Decodes, validates, and seeds a [`Document`] with [`Structure`], [`Tables`],
/// [`LayoutBoxes`], [`KeyValuePairs`], and [`Boilerplate<Structure>`], returning
/// the seeded document alongside its [`PipestreamLocator`].
pub fn seed_document(bytes: &[u8]) -> Result<(Document, PipestreamLocator), PipestreamError> {
    ingest(bytes)?.into_document()
}
