//! Binary protobuf ingestion for `ai.pipestream.document.v1.Document` into
//! [`turbo_analysis::Document`] and typed `turbo-analysis-layers`
//! ([`Structure`], [`Tables`], [`LayoutBoxes`], [`SourceItems`],
//! [`KeyValuePairs`], and [`Boilerplate<Structure>`]), with bidirectional [`ViewId::SOURCE`] item
//! provenance location backed by [`OffsetTable`].

mod cell_page;
mod convert;
mod convert_graph;
mod convert_kv;
mod convert_plan;
mod convert_tables;
mod convert_visit;
mod decode;
mod decode_items;
mod locate;
mod prov;
mod types;
mod types_items;
mod validate;
mod validate_arenas;
mod validate_cells;
mod validate_tables;
mod wire;

use std::fmt;

use turbo_analysis::{Document, Error, Key, Layer, OffsetTable, Provenance, Span, ViewId, ViewTextDigest};
use turbo_analysis_layers::{Boilerplate, KeyValuePairs, LayoutBoxes, SourceItem, SourceItems, Structure, Tables};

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
    /// Structural, coordinate, grid, offset, or `$ref` defect naming `self_ref`.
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

/// Retained source metadata, precomputed [`OffsetTable`], and bidirectional
/// `self_ref` locator for an ingested `ai.pipestream.document.v1.Document`.
#[derive(Clone, Debug, PartialEq)]
pub struct PipestreamLocator {
    pub name: String,
    pub origin: Option<DocumentOrigin>,
    pub parse: Option<ParseIdentity>,
    pub source_title: Option<String>,
    pub source_language: Option<String>,
    pub text: String,
    pub items: Vec<SeededItem>,
    offsets: OffsetTable,
    text_digest: ViewTextDigest,
}

impl PipestreamLocator {
    /// Precomputed [`OffsetTable`] over `self.text`.
    pub fn offsets(&self) -> &OffsetTable {
        &self.offsets
    }

    /// Maps a validated [`ViewId::SOURCE`] UTF-8 byte `source` span back to every
    /// overlapping [`SeededItem`] in reading order, refusing inverted,
    /// out-of-bounds, or mid-codepoint spans without snapping.
    pub fn try_locate(&self, source: Span) -> Result<Vec<LocatedItem<'_>>, PipestreamError> {
        locate::try_locate_items(&self.text, &self.offsets, &self.items, source)
    }

    /// Maps a valid [`ViewId::SOURCE`] UTF-8 byte `span` back to every overlapping
    /// [`SeededItem`] in reading order, with exact UTF-8 byte, UTF-16 code-unit,
    /// and Unicode scalar offsets within each item's own text.
    ///
    /// # Panics
    ///
    /// Panics if `span` is inverted, exceeds `self.text.len()`, or splits a
    /// multi-byte UTF-8 scalar. Prefer [`Self::try_locate`] for untrusted offsets.
    pub fn locate(&self, span: Span) -> Vec<LocatedItem<'_>> {
        self.try_locate(span).unwrap_or_else(|e| panic!("invalid ViewId::SOURCE span {span:?}: {e}"))
    }

    /// Maps `span` in `view` (including [`ViewId::SOURCE`]) back to
    /// [`ViewId::SOURCE`] via `doc.map_span` and locates all overlapping
    /// [`SeededItem`]s.
    pub fn locate_in_view(&self, doc: &Document, view: ViewId, span: Span) -> Result<Vec<LocatedItem<'_>>, Error> {
        locate::locate_in_view(doc, view, &self.text, &self.offsets, self.text_digest, &self.items, span)
    }

    /// Converts item-local UTF-8 byte offsets `[byte_start, byte_end)` within
    /// `item` back into a [`ViewId::SOURCE`] [`Span`].
    pub fn item_bytes_to_source(
        &self,
        item: &SeededItem,
        byte_start: u32,
        byte_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_bytes_to_source(&self.text, item, byte_start, byte_end)
    }

    /// Converts item-local UTF-16 code-unit offsets `[utf16_start, utf16_end)`
    /// within `item` back into a [`ViewId::SOURCE`] [`Span`], refusing
    /// out-of-range or unpaired surrogate boundaries.
    pub fn item_utf16_to_source(
        &self,
        item: &SeededItem,
        utf16_start: u32,
        utf16_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_utf16_to_source(&self.text, &self.offsets, item, utf16_start, utf16_end)
    }

    /// Converts item-local Unicode scalar offsets `[char_start, char_end)`
    /// within `item` back into a [`ViewId::SOURCE`] [`Span`], refusing
    /// out-of-range offsets.
    pub fn item_chars_to_source(
        &self,
        item: &SeededItem,
        char_start: u32,
        char_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_chars_to_source(&self.text, &self.offsets, item, char_start, char_end)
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
    offsets: OffsetTable,
    text_digest: ViewTextDigest,
    pub items: Vec<SeededItem>,
    pub structure: Structure,
    pub tables: Tables,
    pub layout_boxes: LayoutBoxes,
    pub key_value_pairs: KeyValuePairs,
    pub boilerplate: Boilerplate<Structure>,
}

impl PipestreamSeed {
    /// Precomputed [`OffsetTable`] over `self.text`.
    pub fn offsets(&self) -> &OffsetTable {
        &self.offsets
    }

    /// Maps a validated [`ViewId::SOURCE`] UTF-8 byte `source` span back to every
    /// overlapping [`SeededItem`] in reading order, refusing invalid spans.
    pub fn try_locate(&self, source: Span) -> Result<Vec<LocatedItem<'_>>, PipestreamError> {
        locate::try_locate_items(&self.text, &self.offsets, &self.items, source)
    }

    /// Maps a valid [`ViewId::SOURCE`] UTF-8 byte `span` back to every overlapping
    /// [`SeededItem`] in reading order.
    ///
    /// # Panics
    ///
    /// Panics if `span` is inverted, exceeds `self.text.len()`, or splits a
    /// multi-byte UTF-8 scalar. Prefer [`Self::try_locate`] for untrusted offsets.
    pub fn locate(&self, span: Span) -> Vec<LocatedItem<'_>> {
        self.try_locate(span).unwrap_or_else(|e| panic!("invalid ViewId::SOURCE span {span:?}: {e}"))
    }

    /// Maps `span` in `view` (including [`ViewId::SOURCE`]) back to
    /// [`ViewId::SOURCE`] via `doc.map_span` and locates all overlapping [`SeededItem`]s.
    pub fn locate_in_view(&self, doc: &Document, view: ViewId, span: Span) -> Result<Vec<LocatedItem<'_>>, Error> {
        locate::locate_in_view(doc, view, &self.text, &self.offsets, self.text_digest, &self.items, span)
    }

    /// Converts item-local UTF-8 byte offsets `[byte_start, byte_end)` within
    /// `item` back into a [`ViewId::SOURCE`] [`Span`].
    pub fn item_bytes_to_source(
        &self,
        item: &SeededItem,
        byte_start: u32,
        byte_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_bytes_to_source(&self.text, item, byte_start, byte_end)
    }

    /// Converts item-local UTF-16 code-unit offsets `[utf16_start, utf16_end)`
    /// within `item` back into a [`ViewId::SOURCE`] [`Span`].
    pub fn item_utf16_to_source(
        &self,
        item: &SeededItem,
        utf16_start: u32,
        utf16_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_utf16_to_source(&self.text, &self.offsets, item, utf16_start, utf16_end)
    }

    /// Converts item-local Unicode scalar offsets `[char_start, char_end)`
    /// within `item` back into a [`ViewId::SOURCE`] [`Span`].
    pub fn item_chars_to_source(
        &self,
        item: &SeededItem,
        char_start: u32,
        char_end: u32,
    ) -> Result<Span, PipestreamError> {
        locate::item_chars_to_source(&self.text, &self.offsets, item, char_start, char_end)
    }

    /// Returns every [`SeededItem`] recorded for `self_ref`, in reading order.
    pub fn items_for_ref(&self, self_ref: &str) -> Vec<&SeededItem> {
        locate::items_for_ref(&self.items, self_ref)
    }

    /// Moves the seeded layers and [`SourceItems`] of `self.items` onto a fresh [`Document`] over `self.text`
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
        doc.add(&Key::<SourceItems>::DEFAULT, source_items(&self.items), Provenance::by(SEED_ANNOTATOR))
            .map_err(|e| add_err(SourceItems::ID, e))?;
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
            offsets: self.offsets,
            text_digest: self.text_digest,
        };
        Ok((doc, locator))
    }
}

/// `items` as the `turbo:source-items` layer: each item that holds text, under
/// the reference, container, label and furniture flag the source gave it.
fn source_items(items: &[SeededItem]) -> SourceItems {
    let mut out = SourceItems::new(ViewId::SOURCE);
    for item in items.iter().filter(|item| !item.span.is_empty()) {
        out.push(SourceItem {
            span: item.span,
            self_ref: &item.self_ref,
            container_ref: item.container_ref.as_deref(),
            label: item.label,
            furniture: item.furniture,
        });
    }
    out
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
/// [`LayoutBoxes`], [`SourceItems`], [`KeyValuePairs`], and [`Boilerplate<Structure>`], returning
/// the seeded document alongside its [`PipestreamLocator`].
pub fn seed_document(bytes: &[u8]) -> Result<(Document, PipestreamLocator), PipestreamError> {
    ingest(bytes)?.into_document()
}
