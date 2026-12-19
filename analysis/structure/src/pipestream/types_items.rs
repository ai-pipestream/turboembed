//! Structured non-text item models for `ai.pipestream.document.v1.Document`:
//! tables, pictures, key/value & form graphs, form fields, and media tracks.

use super::types::{Alignment, BoundingBox, ContentLayer, DocItemLabel, ProvenanceItem, TrackSource};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RawTableCell {
    pub bbox: Option<BoundingBox>,
    pub row_span: i32,
    pub col_span: i32,
    pub has_row_span: bool,
    pub has_col_span: bool,
    pub start_row_offset_idx: i32,
    pub end_row_offset_idx: i32,
    pub has_end_row: bool,
    pub start_col_offset_idx: i32,
    pub end_col_offset_idx: i32,
    pub has_end_col: bool,
    pub text: String,
    pub column_header: bool,
    pub row_header: bool,
    pub ref_item: Option<String>,
    pub align: Alignment,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TableData {
    pub table_cells: Vec<RawTableCell>,
    pub num_rows: i32,
    pub num_cols: i32,
    pub grid: Vec<Vec<RawTableCell>>,
    pub column_aligns: Vec<Alignment>,
    pub row_prov: Vec<ProvenanceItem>,
    pub unplaced_cells: Vec<RawTableCell>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TableItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub captions: Vec<String>,
    pub references: Vec<String>,
    pub footnotes: Vec<String>,
    pub data: Option<TableData>,
    pub track_sources: Vec<TrackSource>,
    pub description: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TabularChartMeta {
    pub title: Option<String>,
    pub chart_data: Option<TableData>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PictureItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub captions: Vec<String>,
    pub references: Vec<String>,
    pub footnotes: Vec<String>,
    pub track_sources: Vec<TrackSource>,
    pub description: Option<String>,
    pub alt_text: Option<String>,
    pub accessibility_title: Option<String>,
    pub code_text: Option<String>,
    pub tabular_chart: Option<TabularChartMeta>,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum GraphCellLabel {
    #[default]
    Unspecified,
    Key,
    Value,
    Checkbox,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum GraphLinkLabel {
    #[default]
    Unspecified,
    ToValue,
    ToKey,
    ToParent,
    ToChild,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphCell {
    pub label: GraphCellLabel,
    pub cell_id: i32,
    pub text: String,
    pub orig: String,
    pub prov: Option<ProvenanceItem>,
    pub item_ref: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphLink {
    pub label: GraphLinkLabel,
    pub source_cell_id: i32,
    pub target_cell_id: i32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphData {
    pub cells: Vec<GraphCell>,
    pub links: Vec<GraphLink>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeyValueItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub captions: Vec<String>,
    pub references: Vec<String>,
    pub footnotes: Vec<String>,
    pub graph: Option<GraphData>,
    pub track_sources: Vec<TrackSource>,
}

pub type FormItem = KeyValueItem;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FieldRegionItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub track_sources: Vec<TrackSource>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FieldItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub track_sources: Vec<TrackSource>,
    pub field_name: Option<String>,
    pub options: Vec<String>,
    pub selected_index: Option<i32>,
    pub value: Option<String>,
    pub default_value: Option<String>,
    pub description: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MediaRef {
    pub mimetype: i32,
    pub url: Option<String>,
    pub file_path: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub captions: Vec<String>,
    pub references: Vec<String>,
    pub footnotes: Vec<String>,
    pub track_sources: Vec<TrackSource>,
    pub description: Option<String>,
    pub audio: Option<MediaRef>,
    pub video: Option<MediaRef>,
}
