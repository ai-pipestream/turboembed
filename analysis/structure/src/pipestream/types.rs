//! Wire-compatible data model for `ai.pipestream.document.v1.Document`.

use std::collections::BTreeMap;

use turbo_sha256::Sha256;

pub use super::types_items::*;

/// Upstream parse identity (`ai.pipestream.document.v1.ParseIdentity`, field 29).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParseIdentity {
    pub producer: String,
    pub options_digest: String,
    pub settings_digest: String,
    pub build: String,
}

impl ParseIdentity {
    /// Whether every field of `ParseIdentity` is empty.
    pub fn is_empty(&self) -> bool {
        self.producer.is_empty()
            && self.options_digest.is_empty()
            && self.settings_digest.is_empty()
            && self.build.is_empty()
    }

    /// Deterministic `InputBinding.parse_artifact_id` naming producer and build,
    /// or `None` when `self.is_empty()`.
    pub fn artifact_id(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let id = match (self.producer.is_empty(), self.build.is_empty()) {
            (false, false) => format!("{}@{}", self.producer, self.build),
            (false, true) => self.producer.clone(),
            (true, false) => format!("pipestream@{}", self.build),
            (true, true) => "pipestream".to_owned(),
        };
        Some(id)
    }

    /// Deterministic 64-character lowercase hex SHA-256 over canonical
    /// `ParseIdentity` fields, or `None` when `self.is_empty()`.
    pub fn digest_hex(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"ai.pipestream.document.v1.ParseIdentity\0");
        h.str(&self.producer).str(&self.options_digest).str(&self.settings_digest).str(&self.build);
        Some(h.finish().to_hex())
    }
}

/// Source file metadata (`ai.pipestream.document.v1.DocumentOrigin`, field 4).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocumentOrigin {
    pub mimetype: String,
    pub binary_hash: u64,
    pub filename: String,
    pub uri: Option<String>,
}

/// Semantic content layer (`ai.pipestream.document.v1.ContentLayer`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ContentLayer {
    #[default]
    Unspecified,
    Body,
    Furniture,
    Background,
    Invisible,
    Notes,
    Unknown(i32),
}

impl ContentLayer {
    pub(super) fn from_wire(v: i32) -> Self {
        match v {
            0 => Self::Unspecified,
            1 => Self::Body,
            2 => Self::Furniture,
            3 => Self::Background,
            4 => Self::Invisible,
            5 => Self::Notes,
            other => Self::Unknown(other),
        }
    }

    pub fn is_furniture(self) -> bool {
        matches!(self, Self::Furniture | Self::Background)
    }
}

/// Logical group classification (`ai.pipestream.document.v1.GroupLabel`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum GroupLabel {
    #[default]
    Unspecified,
    List,
    OrderedList,
    Chapter,
    Section,
    Sheet,
    Slide,
    FormArea,
    KeyValueArea,
    CommentSection,
    Inline,
    PictureArea,
    Unknown(i32),
}

impl GroupLabel {
    pub(super) fn from_wire(v: i32) -> Self {
        match v {
            0 => Self::Unspecified,
            1 => Self::List,
            2 => Self::OrderedList,
            3 => Self::Chapter,
            4 => Self::Section,
            5 => Self::Sheet,
            6 => Self::Slide,
            7 => Self::FormArea,
            8 => Self::KeyValueArea,
            9 => Self::CommentSection,
            10 => Self::Inline,
            11 => Self::PictureArea,
            other => Self::Unknown(other),
        }
    }
}

/// Semantic item label (`ai.pipestream.document.v1.DocItemLabel`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DocItemLabel {
    #[default]
    Unspecified,
    Caption,
    Chart,
    CheckboxSelected,
    CheckboxUnselected,
    Code,
    DocumentIndex,
    EmptyValue,
    Footnote,
    Form,
    Formula,
    GradingScale,
    HandwrittenText,
    KeyValueRegion,
    ListItem,
    PageFooter,
    PageHeader,
    Paragraph,
    Picture,
    Reference,
    SectionHeader,
    Table,
    Text,
    Title,
    FieldRegion,
    FieldHeading,
    FieldItem,
    FieldKey,
    FieldValue,
    FieldHint,
    Marker,
    Seal,
    Aside,
    Algorithm,
    Quote,
    Track,
    Unknown(i32),
}

impl DocItemLabel {
    pub(super) fn from_wire(v: i32) -> Self {
        match v {
            0 => Self::Unspecified,
            1 => Self::Caption,
            2 => Self::Chart,
            3 => Self::CheckboxSelected,
            4 => Self::CheckboxUnselected,
            5 => Self::Code,
            6 => Self::DocumentIndex,
            7 => Self::EmptyValue,
            8 => Self::Footnote,
            9 => Self::Form,
            10 => Self::Formula,
            11 => Self::GradingScale,
            12 => Self::HandwrittenText,
            13 => Self::KeyValueRegion,
            14 => Self::ListItem,
            15 => Self::PageFooter,
            16 => Self::PageHeader,
            17 => Self::Paragraph,
            18 => Self::Picture,
            19 => Self::Reference,
            20 => Self::SectionHeader,
            21 => Self::Table,
            22 => Self::Text,
            23 => Self::Title,
            24 => Self::FieldRegion,
            25 => Self::FieldHeading,
            26 => Self::FieldItem,
            27 => Self::FieldKey,
            28 => Self::FieldValue,
            29 => Self::FieldHint,
            30 => Self::Marker,
            31 => Self::Seal,
            32 => Self::Aside,
            33 => Self::Algorithm,
            34 => Self::Quote,
            35 => Self::Track,
            other => Self::Unknown(other),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::Caption => "caption",
            Self::Chart => "chart",
            Self::CheckboxSelected => "checkbox_selected",
            Self::CheckboxUnselected => "checkbox_unselected",
            Self::Code => "code",
            Self::DocumentIndex => "document_index",
            Self::EmptyValue => "empty_value",
            Self::Footnote => "footnote",
            Self::Form => "form",
            Self::Formula => "formula",
            Self::GradingScale => "grading_scale",
            Self::HandwrittenText => "handwritten_text",
            Self::KeyValueRegion => "key_value_region",
            Self::ListItem => "list_item",
            Self::PageFooter => "page_footer",
            Self::PageHeader => "page_header",
            Self::Paragraph => "paragraph",
            Self::Picture => "picture",
            Self::Reference => "reference",
            Self::SectionHeader => "section_header",
            Self::Table => "table",
            Self::Text => "text",
            Self::Title => "title",
            Self::FieldRegion => "field_region",
            Self::FieldHeading => "field_heading",
            Self::FieldItem => "field_item",
            Self::FieldKey => "field_key",
            Self::FieldValue => "field_value",
            Self::FieldHint => "field_hint",
            Self::Marker => "marker",
            Self::Seal => "seal",
            Self::Aside => "aside",
            Self::Algorithm => "algorithm",
            Self::Quote => "quote",
            Self::Track => "track",
            Self::Unknown(_) => "unknown",
        }
    }
}

/// Page coordinate system origin (`ai.pipestream.document.v1.CoordOrigin`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CoordOrigin {
    #[default]
    Unspecified,
    TopLeft,
    BottomLeft,
}

/// Horizontal cell alignment (`ai.pipestream.document.v1.Alignment`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum Alignment {
    #[default]
    Unspecified,
    Left,
    Center,
    Right,
    Justify,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoundingBox {
    pub l: f64,
    pub t: f64,
    pub r: f64,
    pub b: f64,
    pub coord_origin: CoordOrigin,
    pub coord_origin_raw: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimeSpan {
    pub start_ms: f64,
    pub end_ms: f64,
    pub track: Option<i32>,
    pub speaker: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackSource {
    pub start_time: Option<f64>,
    pub end_time: Option<f64>,
    pub identifier: Option<String>,
    pub voice: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProvenanceItem {
    pub page_no: i32,
    pub has_page_no: bool,
    pub bbox: Option<BoundingBox>,
    /// Half-open `[start, end)` Unicode code-point span within the item's text (`IntSpan`, field 3).
    pub charspan: Option<(i32, i32)>,
    pub time: Option<TimeSpan>,
    /// Unsupported non-page locator field name (`"byte_range"`, `"grid"`, or `"line_range"`), if decoded.
    pub unsupported_locator: Option<&'static str>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Size {
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PageItem {
    pub size: Option<Size>,
    pub page_no: i32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GroupItem {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub name: Option<String>,
    pub label: GroupLabel,
    pub track_sources: Vec<TrackSource>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextItemBase {
    pub self_ref: String,
    pub parent: Option<String>,
    pub children: Vec<String>,
    pub content_layer: ContentLayer,
    pub label: DocItemLabel,
    pub prov: Vec<ProvenanceItem>,
    pub orig: String,
    pub text: String,
    pub track_sources: Vec<TrackSource>,
    pub admonition_kind: Option<String>,
    pub admonition_kind_enum: i32,
    pub captions: Vec<String>,
    pub references: Vec<String>,
    pub footnotes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TextVariant {
    Title(TextItemBase),
    SectionHeader { base: TextItemBase, level: i32 },
    ListItem { base: TextItemBase, enumerated: bool, marker: Option<String> },
    Code { base: TextItemBase, language_raw: Option<String> },
    Formula(TextItemBase),
    Text(TextItemBase),
    FieldHeading { base: TextItemBase, level: i32 },
    FieldValue { base: TextItemBase, kind: String },
}

impl TextVariant {
    pub fn base(&self) -> &TextItemBase {
        match self {
            Self::Title(b) | Self::Formula(b) | Self::Text(b) => b,
            Self::SectionHeader { base, .. }
            | Self::ListItem { base, .. }
            | Self::Code { base, .. }
            | Self::FieldHeading { base, .. }
            | Self::FieldValue { base, .. } => base,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BaseTextItem {
    pub variant: Option<TextVariant>,
}

/// Decoded `ai.pipestream.document.v1.Document`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RawDocument {
    pub schema_name: Option<String>,
    pub version: Option<String>,
    pub name: String,
    pub origin: Option<DocumentOrigin>,
    pub body: Option<GroupItem>,
    pub furniture: Option<GroupItem>,
    pub groups: Vec<GroupItem>,
    pub texts: Vec<BaseTextItem>,
    pub pictures: Vec<PictureItem>,
    pub tables: Vec<TableItem>,
    pub key_value_items: Vec<KeyValueItem>,
    pub form_items: Vec<FormItem>,
    pub pages: BTreeMap<i32, PageItem>,
    pub field_regions: Vec<FieldRegionItem>,
    pub field_items: Vec<FieldItem>,
    pub source_title: Option<String>,
    pub source_language: Option<String>,
    pub parse: Option<ParseIdentity>,
    pub warnings_count: usize,
    pub tracks: Vec<TrackItem>,
}
