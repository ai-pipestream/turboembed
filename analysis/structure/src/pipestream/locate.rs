//! Bidirectional item provenance locator mapping `ViewId::SOURCE` (or any
//! normalized child `ViewId`) back to `ai.pipestream.document.v1` `self_ref`
//! items, table `(row, col)` cell coordinates, media `(start_time, end_time)`
//! cue ranges, and exact UTF-8 byte, UTF-16 code-unit, and Unicode code-point
//! offsets inside each item's text.

use turbo_analysis::{Document, Error, Span, ViewId};
use turbo_analysis_layers::PageBoundingBox;

/// Zero-based table grid coordinate and header attributes for a laid-out cell.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CellCoord {
    pub table_id: u32,
    pub row: u16,
    pub col: u16,
    pub row_span: u8,
    pub col_span: u8,
    pub column_header: bool,
    pub row_header: bool,
}

/// Media cue interval in seconds (`start_time <= end_time`).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaTimeRange {
    pub start_time: f64,
    pub end_time: f64,
    pub speaker: Option<String>,
}

/// One laid-out item or cell span in [`ViewId::SOURCE`].
#[derive(Clone, Debug, PartialEq)]
pub struct SeededItem {
    /// Canonical JSON-pointer identifier (`#/texts/0`, `#/tables/0`, ...).
    pub self_ref: String,
    /// Enclosing container `$ref` when `self_ref` names a finer cell/field child.
    pub container_ref: Option<String>,
    /// Item classification label (`title`, `section_header`, `table`, `picture`, `track`, ...).
    pub label: &'static str,
    /// Half-open UTF-8 byte span in [`ViewId::SOURCE`].
    pub span: Span,
    /// 1-indexed physical page number, when present.
    pub page: Option<u32>,
    /// Normalized top-left 2D bounding box on `page`, when present.
    pub bbox: Option<PageBoundingBox>,
    /// Optional zero-based `(row, col)` table cell coordinate.
    pub cell: Option<CellCoord>,
    /// Optional media cue time range in seconds.
    pub media_time: Option<MediaTimeRange>,
    /// True when the span originated from `#/furniture` or `CONTENT_LAYER_FURNITURE`.
    pub furniture: bool,
}

/// Overlap between a [`ViewId::SOURCE`] query [`Span`] and one [`SeededItem`].
#[derive(Clone, Debug, PartialEq)]
pub struct LocatedItem<'a> {
    pub item: &'a SeededItem,
    /// Covered sub-span in [`ViewId::SOURCE`] UTF-8 bytes.
    pub source_span: Span,
    /// Half-open `(start, end)` UTF-8 byte offsets within `item.span`.
    pub bytes: (u32, u32),
    /// Half-open `(start, end)` UTF-16 code-unit offsets within `item.span`.
    pub utf16: (u32, u32),
    /// Half-open `(start, end)` Unicode scalar offsets within `item.span`.
    pub chars: (u32, u32),
}

fn snap_down(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn snap_up(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Maps `source` (in [`ViewId::SOURCE`] UTF-8 bytes) to every overlapping
/// [`SeededItem`], in reading order, computing exact UTF-8, UTF-16, and
/// Unicode scalar offsets inside each item's own text. Separators between
/// items belong to no item.
pub(super) fn locate_items<'a>(text: &'a str, items: &'a [SeededItem], source: Span) -> Vec<LocatedItem<'a>> {
    if source.is_empty() {
        return Vec::new();
    }
    let lo = items.partition_point(|item| item.span.end <= source.start);
    let hi = lo + items[lo..].partition_point(|item| item.span.start < source.end);
    let mut out = Vec::with_capacity(hi - lo);
    for item in &items[lo..hi] {
        if item.span.is_empty() || item.span.end <= source.start || item.span.start >= source.end {
            continue;
        }
        let Some(own) = text.get(item.span.range()) else {
            continue;
        };
        let raw_a = (source.start.max(item.span.start) - item.span.start) as usize;
        let raw_b = (source.end.min(item.span.end) - item.span.start) as usize;
        let a = snap_down(own, raw_a);
        let b = snap_up(own, raw_b).max(a);
        let utf16_a = own[..a].encode_utf16().count() as u32;
        let utf16_b = utf16_a + own[a..b].encode_utf16().count() as u32;
        let chars_a = own[..a].chars().count() as u32;
        let chars_b = chars_a + own[a..b].chars().count() as u32;
        let source_span = Span::new(item.span.start + a as u32, item.span.start + b as u32);
        out.push(LocatedItem {
            item,
            source_span,
            bytes: (a as u32, b as u32),
            utf16: (utf16_a, utf16_b),
            chars: (chars_a, chars_b),
        });
    }
    out
}

/// Projects `span` from `view` back to [`ViewId::SOURCE`] via `doc.map_span`
/// and locates all overlapping [`SeededItem`]s.
pub(super) fn locate_in_view<'a>(
    doc: &Document,
    view: ViewId,
    text: &'a str,
    items: &'a [SeededItem],
    span: Span,
) -> Result<Vec<LocatedItem<'a>>, Error> {
    let source = if view == ViewId::SOURCE { span } else { doc.map_span(view, ViewId::SOURCE, span)? };
    Ok(locate_items(text, items, source))
}

/// Returns every laid-out [`SeededItem`] recorded for `self_ref`, in reading order.
pub(super) fn items_for_ref<'a>(items: &'a [SeededItem], self_ref: &str) -> Vec<&'a SeededItem> {
    items.iter().filter(|i| i.self_ref == self_ref || i.container_ref.as_deref() == Some(self_ref)).collect()
}
