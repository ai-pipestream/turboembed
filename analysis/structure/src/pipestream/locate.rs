//! Bidirectional item provenance locator mapping `ViewId::SOURCE` (or any
//! normalized child `ViewId`) back to `ai.pipestream.document.v1` `self_ref`
//! items, table `(row, col)` cell coordinates, media `(start_time, end_time)`
//! cue ranges, and exact UTF-8 byte, UTF-16 code-unit, and Unicode code-point
//! offsets inside each item's text via a precomputed [`OffsetTable`].

use turbo_analysis::{
    CodePointOffset, Document, Error, Key, OffsetTable, Span, Utf16Offset, View, ViewId, ViewTextDigest,
};
use turbo_analysis_layers::PageBoundingBox;

use super::PipestreamError;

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
    /// Primary 1-indexed physical page number (`pages.first()`), when declared.
    pub page: Option<u32>,
    /// Distinct 1-indexed physical page numbers declared on this item's provenance, in reading order.
    pub pages: Vec<u32>,
    /// Primary normalized top-left 2D bounding box (union of boxes on the first boxed page).
    pub bbox: Option<PageBoundingBox>,
    /// All normalized top-left 2D bounding boxes declared on this item's provenance, in order.
    pub bboxes: Vec<PageBoundingBox>,
    /// Half-open `[start, end)` Unicode scalar charspans declared on this item's provenance, in order,
    /// counted in the item's own text (the text under `span`), ready for `item_chars_to_source`.
    pub charspans: Vec<(u32, u32)>,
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

fn check_table_sync(text: &str, offsets: &OffsetTable, self_ref: &str) -> Result<(), PipestreamError> {
    if offsets.len() as usize != text.len() {
        return Err(PipestreamError::Invalid {
            self_ref: self_ref.to_owned(),
            detail: format!(
                "source text length {} does not match precomputed OffsetTable length {}",
                text.len(),
                offsets.len()
            ),
        });
    }
    Ok(())
}

fn check_span_bounds(text: &str, span: Span) -> Result<(), String> {
    if span.start > span.end {
        return Err(format!("a span {}..{} ends before it starts", span.start, span.end));
    }
    let end = span.end as usize;
    if end > text.len() {
        return Err(format!("a span ends at {}, past {}", span.end, text.len()));
    }
    if !text.is_char_boundary(span.start as usize) || !text.is_char_boundary(end) {
        return Err(format!("a span {}..{} cuts a character", span.start, span.end));
    }
    Ok(())
}

/// Maps `source` (in [`ViewId::SOURCE`] UTF-8 bytes) to every overlapping
/// [`SeededItem`], in reading order, computing exact UTF-8, UTF-16, and
/// Unicode scalar offsets inside each item's own text through `offsets`.
/// Refuses inverted, out-of-bounds, or mid-codepoint spans without snapping.
pub(super) fn try_locate_items<'a>(
    text: &'a str,
    offsets: &OffsetTable,
    items: &'a [SeededItem],
    source: Span,
) -> Result<Vec<LocatedItem<'a>>, PipestreamError> {
    check_table_sync(text, offsets, "ViewId::SOURCE")?;
    check_span_bounds(text, source)
        .map_err(|detail| PipestreamError::Invalid { self_ref: "ViewId::SOURCE".to_owned(), detail })?;
    if source.is_empty() {
        return Ok(Vec::new());
    }
    let lo = items.partition_point(|item| item.span.end <= source.start);
    let hi = lo + items[lo..].partition_point(|item| item.span.start < source.end);
    let mut out = Vec::with_capacity(hi - lo);
    for item in &items[lo..hi] {
        if item.span.is_empty() || item.span.end <= source.start || item.span.start >= source.end {
            continue;
        }
        check_span_bounds(text, item.span)
            .map_err(|detail| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail })?;
        let src_a = source.start.max(item.span.start);
        let src_b = source.end.min(item.span.end);
        let a = src_a - item.span.start;
        let b = src_b - item.span.start;
        let base_u16 = offsets.to_utf16(text, item.span.start).0;
        let utf16_a = if a == 0 { 0 } else { offsets.to_utf16(text, src_a).0 - base_u16 };
        let utf16_b = if src_b == src_a { utf16_a } else { offsets.to_utf16(text, src_b).0 - base_u16 };
        let base_cp = offsets.to_code_point(text, item.span.start).0;
        let chars_a = if a == 0 { 0 } else { offsets.to_code_point(text, src_a).0 - base_cp };
        let chars_b = if src_b == src_a { chars_a } else { offsets.to_code_point(text, src_b).0 - base_cp };
        out.push(LocatedItem {
            item,
            source_span: Span::new(src_a, src_b),
            bytes: (a, b),
            utf16: (utf16_a, utf16_b),
            chars: (chars_a, chars_b),
        });
    }
    Ok(out)
}

/// Projects `span` from `view` (including [`ViewId::SOURCE`]) back to
/// [`ViewId::SOURCE`] via `doc.map_span` and locates all overlapping [`SeededItem`]s.
pub(super) fn locate_in_view<'a>(
    doc: &Document,
    view: ViewId,
    text: &'a str,
    offsets: &OffsetTable,
    text_digest: ViewTextDigest,
    items: &'a [SeededItem],
    span: Span,
) -> Result<Vec<LocatedItem<'a>>, Error> {
    let source = doc.map_span(view, ViewId::SOURCE, span)?;
    let layer = Key::<View>::DEFAULT.id();
    let same_source =
        doc.source().len() == text.len() && doc.get::<View>().is_some_and(|v| v.text_digest() == text_digest);
    if !same_source {
        return Err(Error::Bounds {
            layer,
            view: ViewId::SOURCE,
            detail: "document source view does not match PipestreamLocator text".to_owned(),
        });
    }
    try_locate_items(text, offsets, items, source).map_err(|e| Error::Bounds {
        layer,
        view: ViewId::SOURCE,
        detail: e.to_string(),
    })
}

/// Converts item-local UTF-8 byte offsets `[byte_start, byte_end)` within
/// `item.span` back into a [`ViewId::SOURCE`] [`Span`], refusing inverted,
/// out-of-range, or mid-codepoint offsets.
pub(super) fn item_bytes_to_source(
    text: &str,
    item: &SeededItem,
    byte_start: u32,
    byte_end: u32,
) -> Result<Span, PipestreamError> {
    check_span_bounds(text, item.span)
        .map_err(|detail| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail })?;
    if byte_start > byte_end {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!("item byte span {byte_start}..{byte_end} ends before it starts"),
        });
    }
    let item_len = item.span.len();
    if byte_end > item_len {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!("item byte span {byte_start}..{byte_end} exceeds item byte length {item_len}"),
        });
    }
    let src = Span::new(item.span.start + byte_start, item.span.start + byte_end);
    check_span_bounds(text, src)
        .map_err(|detail| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail })?;
    Ok(src)
}

/// Converts item-local UTF-16 code-unit offsets `[utf16_start, utf16_end)`
/// within `item.span` back into a [`ViewId::SOURCE`] [`Span`] via `offsets`,
/// refusing inverted, out-of-range, or unpaired UTF-16 surrogate offsets.
pub(super) fn item_utf16_to_source(
    text: &str,
    offsets: &OffsetTable,
    item: &SeededItem,
    utf16_start: u32,
    utf16_end: u32,
) -> Result<Span, PipestreamError> {
    check_table_sync(text, offsets, &item.self_ref)?;
    check_span_bounds(text, item.span)
        .map_err(|detail| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail })?;
    if utf16_start > utf16_end {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!("item UTF-16 span {utf16_start}..{utf16_end} ends before it starts"),
        });
    }
    let base_u16 = offsets.to_utf16(text, item.span.start).0;
    let end_u16 = offsets.to_utf16(text, item.span.end).0;
    let item_u16_len = end_u16 - base_u16;
    if utf16_end > item_u16_len {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!("item UTF-16 span {utf16_start}..{utf16_end} exceeds item UTF-16 length {item_u16_len}"),
        });
    }
    let src_start = offsets
        .from_utf16(text, Utf16Offset(base_u16 + utf16_start))
        .map_err(|e| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail: e.to_string() })?;
    let src_end = if utf16_end == utf16_start {
        src_start
    } else {
        offsets
            .from_utf16(text, Utf16Offset(base_u16 + utf16_end))
            .map_err(|e| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail: e.to_string() })?
    };
    Ok(Span::new(src_start, src_end))
}

/// Converts item-local Unicode scalar offsets `[char_start, char_end)` within
/// `item.span` back into a [`ViewId::SOURCE`] [`Span`] via `offsets`, refusing
/// inverted or out-of-range offsets.
pub(super) fn item_chars_to_source(
    text: &str,
    offsets: &OffsetTable,
    item: &SeededItem,
    char_start: u32,
    char_end: u32,
) -> Result<Span, PipestreamError> {
    check_table_sync(text, offsets, &item.self_ref)?;
    check_span_bounds(text, item.span)
        .map_err(|detail| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail })?;
    if char_start > char_end {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!("item code-point span {char_start}..{char_end} ends before it starts"),
        });
    }
    let base_cp = offsets.to_code_point(text, item.span.start).0;
    let end_cp = offsets.to_code_point(text, item.span.end).0;
    let item_cp_len = end_cp - base_cp;
    if char_end > item_cp_len {
        return Err(PipestreamError::Invalid {
            self_ref: item.self_ref.clone(),
            detail: format!(
                "item code-point span {char_start}..{char_end} exceeds item code-point length {item_cp_len}"
            ),
        });
    }
    let src_start = offsets
        .from_code_point(text, CodePointOffset(base_cp + char_start))
        .map_err(|e| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail: e.to_string() })?;
    let src_end = if char_end == char_start {
        src_start
    } else {
        offsets
            .from_code_point(text, CodePointOffset(base_cp + char_end))
            .map_err(|e| PipestreamError::Invalid { self_ref: item.self_ref.clone(), detail: e.to_string() })?
    };
    Ok(Span::new(src_start, src_end))
}

/// Returns every laid-out [`SeededItem`] recorded for `self_ref`, in reading order.
pub(super) fn items_for_ref<'a>(items: &'a [SeededItem], self_ref: &str) -> Vec<&'a SeededItem> {
    items.iter().filter(|i| i.self_ref == self_ref || i.container_ref.as_deref() == Some(self_ref)).collect()
}
