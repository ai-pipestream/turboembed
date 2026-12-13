//! Upfront pointer, coordinate, table, graph, and provenance validators for
//! `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeMap, BTreeSet};

use super::PipestreamError;
use super::types::{
    BoundingBox, CoordOrigin, GraphData, MediaRef, PageItem, ProvenanceItem, RawDocument, TableData, TrackSource,
};

/// Resolved target of a local JSON-pointer `$ref` inside a [`RawDocument`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum RefTarget {
    Body,
    Furniture,
    Group(usize),
    Text(usize),
    Picture(usize),
    Table(usize),
    KeyValue(usize),
    Form(usize),
    FieldRegion(usize),
    FieldItem(usize),
    Track(usize),
}

/// Pre-validated reference classification sets computed before layout conversion.
#[derive(Default)]
pub(super) struct ValidationIndex {
    pub(super) caption_targets: BTreeSet<RefTarget>,
    pub(super) footnote_targets: BTreeSet<RefTarget>,
    pub(super) parented_targets: BTreeSet<RefTarget>,
    pub(super) duplicate_parents: Vec<(String, String)>,
}

pub(super) fn bad(self_ref: &str, detail: impl Into<String>) -> PipestreamError {
    PipestreamError::Invalid { self_ref: self_ref.to_owned(), detail: detail.into() }
}

fn parse_canonical_index(s: &str) -> Option<usize> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return None;
    }
    s.parse::<usize>().ok()
}

/// Resolves a `$ref` string against `doc`, refusing malformed or out-of-bounds pointers.
pub(super) fn resolve_ref(doc: &RawDocument, owner_ref: &str, raw: &str) -> Result<RefTarget, PipestreamError> {
    if raw == "#/body" {
        return doc.body.as_ref().map(|_| RefTarget::Body).ok_or_else(|| bad(owner_ref, "#/body: body root is absent"));
    }
    if raw == "#/furniture" {
        return doc
            .furniture
            .as_ref()
            .map(|_| RefTarget::Furniture)
            .ok_or_else(|| bad(owner_ref, "#/furniture: furniture root is absent"));
    }
    let Some(rest) = raw.strip_prefix("#/") else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': expected '#/...' JSON pointer")));
    };
    let Some((arena, idx_str)) = rest.split_once('/') else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': missing arena index")));
    };
    let Some(idx) = parse_canonical_index(idx_str) else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': invalid index '{idx_str}'")));
    };
    let (len, target) = match arena {
        "groups" => (doc.groups.len(), RefTarget::Group(idx)),
        "texts" => (doc.texts.len(), RefTarget::Text(idx)),
        "pictures" => (doc.pictures.len(), RefTarget::Picture(idx)),
        "tables" => (doc.tables.len(), RefTarget::Table(idx)),
        "key_value_items" => (doc.key_value_items.len(), RefTarget::KeyValue(idx)),
        "form_items" => (doc.form_items.len(), RefTarget::Form(idx)),
        "field_regions" => (doc.field_regions.len(), RefTarget::FieldRegion(idx)),
        "field_items" => (doc.field_items.len(), RefTarget::FieldItem(idx)),
        "tracks" => (doc.tracks.len(), RefTarget::Track(idx)),
        _ => return Err(bad(owner_ref, format!("unknown $ref arena '{arena}' in '{raw}'"))),
    };
    if idx >= len {
        return Err(bad(owner_ref, format!("$ref '{raw}' index {idx} out of range (len {len})")));
    }
    Ok(target)
}

pub(super) fn resolve_item_ref(doc: &RawDocument, owner_ref: &str, raw: &str) -> Result<RefTarget, PipestreamError> {
    let target = resolve_ref(doc, owner_ref, raw)?;
    if matches!(target, RefTarget::Body | RefTarget::Furniture) {
        return Err(bad(owner_ref, format!("$ref '{raw}' cannot point to a root container")));
    }
    Ok(target)
}

pub(super) fn check_f32_finite(self_ref: &str, what: &str, v: f64) -> Result<(), PipestreamError> {
    if !v.is_finite() || !(v as f32).is_finite() {
        return Err(bad(self_ref, format!("{what} coordinate {v} is not finite")));
    }
    Ok(())
}

pub(super) fn validate_bbox(
    pages: &BTreeMap<i32, PageItem>,
    self_ref: &str,
    page_no: Option<i32>,
    bbox: &BoundingBox,
) -> Result<(), PipestreamError> {
    for (name, v) in [("bbox.l", bbox.l), ("bbox.t", bbox.t), ("bbox.r", bbox.r), ("bbox.b", bbox.b)] {
        check_f32_finite(self_ref, name, v)?;
    }
    let bottom_left = bbox.coord_origin == CoordOrigin::BottomLeft
        || bbox.coord_origin_raw.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("BOTTOMLEFT"));
    if bottom_left
        && let Some(pno) = page_no
        && let Some(h) = pages.get(&pno).and_then(|p| p.size.as_ref()).map(|s| s.height)
    {
        check_f32_finite(self_ref, "page-adjusted bbox.t", h - bbox.t)?;
        check_f32_finite(self_ref, "page-adjusted bbox.b", h - bbox.b)?;
    }
    Ok(())
}

pub(super) fn validate_prov(
    pages: &BTreeMap<i32, PageItem>,
    self_ref: &str,
    prov: &[ProvenanceItem],
) -> Result<(), PipestreamError> {
    for p in prov {
        if p.has_page_no && p.page_no < 1 {
            return Err(bad(self_ref, format!("provenance page_no {} must be >= 1", p.page_no)));
        }
        if p.bbox.is_some() && (!p.has_page_no || p.page_no < 1) {
            return Err(bad(self_ref, format!("provenance bbox requires page_no >= 1 (got {})", p.page_no)));
        }
        if !p.has_page_no && !p.has_non_page_locator {
            return Err(bad(self_ref, "provenance entry has page_no <= 0 and no non-page locator"));
        }
        if let Some(b) = &p.bbox {
            validate_bbox(pages, self_ref, Some(p.page_no), b)?;
        }
        if let Some(t) = &p.time {
            if !t.start_ms.is_finite() || !t.end_ms.is_finite() {
                return Err(bad(self_ref, "provenance time span has non-finite start_ms or end_ms"));
            }
            if t.end_ms < t.start_ms {
                return Err(bad(
                    self_ref,
                    format!("provenance time span is inverted: end_ms {} < start_ms {}", t.end_ms, t.start_ms),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_track_sources(self_ref: &str, sources: &[TrackSource]) -> Result<(), PipestreamError> {
    for ts in sources {
        match (ts.start_time, ts.end_time) {
            (Some(s), Some(e)) => {
                if !s.is_finite() || !e.is_finite() {
                    return Err(bad(self_ref, "TrackSource has non-finite start_time or end_time"));
                }
                if e < s {
                    return Err(bad(self_ref, format!("TrackSource is inverted: end_time {e} < start_time {s}")));
                }
            }
            (None, None) => {}
            _ => return Err(bad(self_ref, "TrackSource must set both start_time and end_time or neither")),
        }
    }
    Ok(())
}

pub(super) fn validate_table_data(doc: &RawDocument, self_ref: &str, data: &TableData) -> Result<(), PipestreamError> {
    if data.num_rows < 0 || data.num_cols < 0 {
        return Err(bad(self_ref, format!("negative table dimensions ({}, {})", data.num_rows, data.num_cols)));
    }
    if (data.num_rows == 0) != (data.num_cols == 0) {
        return Err(bad(self_ref, format!("degenerate table dimensions ({}, {})", data.num_rows, data.num_cols)));
    }
    if data.num_rows == 0 {
        if !data.table_cells.is_empty() || data.grid.iter().any(|r| !r.is_empty()) {
            return Err(bad(self_ref, "table has cells with zero num_rows/num_cols"));
        }
        return Ok(());
    }
    if u16::try_from(data.num_rows).is_err() || u16::try_from(data.num_cols).is_err() {
        return Err(bad(self_ref, format!("table dimensions ({}, {}) exceed u16 range", data.num_rows, data.num_cols)));
    }
    let slots = (data.num_rows as usize).saturating_mul(data.num_cols as usize);
    if slots > 1_000_000 {
        return Err(bad(self_ref, format!("table grid size {slots} exceeds 1,000,000 cell limit")));
    }
    validate_prov(&doc.pages, self_ref, &data.row_prov)?;
    if !data.grid.is_empty() && data.grid.len() != data.num_rows as usize {
        return Err(bad(
            self_ref,
            format!("table grid has {} rows, expected num_rows {}", data.grid.len(), data.num_rows),
        ));
    }
    for cell in &data.unplaced_cells {
        if let Some(b) = &cell.bbox {
            validate_bbox(&doc.pages, self_ref, None, b)?;
        }
        if let Some(r) = cell.ref_item.as_deref().filter(|s| !s.is_empty()) {
            let _ = resolve_item_ref(doc, self_ref, r)?;
        }
    }
    let _ = super::convert_tables::resolve_table_cells(doc, self_ref, data)?;
    Ok(())
}

pub(super) fn validate_graph(doc: &RawDocument, self_ref: &str, graph: &GraphData) -> Result<(), PipestreamError> {
    let mut ids = BTreeSet::new();
    for cell in &graph.cells {
        if !ids.insert(cell.cell_id) {
            return Err(bad(self_ref, format!("duplicate GraphCell cell_id {}", cell.cell_id)));
        }
        if let Some(p) = &cell.prov {
            validate_prov(&doc.pages, self_ref, std::slice::from_ref(p))?;
        }
        if let Some(r) = cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
            let _ = resolve_item_ref(doc, self_ref, r)?;
        }
    }
    for link in &graph.links {
        if !ids.contains(&link.source_cell_id) || !ids.contains(&link.target_cell_id) {
            return Err(bad(
                self_ref,
                format!("GraphLink ({} -> {}) references unknown cell_id", link.source_cell_id, link.target_cell_id),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_media_ref(self_ref: &str, media: &MediaRef, is_video: bool) -> Result<(), PipestreamError> {
    let valid_mime = if is_video { (9..=18).contains(&media.mimetype) } else { (1..=8).contains(&media.mimetype) };
    if !valid_mime {
        return Err(bad(self_ref, format!("invalid media mimetype {} (video={is_video})", media.mimetype)));
    }
    let loc = media.url.as_deref().or(media.file_path.as_deref()).unwrap_or("");
    if loc.trim().is_empty() {
        return Err(bad(self_ref, "MediaRef requires a non-empty url or file_path"));
    }
    if loc.trim_start().to_ascii_lowercase().starts_with("data:") {
        return Err(bad(self_ref, "MediaRef forbids inline data: URIs"));
    }
    Ok(())
}
