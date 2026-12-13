//! Upfront pointer, coordinate, graph, media, and provenance validators for
//! `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::types::{BoundingBox, CoordOrigin, GraphData, MediaRef, PageItem, ProvenanceItem, RawDocument, TrackSource};
use super::validate_tables::ResolvedTable;

/// Maximum grid slots (`num_rows * num_cols`) allowed in a single table.
pub(super) const MAX_TABLE_CELLS: usize = 1_000_000;

/// Maximum total grid slots (`sum(num_rows * num_cols)`) across every declared
/// table and picture tabular chart in a single document.
pub(super) const MAX_DOCUMENT_TABLE_CELLS: usize = 2_000_000;

/// Maximum total synthesized uncovered `1x1` sparse cells across all tables in
/// a single document.
pub(super) const MAX_SYNTHETIC_TABLE_CELLS: usize = 250_000;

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

/// Pre-validated reference classification sets and single-pass resolved tables
/// computed before layout conversion.
#[derive(Default)]
pub(super) struct ValidationIndex {
    pub(super) caption_targets: BTreeSet<RefTarget>,
    pub(super) footnote_targets: BTreeSet<RefTarget>,
    pub(super) parented_targets: BTreeSet<RefTarget>,
    pub(super) claimed_cell_targets: HashSet<RefTarget>,
    pub(super) duplicate_parents: Vec<(String, String)>,
    pub(super) resolved_tables: BTreeMap<RefTarget, ResolvedTable>,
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

pub(super) fn children_of(doc: &RawDocument, t: RefTarget) -> &[String] {
    match t {
        RefTarget::Body => doc.body.as_ref().map_or(&[], |g| &g.children),
        RefTarget::Furniture => doc.furniture.as_ref().map_or(&[], |g| &g.children),
        RefTarget::Group(i) => &doc.groups[i].children,
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().map_or(&[], |v| &v.base().children),
        RefTarget::Picture(i) => &doc.pictures[i].children,
        RefTarget::Table(i) => &doc.tables[i].children,
        RefTarget::KeyValue(i) => &doc.key_value_items[i].children,
        RefTarget::Form(i) => &doc.form_items[i].children,
        RefTarget::FieldRegion(i) => &doc.field_regions[i].children,
        RefTarget::FieldItem(i) => &doc.field_items[i].children,
        RefTarget::Track(i) => &doc.tracks[i].children,
    }
}

pub(super) fn parent_of(doc: &RawDocument, t: RefTarget) -> Option<&str> {
    match t {
        RefTarget::Body => doc.body.as_ref().and_then(|g| g.parent.as_deref()),
        RefTarget::Furniture => doc.furniture.as_ref().and_then(|g| g.parent.as_deref()),
        RefTarget::Group(i) => doc.groups[i].parent.as_deref(),
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().and_then(|v| v.base().parent.as_deref()),
        RefTarget::Picture(i) => doc.pictures[i].parent.as_deref(),
        RefTarget::Table(i) => doc.tables[i].parent.as_deref(),
        RefTarget::KeyValue(i) => doc.key_value_items[i].parent.as_deref(),
        RefTarget::Form(i) => doc.form_items[i].parent.as_deref(),
        RefTarget::FieldRegion(i) => doc.field_regions[i].parent.as_deref(),
        RefTarget::FieldItem(i) => doc.field_items[i].parent.as_deref(),
        RefTarget::Track(i) => doc.tracks[i].parent.as_deref(),
    }
}

pub(super) fn ref_name(doc: &RawDocument, t: RefTarget) -> &str {
    match t {
        RefTarget::Body => "#/body",
        RefTarget::Furniture => "#/furniture",
        RefTarget::Group(i) => &doc.groups[i].self_ref,
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().map_or("#/texts/?", |v| &v.base().self_ref),
        RefTarget::Picture(i) => &doc.pictures[i].self_ref,
        RefTarget::Table(i) => &doc.tables[i].self_ref,
        RefTarget::KeyValue(i) => &doc.key_value_items[i].self_ref,
        RefTarget::Form(i) => &doc.form_items[i].self_ref,
        RefTarget::FieldRegion(i) => &doc.field_regions[i].self_ref,
        RefTarget::FieldItem(i) => &doc.field_items[i].self_ref,
        RefTarget::Track(i) => &doc.tracks[i].self_ref,
    }
}

pub(super) fn all_arena_targets(doc: &RawDocument) -> impl Iterator<Item = RefTarget> {
    (0..doc.groups.len())
        .map(RefTarget::Group)
        .chain((0..doc.texts.len()).map(RefTarget::Text))
        .chain((0..doc.pictures.len()).map(RefTarget::Picture))
        .chain((0..doc.tables.len()).map(RefTarget::Table))
        .chain((0..doc.key_value_items.len()).map(RefTarget::KeyValue))
        .chain((0..doc.form_items.len()).map(RefTarget::Form))
        .chain((0..doc.field_regions.len()).map(RefTarget::FieldRegion))
        .chain((0..doc.field_items.len()).map(RefTarget::FieldItem))
        .chain((0..doc.tracks.len()).map(RefTarget::Track))
}

pub(super) fn is_bottom_left(bbox: &BoundingBox) -> bool {
    bbox.coord_origin == CoordOrigin::BottomLeft
        || (bbox.coord_origin != CoordOrigin::TopLeft
            && bbox.coord_origin_raw.as_deref().is_some_and(|s| {
                s.eq_ignore_ascii_case("BOTTOMLEFT") || s.eq_ignore_ascii_case("COORD_ORIGIN_BOTTOMLEFT")
            }))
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
    if bbox.l > bbox.r {
        return Err(bad(self_ref, format!("inverted bbox horizontal bounds: l ({}) > r ({})", bbox.l, bbox.r)));
    }
    if is_bottom_left(bbox) {
        if bbox.b > bbox.t {
            return Err(bad(
                self_ref,
                format!("inverted bottom-left bbox vertical bounds: b ({}) > t ({})", bbox.b, bbox.t),
            ));
        }
        let Some(pno) = page_no.filter(|&p| p >= 1) else {
            return Err(bad(
                self_ref,
                "bottom-left bbox requires page_no >= 1 with positive pages[page_no].size.height",
            ));
        };
        let Some(h) =
            pages.get(&pno).and_then(|p| p.size.as_ref()).map(|s| s.height).filter(|&h| h.is_finite() && h > 0.0)
        else {
            return Err(bad(
                self_ref,
                format!("bottom-left bbox on page_no {pno} requires pages[{pno}].size.height > 0"),
            ));
        };
        check_f32_finite(self_ref, "page-adjusted bbox.t", h - bbox.t)?;
        check_f32_finite(self_ref, "page-adjusted bbox.b", h - bbox.b)?;
    } else if bbox.t > bbox.b {
        return Err(bad(self_ref, format!("inverted top-left bbox vertical bounds: t ({}) > b ({})", bbox.t, bbox.b)));
    }
    Ok(())
}

pub(super) fn validate_prov(
    pages: &BTreeMap<i32, PageItem>,
    self_ref: &str,
    prov: &[ProvenanceItem],
    text_char_len: Option<usize>,
) -> Result<(), PipestreamError> {
    for p in prov {
        if p.page_no < 0 {
            return Err(bad(self_ref, format!("provenance page_no {} must be >= 1", p.page_no)));
        }
        let has_valid_page = p.has_page_no && p.page_no >= 1;
        if p.bbox.is_some() && !has_valid_page {
            return Err(bad(self_ref, format!("provenance bbox requires page_no >= 1 (got {})", p.page_no)));
        }
        if let Some((start, end)) = p.charspan {
            if start < 0 || end < start {
                return Err(bad(self_ref, format!("invalid provenance charspan [{start}, {end})")));
            }
            if let Some(max_chars) = text_char_len
                && (end as usize) > max_chars
            {
                return Err(bad(
                    self_ref,
                    format!("provenance charspan [{start}, {end}) exceeds item text length {max_chars}"),
                ));
            }
        }
        if !has_valid_page && !p.has_non_page_locator && p.charspan.is_none() {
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

struct CellClaim<'a> {
    field_name: &'static str,
    root_ref: &'a str,
    claimed: &'a mut HashSet<RefTarget>,
}

fn collect_cell_subtree_parts(
    doc: &RawDocument,
    owner_ref: &str,
    raw_ref: &str,
    target: RefTarget,
    active: &mut BTreeSet<RefTarget>,
    claim: &mut Option<CellClaim<'_>>,
    parts: &mut Vec<String>,
) -> Result<(), PipestreamError> {
    if !active.insert(target) {
        return Err(bad(raw_ref, format!("cycle detected in cell target '{raw_ref}' referenced by '{owner_ref}'")));
    }
    if active.len() > 128 {
        active.remove(&target);
        return Err(bad(raw_ref, "cell target group nesting exceeds maximum depth 128"));
    }
    if let Some(cl) = claim.as_mut()
        && !cl.claimed.insert(target)
    {
        active.remove(&target);
        let detail = if raw_ref == cl.root_ref {
            format!("duplicate {} '{}'", cl.field_name, cl.root_ref)
        } else {
            format!("duplicate {} '{}' (target '{}' already claimed)", cl.field_name, cl.root_ref, raw_ref)
        };
        return Err(bad(owner_ref, detail));
    }
    let res = match target {
        RefTarget::Text(i) => {
            let Some(v) = &doc.texts[i].variant else {
                active.remove(&target);
                return Err(bad(raw_ref, "BaseTextItem has no active item oneof variant"));
            };
            let base = v.base();
            let s = trim_ws(if !base.text.is_empty() { &base.text } else { &base.orig });
            if !s.is_empty() {
                parts.push(s.to_owned());
            }
            for c in &base.children {
                let ct = resolve_item_ref(doc, &base.self_ref, c)?;
                collect_cell_subtree_parts(doc, owner_ref, c, ct, active, claim, parts)?;
            }
            Ok(())
        }
        RefTarget::Group(i) => {
            let g = &doc.groups[i];
            for c in &g.children {
                let ct = resolve_item_ref(doc, &g.self_ref, c)?;
                collect_cell_subtree_parts(doc, owner_ref, c, ct, active, claim, parts)?;
            }
            Ok(())
        }
        _ => Err(bad(raw_ref, format!("unsupported non-text/non-group cell target '{raw_ref}' in '{owner_ref}'"))),
    };
    active.remove(&target);
    res
}

fn collect_cell_target_inner(
    doc: &RawDocument,
    owner_ref: &str,
    owner_target: RefTarget,
    raw_ref: &str,
    mut claim: Option<CellClaim<'_>>,
) -> Result<(RefTarget, String), PipestreamError> {
    let target = resolve_item_ref(doc, owner_ref, raw_ref)?;
    if let Some(p) = parent_of(doc, target).filter(|s| !s.is_empty()) {
        let pt = resolve_ref(doc, raw_ref, p)?;
        if pt != owner_target {
            return Err(bad(raw_ref, format!("cell target '{raw_ref}' declares parent '{p}', expected '{owner_ref}'")));
        }
    }
    let mut active = BTreeSet::new();
    let mut parts = Vec::new();
    collect_cell_subtree_parts(doc, owner_ref, raw_ref, target, &mut active, &mut claim, &mut parts)?;
    Ok((target, parts.join(" ")))
}

/// Validates and recursively collects reading-order text across a `TableCell.ref`
/// or `GraphCell.item_ref` target (`Text` or nested `Group` subtree), refusing
/// unsupported item kinds or mismatched `parent` declarations.
pub(super) fn collect_cell_target_text(
    doc: &RawDocument,
    owner_ref: &str,
    owner_target: RefTarget,
    raw_ref: &str,
) -> Result<(RefTarget, String), PipestreamError> {
    collect_cell_target_inner(doc, owner_ref, owner_target, raw_ref, None)
}

/// Validates, collects reading-order text, and claims every node in `raw_ref`'s
/// subtree inside `claimed`, refusing duplicate cell target references naming
/// `owner_ref` and the duplicate `$ref`.
pub(super) fn claim_cell_target_text(
    doc: &RawDocument,
    owner_ref: &str,
    owner_target: RefTarget,
    raw_ref: &str,
    field_name: &'static str,
    claimed: &mut HashSet<RefTarget>,
) -> Result<(RefTarget, String), PipestreamError> {
    collect_cell_target_inner(
        doc,
        owner_ref,
        owner_target,
        raw_ref,
        Some(CellClaim { field_name, root_ref: raw_ref, claimed }),
    )
}

/// Selects the effective raw text of a [`super::types::GraphCell`] before outer
/// whitespace trimming, keeping validation `charspan` bounds and conversion
/// layout 100% consistent.
pub(super) fn effective_graph_cell_text<'a>(inline_raw: &'a str, ref_text: Option<&'a str>) -> &'a str {
    if !trim_ws(inline_raw).is_empty() { inline_raw } else { ref_text.unwrap_or_default() }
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

pub(super) fn validate_graph(
    doc: &RawDocument,
    self_ref: &str,
    owner_target: RefTarget,
    graph: &GraphData,
    claimed_cells: &mut HashSet<RefTarget>,
) -> Result<(), PipestreamError> {
    let mut ids = HashSet::with_capacity(graph.cells.len());
    for cell in &graph.cells {
        if !ids.insert(cell.cell_id) {
            return Err(bad(self_ref, format!("duplicate GraphCell cell_id {}", cell.cell_id)));
        }
        let inline_raw = if !cell.text.is_empty() { cell.text.as_str() } else { cell.orig.as_str() };
        let ref_text = match cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
            Some(r) => {
                let (_, txt) =
                    claim_cell_target_text(doc, self_ref, owner_target, r, "GraphCell.item_ref", claimed_cells)?;
                Some(txt)
            }
            None => None,
        };
        let effective = effective_graph_cell_text(inline_raw, ref_text.as_deref());
        if let Some(p) = &cell.prov {
            validate_prov(&doc.pages, self_ref, std::slice::from_ref(p), Some(effective.chars().count()))?;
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
