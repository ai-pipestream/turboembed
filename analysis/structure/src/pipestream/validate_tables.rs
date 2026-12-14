//! Single-pass table grid validation, document-wide cell-budget accounting,
//! spanned-cell deduplication, and unplaced-cell resolution for `TableData`.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use turbo_analysis_layers::ColumnAlign;

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::types::{Alignment, BoundingBox, ProvenanceItem, RawDocument, RawTableCell, TableData};
use super::validate::{
    MAX_DOCUMENT_TABLE_CELLS, MAX_SYNTHETIC_TABLE_CELLS, MAX_TABLE_CELLS, RefTarget, ValidationIndex, bad,
    claim_table_cell_target, resolve_item_ref, validate_bbox, validate_prov,
};

#[derive(Default)]
pub(super) struct TableBudget {
    pub(super) total_grid_cells: usize,
    pub(super) total_synthetic_cells: usize,
}

#[derive(Clone, Debug)]
pub(super) struct PlacedCell {
    pub(super) row_ix: u16,
    pub(super) col_ix: u16,
    pub(super) row_span: u8,
    pub(super) col_span: u8,
    pub(super) column_header: bool,
    pub(super) row_header: bool,
    pub(super) align: ColumnAlign,
    pub(super) text: String,
    pub(super) bbox: Option<BoundingBox>,
    pub(super) ref_str: Option<String>,
    pub(super) ref_target: Option<RefTarget>,
    pub(super) inline_override: bool,
}

#[derive(Clone, Debug)]
pub(super) struct UnplacedCell {
    pub(super) text: String,
    pub(super) bbox: Option<BoundingBox>,
    pub(super) ref_str: Option<String>,
    pub(super) ref_target: Option<RefTarget>,
    pub(super) inline_override: bool,
}

#[derive(Clone, Debug, Default)]
pub(super) struct ResolvedTable {
    pub(super) num_rows: u16,
    pub(super) num_cols: u16,
    pub(super) placed: Vec<PlacedCell>,
    /// Packed `num_rows * num_cols` occupancy bitmap allocated only when sparse
    /// uncovered `1x1` slots exist; empty when fully tiled or when `placed` is empty.
    pub(super) covered_bits: Vec<u64>,
    pub(super) unplaced: Vec<UnplacedCell>,
    pub(super) refs: BTreeMap<RefTarget, String>,
}

pub(super) fn map_align(a: Alignment) -> Option<ColumnAlign> {
    match a {
        Alignment::Left => Some(ColumnAlign::Left),
        Alignment::Center => Some(ColumnAlign::Center),
        Alignment::Right => Some(ColumnAlign::Right),
        Alignment::Unspecified | Alignment::Justify => None,
    }
}

pub(super) fn first_prov_page(prov: &[ProvenanceItem]) -> Option<i32> {
    prov.iter().find(|p| p.has_page_no && p.page_no >= 1).map(|p| p.page_no)
}

/// A cell bbox sits on the page its row, its table or the item it references
/// declares. A page inherited from an ancestor is a guess, so a cell bbox
/// with no declared page is refused rather than placed on that guess.
pub(super) fn grounded_cell_page(self_ref: &str, page: Option<i32>) -> Result<i32, PipestreamError> {
    page.ok_or_else(|| {
        bad(self_ref, "table cell bbox has no page: declare page_no on the table, its row or the referenced item")
    })
}

fn first_target_page(doc: &RawDocument, target: RefTarget, active: &mut BTreeSet<RefTarget>) -> Option<i32> {
    if !active.insert(target) || active.len() > 128 {
        active.remove(&target);
        return None;
    }
    let found = match target {
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().and_then(|v| {
            let base = v.base();
            first_prov_page(&base.prov).or_else(|| {
                base.children
                    .iter()
                    .filter_map(|c| resolve_item_ref(doc, &base.self_ref, c).ok())
                    .find_map(|ct| first_target_page(doc, ct, active))
            })
        }),
        RefTarget::Group(i) => doc.groups[i]
            .children
            .iter()
            .filter_map(|c| resolve_item_ref(doc, &doc.groups[i].self_ref, c).ok())
            .find_map(|ct| first_target_page(doc, ct, active)),
        _ => None,
    };
    active.remove(&target);
    found
}

fn resolve_span_dim(
    self_ref: &str,
    axis: &str,
    start: i32,
    raw_span: i32,
    has_span: bool,
    end: i32,
    has_end: bool,
) -> Result<u8, PipestreamError> {
    let span_i32 = match (has_span, has_end) {
        (true, true) => {
            if end - start != raw_span {
                return Err(bad(self_ref, format!("inconsistent {axis}_span {raw_span} vs start {start}..end {end}")));
            }
            raw_span
        }
        (true, false) => raw_span,
        (false, true) => end - start,
        (false, false) => 1,
    };
    if !(1..=255).contains(&span_i32) {
        return Err(bad(self_ref, format!("invalid table cell {axis}_span {span_i32} (expected 1..=255)")));
    }
    Ok(span_i32 as u8)
}

/// Resolves a cell's `(row_span, col_span)` from its declared spans and end offsets.
fn cell_spans(self_ref: &str, raw: &RawTableCell) -> Result<(u8, u8), PipestreamError> {
    let (sr, sc) = (raw.start_row_offset_idx, raw.start_col_offset_idx);
    Ok((
        resolve_span_dim(self_ref, "row", sr, raw.row_span, raw.has_row_span, raw.end_row_offset_idx, raw.has_end_row)?,
        resolve_span_dim(self_ref, "col", sc, raw.col_span, raw.has_col_span, raw.end_col_offset_idx, raw.has_end_col)?,
    ))
}

/// Pre-scans every declared table and picture tabular chart in `doc` so
/// multi-table dimension amplification fails before allocating any grid buffers.
pub(super) fn check_document_table_budget(doc: &RawDocument) -> Result<(), PipestreamError> {
    let mut total = 0usize;
    let mut charge = |self_ref: &str, data: &TableData| -> Result<(), PipestreamError> {
        if data.num_rows < 0 || data.num_cols < 0 {
            return Err(bad(self_ref, format!("negative table dimensions ({}, {})", data.num_rows, data.num_cols)));
        }
        if (data.num_rows == 0) != (data.num_cols == 0) {
            return Err(bad(self_ref, format!("degenerate table dimensions ({}, {})", data.num_rows, data.num_cols)));
        }
        let (Ok(nr), Ok(nc)) = (u16::try_from(data.num_rows), u16::try_from(data.num_cols)) else {
            return Err(bad(
                self_ref,
                format!("table dimensions ({}, {}) exceed u16 range", data.num_rows, data.num_cols),
            ));
        };
        let slots = usize::from(nr).checked_mul(usize::from(nc)).ok_or_else(|| bad(self_ref, "table grid overflow"))?;
        if slots > MAX_TABLE_CELLS {
            return Err(bad(self_ref, format!("table grid size {slots} exceeds {MAX_TABLE_CELLS} cell limit")));
        }
        total = total.checked_add(slots).filter(|&t| t <= MAX_DOCUMENT_TABLE_CELLS).ok_or_else(|| {
            bad(
                self_ref,
                format!(
                    "document #/tables grid budget exceeded: adding {slots} cells surpasses {MAX_DOCUMENT_TABLE_CELLS} total cells"
                ),
            )
        })?;
        Ok(())
    };
    for (i, t) in doc.tables.iter().enumerate() {
        if let Some(d) = &t.data {
            let fallback;
            let r = if t.self_ref.is_empty() {
                fallback = format!("#/tables/{i}");
                fallback.as_str()
            } else {
                t.self_ref.as_str()
            };
            charge(r, d)?;
        }
    }
    for (i, p) in doc.pictures.iter().enumerate() {
        if let Some(d) = p.tabular_chart.as_ref().and_then(|c| c.chart_data.as_ref()) {
            let fallback;
            let r = if p.self_ref.is_empty() {
                fallback = format!("#/pictures/{i}");
                fallback.as_str()
            } else {
                p.self_ref.as_str()
            };
            charge(r, d)?;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
struct TablePlaceCx<'a> {
    doc: &'a RawDocument,
    self_ref: &'a str,
    owner_target: RefTarget,
    data: &'a TableData,
    owner_page: Option<i32>,
    index: &'a ValidationIndex,
}

impl TablePlaceCx<'_> {
    fn row_page(self, row: usize) -> Option<i32> {
        self.data
            .row_prov
            .get(row)
            .and_then(|p| (p.has_page_no && p.page_no >= 1).then_some(p.page_no))
            .or(self.owner_page)
    }
}

fn resolve_cell_ref_and_text(
    pcx: TablePlaceCx<'_>,
    raw: &RawTableCell,
    refs: &mut BTreeMap<RefTarget, String>,
    claimed: &mut HashSet<RefTarget>,
) -> Result<(Option<String>, Option<RefTarget>, String, bool), PipestreamError> {
    let inline = trim_ws(&raw.text);
    if let Some(r) = raw.ref_item.as_deref().filter(|s| !s.is_empty()) {
        let (rt, ref_text) = claim_table_cell_target(pcx.doc, pcx.self_ref, pcx.owner_target, r, pcx.index, claimed)?;
        refs.insert(rt, r.to_owned());
        let has_override = !inline.is_empty();
        let text = if has_override { inline.to_owned() } else { ref_text };
        Ok((Some(r.to_owned()), Some(rt), text, has_override))
    } else {
        Ok((None, None, inline.to_owned(), false))
    }
}

/// A spanning cell repeats in every grid slot it covers. A repeat must carry
/// the anchor's ref, text and bbox: anything else would be dropped unread.
fn check_grid_repeat(
    self_ref: &str,
    (r, c): (usize, usize),
    anchor: &PlacedCell,
    raw: &RawTableCell,
) -> Result<(), PipestreamError> {
    let repeat_ref = raw.ref_item.as_deref().filter(|s| !s.is_empty());
    let anchor_inline = if anchor.ref_str.is_none() || anchor.inline_override { anchor.text.as_str() } else { "" };
    if repeat_ref == anchor.ref_str.as_deref() && trim_ws(&raw.text) == anchor_inline && raw.bbox == anchor.bbox {
        return Ok(());
    }
    Err(bad(
        self_ref,
        format!(
            "grid entry at ({r}, {c}) repeats cell ({}, {}) with a different ref, text or bbox",
            anchor.row_ix, anchor.col_ix
        ),
    ))
}

struct GridOccupancy {
    occupied: Vec<u32>,
    covered_slots: usize,
    placed: Vec<PlacedCell>,
}

fn place_raw_cell(
    cx: TablePlaceCx<'_>,
    raw: &RawTableCell,
    fallback_pos: Option<(usize, usize)>,
    grid: &mut GridOccupancy,
    refs: &mut BTreeMap<RefTarget, String>,
    claimed: &mut HashSet<RefTarget>,
) -> Result<(), PipestreamError> {
    let TablePlaceCx { doc, self_ref, data, .. } = cx;
    let (nr, nc) = (data.num_rows as usize, data.num_cols as usize);
    let (mut sr, mut sc) = (raw.start_row_offset_idx, raw.start_col_offset_idx);
    if sr < 0 || sc < 0 {
        return Err(bad(self_ref, format!("negative cell coordinate ({sr}, {sc})")));
    }
    let (r_span, c_span) = cell_spans(self_ref, raw)?;
    if let Some((gr, gc)) = fallback_pos {
        let existing = grid.occupied.get(gr * nc + gc).copied().unwrap_or(u32::MAX);
        if existing != u32::MAX {
            let prev = &grid.placed[existing as usize];
            if i32::from(prev.row_ix) == sr
                && i32::from(prev.col_ix) == sc
                && prev.row_span == r_span
                && prev.col_span == c_span
            {
                return check_grid_repeat(self_ref, (gr, gc), prev, raw);
            }
        } else if sr == 0 && sc == 0 && (gr > 0 || gc > 0) && r_span == 1 && c_span == 1 {
            sr = gr as i32;
            sc = gc as i32;
        }
    }
    let (sr_u, sc_u) = (sr as usize, sc as usize);
    if sr_u >= nr || sc_u >= nc || sr_u + usize::from(r_span) > nr || sc_u + usize::from(c_span) > nc {
        return Err(bad(
            self_ref,
            format!("cell ({sr}, {sc}) span ({r_span}, {c_span}) exceeds table bounds ({nr}, {nc})"),
        ));
    }
    let (ref_str, ref_target, text, inline_override) = resolve_cell_ref_and_text(cx, raw, refs, claimed)?;
    if let Some(b) = &raw.bbox {
        let page =
            cx.row_page(sr_u).or_else(|| ref_target.and_then(|rt| first_target_page(doc, rt, &mut BTreeSet::new())));
        validate_bbox(&doc.pages, self_ref, Some(grounded_cell_page(self_ref, page)?), b)?;
    }
    let cell_idx = grid.placed.len() as u32;
    for r in sr_u..sr_u + usize::from(r_span) {
        for c in sc_u..sc_u + usize::from(c_span) {
            let slot = &mut grid.occupied[r * nc + c];
            if *slot != u32::MAX {
                return Err(bad(self_ref, format!("overlapping table cells at ({r}, {c})")));
            }
            *slot = cell_idx;
            grid.covered_slots += 1;
        }
    }
    let col_align = data.column_aligns.get(sc_u).copied().and_then(map_align).unwrap_or(ColumnAlign::None);
    grid.placed.push(PlacedCell {
        row_ix: sr as u16,
        col_ix: sc as u16,
        row_span: r_span,
        col_span: c_span,
        column_header: raw.column_header,
        row_header: raw.row_header,
        align: map_align(raw.align).unwrap_or(col_align),
        text,
        bbox: raw.bbox.clone(),
        ref_str,
        ref_target,
        inline_override,
    });
    Ok(())
}

fn validate_table_dims(
    self_ref: &str,
    data: &TableData,
    budget: &mut TableBudget,
) -> Result<(u16, u16, usize, bool), PipestreamError> {
    if data.num_rows < 0 || data.num_cols < 0 {
        return Err(bad(self_ref, format!("negative table dimensions ({}, {})", data.num_rows, data.num_cols)));
    }
    if (data.num_rows == 0) != (data.num_cols == 0) {
        return Err(bad(self_ref, format!("degenerate table dimensions ({}, {})", data.num_rows, data.num_cols)));
    }
    let has_wire_cells = !data.table_cells.is_empty() || data.grid.iter().any(|r| !r.is_empty());
    if data.num_rows == 0 && has_wire_cells {
        return Err(bad(self_ref, "table has cells with zero num_rows/num_cols"));
    }
    let (Ok(num_rows), Ok(num_cols)) = (u16::try_from(data.num_rows), u16::try_from(data.num_cols)) else {
        return Err(bad(self_ref, format!("table dimensions ({}, {}) exceed u16 range", data.num_rows, data.num_cols)));
    };
    let (nr, nc) = (usize::from(num_rows), usize::from(num_cols));
    let slots = nr.checked_mul(nc).ok_or_else(|| bad(self_ref, "table dimensions overflow"))?;
    if slots > MAX_TABLE_CELLS {
        return Err(bad(self_ref, format!("table grid size {slots} exceeds {MAX_TABLE_CELLS} cell limit")));
    }
    if slots > 0 {
        budget.total_grid_cells = budget
            .total_grid_cells
            .checked_add(slots)
            .filter(|&tot| tot <= MAX_DOCUMENT_TABLE_CELLS)
            .ok_or_else(|| {
                bad(
                    self_ref,
                    format!(
                        "document #/tables grid budget exceeded: adding {slots} cells surpasses {MAX_DOCUMENT_TABLE_CELLS} total cells"
                    ),
                )
            })?;
    }
    if nr > 0 && !data.grid.is_empty() && data.grid.len() != nr {
        return Err(bad(
            self_ref,
            format!("table grid has {} rows, expected num_rows {}", data.grid.len(), data.num_rows),
        ));
    }
    Ok((num_rows, num_cols, slots, has_wire_cells))
}

/// With `table_cells` populated the cells are placed from that list, and each
/// grid entry is read as a view of the cell covering its slot: its ref must
/// resolve, and its coordinates, span, ref, text and bbox must match that
/// cell. An uncovered slot may hold only an empty `1x1` entry. A grid entry
/// is never a second cell source, so it claims no ref.
fn check_grid_against_cells(pcx: TablePlaceCx<'_>, nc: usize, grid: &GridOccupancy) -> Result<(), PipestreamError> {
    let self_ref = pcx.self_ref;
    for (r, row) in pcx.data.grid.iter().enumerate() {
        for (c, raw) in row.iter().enumerate() {
            let raw_ref = raw.ref_item.as_deref().filter(|s| !s.is_empty());
            if let Some(rf) = raw_ref {
                resolve_item_ref(pcx.doc, self_ref, rf)?;
            }
            let (row_start, col_start) = (raw.start_row_offset_idx, raw.start_col_offset_idx);
            let (r_span, c_span) = cell_spans(self_ref, raw)?;
            // A default-positioned 1x1 entry sits at its grid slot, as in a grid-only table.
            let slot = (r as i32, c as i32);
            let start =
                if (row_start, col_start, r_span, c_span) == (0, 0, 1, 1) { slot } else { (row_start, col_start) };
            let declared = (start.0, start.1, r_span, c_span);
            let covering = grid.occupied[r * nc + c];
            if covering == u32::MAX {
                if raw_ref.is_none()
                    && trim_ws(&raw.text).is_empty()
                    && raw.bbox.is_none()
                    && declared == (slot.0, slot.1, 1, 1)
                {
                    continue;
                }
                return Err(bad(
                    self_ref,
                    format!("grid entry at ({r}, {c}) is not empty, but no table_cells cell covers that slot"),
                ));
            }
            let anchor = &grid.placed[covering as usize];
            if declared != (i32::from(anchor.row_ix), i32::from(anchor.col_ix), anchor.row_span, anchor.col_span) {
                return Err(bad(
                    self_ref,
                    format!(
                        "grid entry at ({r}, {c}) declares cell ({}, {}) span ({r_span}, {c_span}), but table_cells places cell ({}, {}) span ({}, {}) there",
                        start.0, start.1, anchor.row_ix, anchor.col_ix, anchor.row_span, anchor.col_span
                    ),
                ));
            }
            check_grid_repeat(self_ref, (r, c), anchor, raw)?;
        }
    }
    Ok(())
}

fn resolve_placed_grid(
    pcx: TablePlaceCx<'_>,
    slots: usize,
    nc: usize,
    budget: &mut TableBudget,
    refs: &mut BTreeMap<RefTarget, String>,
    claimed: &mut HashSet<RefTarget>,
) -> Result<(Vec<PlacedCell>, Vec<u64>), PipestreamError> {
    let data = pcx.data;
    let wire_cap =
        if !data.table_cells.is_empty() { data.table_cells.len() } else { data.grid.iter().map(Vec::len).sum() };
    let mut grid = GridOccupancy {
        occupied: vec![u32::MAX; slots],
        covered_slots: 0,
        placed: Vec::with_capacity(wire_cap.min(slots)),
    };
    for (r, row) in data.grid.iter().enumerate() {
        if row.len() > nc {
            return Err(bad(
                pcx.self_ref,
                format!("table grid row {r} has {} cells, exceeding num_cols {nc}", row.len()),
            ));
        }
    }
    if !data.table_cells.is_empty() {
        for raw in &data.table_cells {
            place_raw_cell(pcx, raw, None, &mut grid, refs, claimed)?;
        }
        check_grid_against_cells(pcx, nc, &grid)?;
    } else {
        for (r, row) in data.grid.iter().enumerate() {
            for (c, raw) in row.iter().enumerate() {
                place_raw_cell(pcx, raw, Some((r, c)), &mut grid, refs, claimed)?;
            }
        }
    }
    let mut covered_bits = Vec::new();
    let synthetic = slots - grid.covered_slots;
    if synthetic > 0 {
        budget.total_synthetic_cells = budget
            .total_synthetic_cells
            .checked_add(synthetic)
            .filter(|&tot| tot <= MAX_SYNTHETIC_TABLE_CELLS)
            .ok_or_else(|| {
                bad(
                    pcx.self_ref,
                    format!(
                        "sparse #/tables grid synthesizes {synthetic} empty cells, exceeding {MAX_SYNTHETIC_TABLE_CELLS} limit"
                    ),
                )
            })?;
        covered_bits.resize(slots.div_ceil(64), 0u64);
        for (idx, &occ) in grid.occupied.iter().enumerate() {
            if occ != u32::MAX {
                covered_bits[idx / 64] |= 1u64 << (idx % 64);
            }
        }
    }
    grid.placed.sort_unstable_by_key(|c| (c.row_ix, c.col_ix));
    Ok((grid.placed, covered_bits))
}

fn resolve_unplaced_cells(
    pcx: TablePlaceCx<'_>,
    refs: &mut BTreeMap<RefTarget, String>,
    claimed: &mut HashSet<RefTarget>,
) -> Result<Vec<UnplacedCell>, PipestreamError> {
    let mut unplaced = Vec::with_capacity(pcx.data.unplaced_cells.len());
    for raw in &pcx.data.unplaced_cells {
        let (ref_str, ref_target, text, inline_override) = resolve_cell_ref_and_text(pcx, raw, refs, claimed)?;
        if let Some(b) = &raw.bbox {
            let cell_page = pcx
                .owner_page
                .or_else(|| ref_target.and_then(|rt| first_target_page(pcx.doc, rt, &mut BTreeSet::new())));
            validate_bbox(&pcx.doc.pages, pcx.self_ref, Some(grounded_cell_page(pcx.self_ref, cell_page)?), b)?;
        }
        if !text.is_empty() {
            unplaced.push(UnplacedCell { text, bbox: raw.bbox.clone(), ref_str, ref_target, inline_override });
        }
    }
    Ok(unplaced)
}

pub(super) struct TableResolveSpec<'a> {
    pub(super) self_ref: &'a str,
    pub(super) owner_target: RefTarget,
    pub(super) owner_prov: &'a [ProvenanceItem],
    pub(super) data: &'a TableData,
}

/// Validates and resolves `spec.data` once into a [`ResolvedTable`] while charging
/// `budget` against per-table and document-wide table cell caps.
pub(super) fn resolve_table_data(
    doc: &RawDocument,
    spec: TableResolveSpec<'_>,
    budget: &mut TableBudget,
    index: &ValidationIndex,
    claimed: &mut HashSet<RefTarget>,
) -> Result<ResolvedTable, PipestreamError> {
    let TableResolveSpec { self_ref, owner_target, owner_prov, data } = spec;
    let (num_rows, num_cols, slots, has_wire_cells) = validate_table_dims(self_ref, data, budget)?;
    validate_prov(&doc.pages, self_ref, &data.row_prov, None)?;
    let owner_page = first_prov_page(owner_prov);
    let pcx = TablePlaceCx { doc, self_ref, owner_target, data, owner_page, index };
    let mut refs = BTreeMap::new();
    let (placed, covered_bits) = if slots > 0 && has_wire_cells {
        resolve_placed_grid(pcx, slots, usize::from(num_cols), budget, &mut refs, claimed)?
    } else {
        (Vec::new(), Vec::new())
    };
    let unplaced = resolve_unplaced_cells(pcx, &mut refs, claimed)?;
    Ok(ResolvedTable { num_rows, num_cols, placed, covered_bits, unplaced, refs })
}
