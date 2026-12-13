//! Single-pass table grid validation, document-wide cell-budget accounting,
//! spanned-cell deduplication, and unplaced-cell resolution for `TableData`.

use std::collections::BTreeSet;

use turbo_analysis_layers::ColumnAlign;

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::types::{Alignment, BoundingBox, ProvenanceItem, RawDocument, RawTableCell, TableData};
use super::validate::{
    MAX_DOCUMENT_TABLE_CELLS, MAX_SYNTHETIC_TABLE_CELLS, MAX_TABLE_CELLS, RefTarget, bad, resolve_item_ref,
    validate_bbox, validate_prov,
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
}

#[derive(Clone, Debug)]
pub(super) struct UnplacedCell {
    pub(super) text: String,
    pub(super) bbox: Option<BoundingBox>,
    pub(super) ref_str: Option<String>,
    pub(super) ref_target: Option<RefTarget>,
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
    pub(super) refs: BTreeSet<RefTarget>,
}

pub(super) fn map_align(a: Alignment) -> Option<ColumnAlign> {
    match a {
        Alignment::Left => Some(ColumnAlign::Left),
        Alignment::Center => Some(ColumnAlign::Center),
        Alignment::Right => Some(ColumnAlign::Right),
        Alignment::Unspecified | Alignment::Justify => None,
    }
}

fn first_prov_page(prov: &[ProvenanceItem]) -> Option<i32> {
    prov.iter().find(|p| p.has_page_no && p.page_no >= 1).map(|p| p.page_no)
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

fn referenced_text(doc: &RawDocument, t: RefTarget) -> String {
    match t {
        RefTarget::Text(i) => doc.texts[i]
            .variant
            .as_ref()
            .map(|v| {
                let b = v.base();
                trim_ws(if !b.text.is_empty() { &b.text } else { &b.orig }).to_owned()
            })
            .unwrap_or_default(),
        RefTarget::Group(i) => {
            let mut parts = Vec::new();
            for c in &doc.groups[i].children {
                if let Ok(RefTarget::Text(ti)) = resolve_item_ref(doc, &doc.groups[i].self_ref, c) {
                    let s = referenced_text(doc, RefTarget::Text(ti));
                    if !s.is_empty() {
                        parts.push(s);
                    }
                }
            }
            parts.join(" ")
        }
        _ => String::new(),
    }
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
    data: &'a TableData,
    owner_page: Option<i32>,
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

fn place_raw_cell(
    cx: TablePlaceCx<'_>,
    raw: &RawTableCell,
    fallback_pos: Option<(usize, usize)>,
    occupied: &mut [u32],
    covered_slots: &mut usize,
    out: &mut Vec<PlacedCell>,
    refs: &mut BTreeSet<RefTarget>,
) -> Result<(), PipestreamError> {
    let TablePlaceCx { doc, self_ref, data, .. } = cx;
    let nr = data.num_rows as usize;
    let nc = data.num_cols as usize;
    let mut sr = raw.start_row_offset_idx;
    let mut sc = raw.start_col_offset_idx;
    if sr < 0 || sc < 0 {
        return Err(bad(self_ref, format!("negative cell coordinate ({sr}, {sc})")));
    }
    let r_span =
        resolve_span_dim(self_ref, "row", sr, raw.row_span, raw.has_row_span, raw.end_row_offset_idx, raw.has_end_row)?;
    let c_span =
        resolve_span_dim(self_ref, "col", sc, raw.col_span, raw.has_col_span, raw.end_col_offset_idx, raw.has_end_col)?;
    if let Some((gr, gc)) = fallback_pos {
        let existing = occupied.get(gr * nc + gc).copied().unwrap_or(u32::MAX);
        if existing != u32::MAX {
            let prev = &out[existing as usize];
            if i32::from(prev.row_ix) == sr
                && i32::from(prev.col_ix) == sc
                && prev.row_span == r_span
                && prev.col_span == c_span
            {
                return Ok(());
            }
        } else if sr == 0 && sc == 0 && (gr > 0 || gc > 0) && r_span == 1 && c_span == 1 {
            sr = gr as i32;
            sc = gc as i32;
        }
    }
    let sr_u = sr as usize;
    let sc_u = sc as usize;
    if sr_u >= nr || sc_u >= nc || sr_u + usize::from(r_span) > nr || sc_u + usize::from(c_span) > nc {
        return Err(bad(
            self_ref,
            format!("cell ({sr}, {sc}) span ({r_span}, {c_span}) exceeds table bounds ({nr}, {nc})"),
        ));
    }
    if let Some(b) = &raw.bbox {
        validate_bbox(&doc.pages, self_ref, cx.row_page(sr_u), b)?;
    }
    let mut ref_target = None;
    let mut ref_str = None;
    if let Some(r) = raw.ref_item.as_deref().filter(|s| !s.is_empty()) {
        let rt = resolve_item_ref(doc, self_ref, r)?;
        refs.insert(rt);
        ref_target = Some(rt);
        ref_str = Some(r.to_owned());
    }
    let cell_idx = out.len() as u32;
    for r in sr_u..sr_u + usize::from(r_span) {
        for c in sc_u..sc_u + usize::from(c_span) {
            let slot = &mut occupied[r * nc + c];
            if *slot != u32::MAX {
                return Err(bad(self_ref, format!("overlapping table cells at ({r}, {c})")));
            }
            *slot = cell_idx;
            *covered_slots += 1;
        }
    }
    let mut text = trim_ws(&raw.text).to_owned();
    if text.is_empty()
        && let Some(rt) = ref_target
    {
        text = referenced_text(doc, rt);
    }
    let col_align = data.column_aligns.get(sc_u).copied().and_then(map_align).unwrap_or(ColumnAlign::None);
    let align = map_align(raw.align).unwrap_or(col_align);
    out.push(PlacedCell {
        row_ix: sr as u16,
        col_ix: sc as u16,
        row_span: r_span,
        col_span: c_span,
        column_header: raw.column_header,
        row_header: raw.row_header,
        align,
        text,
        bbox: raw.bbox.clone(),
        ref_str,
    });
    Ok(())
}

/// Validates and resolves `data` once into a [`ResolvedTable`] while charging
/// `budget` against per-table and document-wide table cell caps.
pub(super) fn resolve_table_data(
    doc: &RawDocument,
    self_ref: &str,
    owner_prov: &[ProvenanceItem],
    data: &TableData,
    budget: &mut TableBudget,
) -> Result<ResolvedTable, PipestreamError> {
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
    validate_prov(&doc.pages, self_ref, &data.row_prov)?;
    if nr > 0 && !data.grid.is_empty() && data.grid.len() != nr {
        return Err(bad(
            self_ref,
            format!("table grid has {} rows, expected num_rows {}", data.grid.len(), data.num_rows),
        ));
    }

    let owner_page = first_prov_page(owner_prov);
    let mut refs = BTreeSet::new();
    let mut placed = Vec::new();
    let mut covered_bits = Vec::new();

    if slots > 0 && has_wire_cells {
        let wire_cap =
            if !data.table_cells.is_empty() { data.table_cells.len() } else { data.grid.iter().map(Vec::len).sum() };
        let mut occupied = vec![u32::MAX; slots];
        let mut covered_slots = 0usize;
        placed.reserve(wire_cap.min(slots));
        let pcx = TablePlaceCx { doc, self_ref, data, owner_page };
        if !data.table_cells.is_empty() {
            for raw in &data.table_cells {
                place_raw_cell(pcx, raw, None, &mut occupied, &mut covered_slots, &mut placed, &mut refs)?;
            }
        } else {
            for (r, row) in data.grid.iter().enumerate() {
                if row.len() > nc {
                    return Err(bad(
                        self_ref,
                        format!("table grid row {r} has {} cells, exceeding num_cols {nc}", row.len()),
                    ));
                }
                for (c, raw) in row.iter().enumerate() {
                    place_raw_cell(pcx, raw, Some((r, c)), &mut occupied, &mut covered_slots, &mut placed, &mut refs)?;
                }
            }
        }
        let synthetic = slots - covered_slots;
        if synthetic > 0 {
            budget.total_synthetic_cells = budget
                .total_synthetic_cells
                .checked_add(synthetic)
                .filter(|&tot| tot <= MAX_SYNTHETIC_TABLE_CELLS)
                .ok_or_else(|| {
                    bad(
                        self_ref,
                        format!(
                            "sparse #/tables grid synthesizes {synthetic} empty cells, exceeding {MAX_SYNTHETIC_TABLE_CELLS} limit"
                        ),
                    )
                })?;
            covered_bits.resize(slots.div_ceil(64), 0u64);
            for (idx, &occ) in occupied.iter().enumerate() {
                if occ != u32::MAX {
                    covered_bits[idx / 64] |= 1u64 << (idx % 64);
                }
            }
        }
        placed.sort_unstable_by_key(|c| (c.row_ix, c.col_ix));
    }

    let mut unplaced = Vec::with_capacity(data.unplaced_cells.len());
    for raw in &data.unplaced_cells {
        let mut ref_target = None;
        let mut ref_str = None;
        if let Some(r) = raw.ref_item.as_deref().filter(|s| !s.is_empty()) {
            let rt = resolve_item_ref(doc, self_ref, r)?;
            refs.insert(rt);
            ref_target = Some(rt);
            ref_str = Some(r.to_owned());
        }
        let cell_page = match ref_target {
            Some(RefTarget::Text(ti)) => {
                doc.texts[ti].variant.as_ref().and_then(|v| first_prov_page(&v.base().prov)).or(owner_page)
            }
            _ => owner_page,
        };
        if let Some(b) = &raw.bbox {
            validate_bbox(&doc.pages, self_ref, cell_page, b)?;
        }
        let mut text = trim_ws(&raw.text).to_owned();
        if text.is_empty()
            && let Some(rt) = ref_target
        {
            text = referenced_text(doc, rt);
        }
        if !text.is_empty() {
            unplaced.push(UnplacedCell { text, bbox: raw.bbox.clone(), ref_str, ref_target });
        }
    }

    Ok(ResolvedTable { num_rows, num_cols, placed, covered_bits, unplaced, refs })
}
