//! Table grid validation, spanned-cell deduplication, and `turbo:tables`
//! layout emission for `TableItem` and `PictureItem.tabular_chart`.

use std::collections::BTreeSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, ColumnAlign, TableCell};

use super::PipestreamError;
use super::convert::{Builder, WalkContext, normalize_bbox, normalize_prov_slice};
use super::locate::{CellCoord, SeededItem};
use super::types::{Alignment, BoundingBox, ProvenanceItem, RawDocument, RawTableCell, TableData};
use super::validate::{RefTarget, bad, resolve_item_ref, validate_bbox};

#[derive(Clone, Debug)]
pub(super) struct ResolvedCell {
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

pub(super) fn trim_ws(s: &str) -> &str {
    s.trim_matches(|c: char| turbo_unicode::whitespace::is_whitespace(c as u32))
}

fn map_align(a: Alignment) -> Option<ColumnAlign> {
    match a {
        Alignment::Left => Some(ColumnAlign::Left),
        Alignment::Center => Some(ColumnAlign::Center),
        Alignment::Right => Some(ColumnAlign::Right),
        Alignment::Unspecified | Alignment::Justify => None,
    }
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

#[derive(Copy, Clone)]
struct TablePlaceCx<'a> {
    doc: &'a RawDocument,
    self_ref: &'a str,
    data: &'a TableData,
}

fn place_raw_cell(
    cx: TablePlaceCx<'_>,
    raw: &RawTableCell,
    fallback_pos: Option<(usize, usize)>,
    occupied: &mut [Option<(u16, u16, u8, u8)>],
    out: &mut Vec<ResolvedCell>,
    refs: &mut BTreeSet<RefTarget>,
) -> Result<(), PipestreamError> {
    let TablePlaceCx { doc, self_ref, data } = cx;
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
        if let Some(&(or, oc, ors, ocs)) = occupied.get(gr * nc + gc).and_then(Option::as_ref) {
            if i32::from(or) == sr && i32::from(oc) == sc && ors == r_span && ocs == c_span {
                // Spanned cell echo in `TableData.grid`.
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
        validate_bbox(&doc.pages, self_ref, None, b)?;
    }
    let mut ref_target = None;
    let mut ref_str = None;
    if let Some(r) = raw.ref_item.as_deref().filter(|s| !s.is_empty()) {
        let rt = resolve_item_ref(doc, self_ref, r)?;
        refs.insert(rt);
        ref_target = Some(rt);
        ref_str = Some(r.to_owned());
    }
    for r in sr_u..sr_u + usize::from(r_span) {
        for c in sc_u..sc_u + usize::from(c_span) {
            let slot = &mut occupied[r * nc + c];
            if slot.is_some() {
                return Err(bad(self_ref, format!("overlapping table cells at ({r}, {c})")));
            }
            *slot = Some((sr as u16, sc as u16, r_span, c_span));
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
    out.push(ResolvedCell {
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

/// Validates and resolves `data` into row-major sorted cells tiling `0..num_rows` x `0..num_cols`.
pub(super) fn resolve_table_cells(
    doc: &RawDocument,
    self_ref: &str,
    data: &TableData,
) -> Result<(Vec<ResolvedCell>, BTreeSet<RefTarget>), PipestreamError> {
    let nr = data.num_rows as usize;
    let nc = data.num_cols as usize;
    if nr == 0 || nc == 0 {
        return Ok((Vec::new(), BTreeSet::new()));
    }
    let mut occupied = vec![None; nr * nc];
    let mut cells = Vec::with_capacity(nr * nc);
    let mut refs = BTreeSet::new();
    let pcx = TablePlaceCx { doc, self_ref, data };
    if !data.table_cells.is_empty() {
        for raw in &data.table_cells {
            place_raw_cell(pcx, raw, None, &mut occupied, &mut cells, &mut refs)?;
        }
    } else if !data.grid.is_empty() {
        for (r, row) in data.grid.iter().enumerate() {
            if row.len() > nc {
                return Err(bad(
                    self_ref,
                    format!("table grid row {r} has {} cells, exceeding num_cols {nc}", row.len()),
                ));
            }
            for (c, raw) in row.iter().enumerate() {
                place_raw_cell(pcx, raw, Some((r, c)), &mut occupied, &mut cells, &mut refs)?;
            }
        }
    }
    for r in 0..nr {
        for c in 0..nc {
            if occupied[r * nc + c].is_none() {
                let align = data.column_aligns.get(c).copied().and_then(map_align).unwrap_or(ColumnAlign::None);
                cells.push(ResolvedCell {
                    row_ix: r as u16,
                    col_ix: c as u16,
                    row_span: 1,
                    col_span: 1,
                    column_header: false,
                    row_header: false,
                    align,
                    text: String::new(),
                    bbox: None,
                    ref_str: None,
                });
            }
        }
    }
    cells.sort_unstable_by_key(|c| (c.row_ix, c.col_ix));
    Ok((cells, refs))
}

pub(super) fn emit_table_data(
    b: &mut Builder<'_>,
    self_ref: &str,
    label: &'static str,
    data: &TableData,
    owner_prov: &[ProvenanceItem],
    cx: WalkContext<'_>,
) -> Result<BTreeSet<RefTarget>, PipestreamError> {
    let WalkContext { prov: inherited_prov, media_time, furniture } = cx;
    let (cells, refs) = resolve_table_cells(b.doc, self_ref, data)?;
    if cells.is_empty() {
        return Ok(refs);
    }
    let nr = data.num_rows as u16;
    let table_id = b.tables.table_bounds.len() as u32;
    let base_prov = normalize_prov_slice(&b.doc.pages, owner_prov, inherited_prov);

    b.close_implicit_list();
    b.separate_block()?;
    let table_start = b.pos();
    let parent = b.materialize_containers(table_start, furniture);
    let table_block = b.push_block(table_start, Block::Table, 0, parent, furniture);

    let mut cell_cursor = 0usize;
    let mut row_spans: Vec<(u32, u32)> = Vec::with_capacity(usize::from(nr));

    for r in 0..nr {
        if r > 0 {
            b.push_raw("\n\n", self_ref)?;
        }
        let row_start = b.pos();
        let row_block = b.push_block(row_start, Block::TableRow, 0, Some(table_block), furniture);
        let row_prov = data
            .row_prov
            .get(usize::from(r))
            .map(|p| normalize_prov_slice(&b.doc.pages, std::slice::from_ref(p), base_prov))
            .unwrap_or(base_prov);

        b.push_raw("|", self_ref)?;
        let mut row_cells = 0usize;
        while let Some(cell) = cells.get(cell_cursor).filter(|c| c.row_ix == r) {
            cell_cursor += 1;
            row_cells += 1;
            b.push_raw(" ", self_ref)?;
            let c_start = b.pos();
            if !cell.text.is_empty() {
                b.push_raw(&cell.text, self_ref)?;
            }
            let c_end = b.pos();
            let c_span = Span::new(c_start, c_end);
            if !c_span.is_empty() {
                let _ = b.push_block(c_start, Block::TableCell, 0, Some(row_block), furniture);
                b.finish_last_block(c_end);
                let (c_page, c_bbox) = match (&cell.bbox, row_prov.0) {
                    (Some(bb), Some(pno)) => (Some(pno), Some(normalize_bbox(&b.doc.pages, pno, bb))),
                    _ => row_prov,
                };
                b.record_layout_box(c_span, c_page, c_bbox);
                b.items.push(SeededItem {
                    self_ref: cell.ref_str.clone().unwrap_or_else(|| self_ref.to_owned()),
                    container_ref: cell.ref_str.as_ref().map(|_| self_ref.to_owned()),
                    label,
                    span: c_span,
                    page: c_page,
                    bbox: c_bbox,
                    cell: Some(CellCoord {
                        table_id,
                        row: cell.row_ix,
                        col: cell.col_ix,
                        row_span: cell.row_span,
                        col_span: cell.col_span,
                        column_header: cell.column_header,
                        row_header: cell.row_header,
                    }),
                    media_time: media_time.cloned(),
                    furniture: furniture.is_some(),
                });
                b.push_raw(" |", self_ref)?;
            } else {
                b.push_raw("|", self_ref)?;
            }
            let _ = b.tables.spans.push(c_span);
            b.tables.cells.push(TableCell {
                table_id,
                row_ix: cell.row_ix,
                col_ix: cell.col_ix,
                row_span: cell.row_span,
                col_span: cell.col_span,
                is_header: cell.column_header,
                align: cell.align,
            });
        }
        if row_cells == 0 {
            b.push_raw(" |", self_ref)?;
        }
        let row_end = b.pos();
        b.set_block_end(row_block, row_end);
        row_spans.push((row_start, row_end));
    }

    let table_end = b.pos();
    b.set_block_end(table_block, table_end);
    b.extend_ancestors(parent, table_end);
    let _ = b.tables.table_bounds.push(Span::new(table_start, table_end));
    for (idx, &(rs, re)) in row_spans.iter().enumerate() {
        let logical_end = row_spans.get(idx + 1).map_or(re, |&(next_start, _)| next_start);
        let _ = b.tables.rows.push(Span::new(rs, logical_end));
        b.tables.row_table.push(table_id);
        b.tables.row_ix.push(idx as u16);
    }
    Ok(refs)
}
