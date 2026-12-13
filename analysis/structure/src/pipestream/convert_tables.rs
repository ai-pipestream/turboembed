//! Layout emission of pre-validated [`ResolvedTable`] grids and unplaced cells
//! into `Structure`, `Tables`, `LayoutBoxes`, and `SeededItem` entries.

use std::collections::BTreeSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, ColumnAlign, TableCell};

use super::PipestreamError;
use super::convert::{Builder, LeafSpec, WalkContext, normalize_bbox, normalize_prov_slice};
use super::locate::{CellCoord, SeededItem};
use super::types::{ProvenanceItem, TableData};
use super::validate::{RefTarget, validate_bbox};
use super::validate_tables::{ResolvedTable, map_align};

pub(super) fn trim_ws(s: &str) -> &str {
    s.trim_matches(|c: char| turbo_unicode::whitespace::is_whitespace(c as u32))
}

pub(super) struct TableEmit<'a> {
    pub(super) self_ref: &'a str,
    pub(super) label: &'static str,
    pub(super) data: &'a TableData,
    pub(super) resolved: ResolvedTable,
    pub(super) owner_prov: &'a [ProvenanceItem],
    pub(super) cx: WalkContext<'a>,
}

pub(super) fn emit_resolved_table(
    b: &mut Builder<'_>,
    spec: TableEmit<'_>,
) -> Result<BTreeSet<RefTarget>, PipestreamError> {
    let TableEmit { self_ref, label, data, resolved, owner_prov, cx } = spec;
    let WalkContext { prov: inherited_prov, media_time, furniture } = cx;
    let base_prov = normalize_prov_slice(&b.doc.pages, owner_prov, inherited_prov);

    if !resolved.placed.is_empty() {
        let nr = resolved.num_rows;
        let nc = resolved.num_cols;
        let nc_usize = usize::from(nc);
        let table_id = b.tables.table_bounds.len() as u32;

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
            for c in 0..nc {
                if let Some(cell) = resolved.placed.get(cell_cursor).filter(|cell| cell.row_ix == r && cell.col_ix == c)
                {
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
                            (Some(bb), Some(pno)) => {
                                validate_bbox(&b.doc.pages, self_ref, Some(pno as i32), bb)?;
                                (Some(pno), Some(normalize_bbox(&b.doc.pages, pno, bb)))
                            }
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
                } else if !resolved.covered_bits.is_empty() {
                    let flat = usize::from(r) * nc_usize + usize::from(c);
                    if (resolved.covered_bits[flat / 64] >> (flat % 64)) & 1 == 0 {
                        row_cells += 1;
                        b.push_raw(" ", self_ref)?;
                        let c_pos = b.pos();
                        let c_span = Span::new(c_pos, c_pos);
                        b.push_raw("|", self_ref)?;
                        let align = data
                            .column_aligns
                            .get(usize::from(c))
                            .copied()
                            .and_then(map_align)
                            .unwrap_or(ColumnAlign::None);
                        let _ = b.tables.spans.push(c_span);
                        b.tables.cells.push(TableCell {
                            table_id,
                            row_ix: r,
                            col_ix: c,
                            row_span: 1,
                            col_span: 1,
                            is_header: false,
                            align,
                        });
                    }
                }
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
    }

    for ucell in &resolved.unplaced {
        let ref_prov = match ucell.ref_target {
            Some(RefTarget::Text(ti)) => b.doc.texts[ti]
                .variant
                .as_ref()
                .map(|v| normalize_prov_slice(&b.doc.pages, &v.base().prov, base_prov))
                .unwrap_or(base_prov),
            _ => base_prov,
        };
        let u_prov = match (&ucell.bbox, ref_prov.0) {
            (Some(bb), Some(pno)) => {
                validate_bbox(&b.doc.pages, self_ref, Some(pno as i32), bb)?;
                (Some(pno), Some(normalize_bbox(&b.doc.pages, pno, bb)))
            }
            _ => ref_prov,
        };
        let item_ref = ucell.ref_str.as_deref().unwrap_or(self_ref);
        let _ = b.emit_leaf_block(
            LeafSpec {
                self_ref: item_ref,
                container_ref: Some(self_ref),
                label,
                raw_text: &ucell.text,
                kind: Block::Paragraph,
                depth: 0,
            },
            WalkContext { prov: u_prov, media_time, furniture },
        )?;
    }

    Ok(resolved.refs)
}
