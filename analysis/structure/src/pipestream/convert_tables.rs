//! Layout emission of pre-validated [`ResolvedTable`] grids and unplaced cells
//! into `Structure`, `Tables`, `LayoutBoxes`, and `SeededItem` entries.

use std::collections::BTreeSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, BoilerplateKind, ColumnAlign, TableCell};

use super::PipestreamError;
use super::cell_page::{CellPageSources, cell_bbox_page};
use super::convert::Builder;
use super::locate::{CellCoord, MediaTimeRange, SeededItem};
use super::prov::{
    ResolvedProv, extract_media_time, furniture_kind, normalize_bbox, record_prov_layout_boxes,
    resolve_cell_target_prov, resolve_own_prov,
};
use super::types::{BoundingBox, DocItemLabel, ProvenanceItem, TableData};
use super::validate::{RefTarget, resolve_item_ref, validate_bbox};
use super::validate_tables::{PlacedCell, ResolvedTable, UnplacedCell, first_prov_page, map_align};

pub(super) struct LeafSpec<'a> {
    pub(super) self_ref: &'a str,
    pub(super) container_ref: Option<&'a str>,
    pub(super) label: &'static str,
    pub(super) raw_text: &'a str,
    pub(super) kind: Block,
    pub(super) depth: u8,
    pub(super) prov: &'a ResolvedProv,
}

#[derive(Copy, Clone)]
pub(super) struct WalkContext<'a> {
    pub(super) page: Option<u32>,
    pub(super) media_time: Option<&'a MediaTimeRange>,
    pub(super) furniture: Option<BoilerplateKind>,
}

pub(super) struct Container {
    pub(super) kind: Block,
    pub(super) depth: u8,
    pub(super) block_ix: Option<usize>,
    pub(super) items_laid: usize,
    pub(super) implicit: bool,
    pub(super) furniture: Option<BoilerplateKind>,
}

pub(super) fn trim_ws(s: &str) -> &str {
    if let (Some(&first), Some(&last)) = (s.as_bytes().first(), s.as_bytes().last())
        && (b'!'..=b'~').contains(&first)
        && (b'!'..=b'~').contains(&last)
    {
        return s;
    }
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

/// One table cell as [`resolve_cell_prov`] reads it.
struct CellProvSpec<'a> {
    bbox: Option<&'a BoundingBox>,
    ref_str: Option<&'a str>,
    ref_target: Option<RefTarget>,
    inline_override: bool,
}

fn resolve_cell_prov(
    b: &Builder<'_>,
    self_ref: &str,
    cell: CellProvSpec<'_>,
    pages: CellPageSources<'_>,
) -> Result<ResolvedProv, PipestreamError> {
    let CellProvSpec { bbox, ref_str, ref_target, inline_override } = cell;
    if let Some(bb) = bbox {
        let page = cell_bbox_page(b.doc, self_ref, CellPageSources { target: ref_target.zip(ref_str), ..pages })?;
        validate_bbox(&b.doc.pages, self_ref, Some(page), bb)?;
        return Ok(ResolvedProv::single_box(normalize_bbox(&b.doc.pages, page as u32, bb)));
    }
    if let Some(rt) = ref_target {
        let mut target_prov = resolve_cell_target_prov(b.doc, rt);
        if inline_override {
            target_prov.strip_charspans();
        }
        return Ok(target_prov);
    }
    Ok(ResolvedProv::default())
}

#[derive(Copy, Clone)]
struct GridRowCtx<'a> {
    self_ref: &'a str,
    label: &'static str,
    table_id: u32,
    row_block: usize,
    row: u16,
    data: &'a TableData,
    owner_prov: &'a [ProvenanceItem],
    media_time: Option<&'a MediaTimeRange>,
    furniture: Option<BoilerplateKind>,
}

fn emit_placed_cell(b: &mut Builder<'_>, rcx: GridRowCtx<'_>, cell: &PlacedCell) -> Result<(), PipestreamError> {
    b.push_raw(" ", rcx.self_ref)?;
    let c_start = b.pos();
    if !cell.text.is_empty() {
        b.push_raw(&cell.text, rcx.self_ref)?;
    }
    let c_end = b.pos();
    let c_span = Span::new(c_start, c_end);
    if !c_span.is_empty() {
        let _ = b.push_block(c_start, Block::TableCell, 0, Some(rcx.row_block), rcx.furniture);
        b.finish_last_block(c_end);
        let spec = CellProvSpec {
            bbox: cell.bbox.as_ref(),
            ref_str: cell.ref_str.as_deref(),
            ref_target: cell.ref_target,
            inline_override: cell.inline_override,
        };
        let pages = CellPageSources {
            row: Some(usize::from(rcx.row)),
            data: rcx.data,
            table_prov: rcx.owner_prov,
            target: None,
        };
        let c_prov = resolve_cell_prov(b, rcx.self_ref, spec, pages)?;
        record_prov_layout_boxes(&mut b.layout_boxes, rcx.self_ref, c_span, &cell.text, &cell.text, &c_prov)?;
        b.items.push(SeededItem {
            self_ref: cell.ref_str.clone().unwrap_or_else(|| rcx.self_ref.to_owned()),
            container_ref: cell.ref_str.as_ref().map(|_| rcx.self_ref.to_owned()),
            label: rcx.label,
            span: c_span,
            page: c_prov.page,
            pages: c_prov.pages,
            bbox: c_prov.bbox,
            bboxes: c_prov.bboxes,
            charspans: c_prov.charspans,
            cell: Some(CellCoord {
                table_id: rcx.table_id,
                row: cell.row_ix,
                col: cell.col_ix,
                row_span: cell.row_span,
                col_span: cell.col_span,
                column_header: cell.column_header,
                row_header: cell.row_header,
            }),
            media_time: rcx.media_time.cloned(),
            furniture: rcx.furniture.is_some(),
        });
        b.push_raw(" |", rcx.self_ref)?;
    } else {
        b.push_raw("|", rcx.self_ref)?;
    }
    let _ = b.tables.spans.push(c_span);
    b.tables.cells.push(TableCell {
        table_id: rcx.table_id,
        row_ix: cell.row_ix,
        col_ix: cell.col_ix,
        row_span: cell.row_span,
        col_span: cell.col_span,
        is_header: cell.column_header,
        align: cell.align,
    });
    Ok(())
}

fn emit_uncovered_slot(
    b: &mut Builder<'_>,
    self_ref: &str,
    data: &TableData,
    table_id: u32,
    r: u16,
    c: u16,
) -> Result<(), PipestreamError> {
    b.push_raw(" ", self_ref)?;
    let c_pos = b.pos();
    let c_span = Span::new(c_pos, c_pos);
    b.push_raw("|", self_ref)?;
    let align = data.column_aligns.get(usize::from(c)).copied().and_then(map_align).unwrap_or(ColumnAlign::None);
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
    Ok(())
}

fn emit_placed_grid(
    b: &mut Builder<'_>,
    self_ref: &str,
    label: &'static str,
    data: &TableData,
    resolved: &ResolvedTable,
    owner_prov: &[ProvenanceItem],
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let (nr, nc) = (resolved.num_rows, resolved.num_cols);
    let nc_usize = usize::from(nc);
    let table_id = b.tables.table_bounds.len() as u32;

    b.close_implicit_list();
    b.separate_block()?;
    let table_start = b.pos();
    let parent = b.materialize_containers(table_start);
    let table_block = b.push_block(table_start, Block::Table, 0, parent, cx.furniture);

    let mut cell_cursor = 0usize;
    let mut row_spans: Vec<(u32, u32)> = Vec::with_capacity(usize::from(nr));

    for r in 0..nr {
        if r > 0 {
            b.push_raw("\n\n", self_ref)?;
        }
        let row_start = b.pos();
        let row_block = b.push_block(row_start, Block::TableRow, 0, Some(table_block), cx.furniture);
        let rcx = GridRowCtx {
            self_ref,
            label,
            table_id,
            row_block,
            row: r,
            data,
            owner_prov,
            media_time: cx.media_time,
            furniture: cx.furniture,
        };

        b.push_raw("|", self_ref)?;
        let mut row_cells = 0usize;
        for c in 0..nc {
            if let Some(cell) = resolved.placed.get(cell_cursor).filter(|cell| cell.row_ix == r && cell.col_ix == c) {
                cell_cursor += 1;
                row_cells += 1;
                emit_placed_cell(b, rcx, cell)?;
            } else if !resolved.covered_bits.is_empty() {
                let flat = usize::from(r) * nc_usize + usize::from(c);
                if (resolved.covered_bits[flat / 64] >> (flat % 64)) & 1 == 0 {
                    row_cells += 1;
                    emit_uncovered_slot(b, self_ref, data, table_id, r, c)?;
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
    Ok(())
}

fn emit_unplaced_cells(
    b: &mut Builder<'_>,
    self_ref: &str,
    label: &'static str,
    unplaced: &[UnplacedCell],
    pages: CellPageSources<'_>,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    for ucell in unplaced {
        let spec = CellProvSpec {
            bbox: ucell.bbox.as_ref(),
            ref_str: ucell.ref_str.as_deref(),
            ref_target: ucell.ref_target,
            inline_override: ucell.inline_override,
        };
        let u_prov = resolve_cell_prov(b, self_ref, spec, pages)?;
        let item_ref = ucell.ref_str.as_deref().unwrap_or(self_ref);
        let _ = b.emit_leaf_block(
            LeafSpec {
                self_ref: item_ref,
                container_ref: Some(self_ref),
                label,
                raw_text: &ucell.text,
                kind: Block::Paragraph,
                depth: 0,
                prov: &u_prov,
            },
            WalkContext { page: u_prov.page.or(cx.page), ..cx },
        )?;
    }
    Ok(())
}

impl<'a> Builder<'a> {
    /// Walks unparented `captions` and `footnotes` across a `TableCell.ref` or
    /// `GraphCell.item_ref` subtree (`Text` or recursive `Group`), optionally
    /// restricting emission to nodes in `only` when overlapping `GraphData`
    /// targets share descendants.
    pub(super) fn walk_cell_subtree_attachments(
        &mut self,
        target: RefTarget,
        cx: WalkContext<'_>,
        only: Option<&BTreeSet<RefTarget>>,
    ) -> Result<(), PipestreamError> {
        let doc = self.doc;
        match target {
            RefTarget::Text(i) => {
                if let Some(v) = &doc.texts[i].variant {
                    let base = v.base();
                    let furn = furniture_kind(cx.furniture, base.content_layer, base.label);
                    let own_prov = resolve_own_prov(&doc.pages, &base.prov);
                    let time = extract_media_time(&base.track_sources, &base.prov, cx.media_time);
                    let sub_cx =
                        WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };
                    if only.is_none_or(|set| set.contains(&target)) {
                        self.walk_unparented_attachments(&base.self_ref, &base.captions, &base.footnotes, sub_cx)?;
                    }
                    for c in &base.children {
                        let ct = resolve_item_ref(doc, &base.self_ref, c)?;
                        self.walk_cell_subtree_attachments(ct, sub_cx, only)?;
                    }
                }
            }
            RefTarget::Group(i) => {
                let g = &doc.groups[i];
                let furn = furniture_kind(cx.furniture, g.content_layer, DocItemLabel::Unspecified);
                let time = extract_media_time(&g.track_sources, &[], cx.media_time);
                let sub_cx = WalkContext { page: cx.page, media_time: time.as_ref(), furniture: furn };
                for c in &g.children {
                    let ct = resolve_item_ref(doc, &g.self_ref, c)?;
                    self.walk_cell_subtree_attachments(ct, sub_cx, only)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub(super) fn emit_resolved_table(
    b: &mut Builder<'_>,
    spec: TableEmit<'_>,
) -> Result<BTreeSet<RefTarget>, PipestreamError> {
    let TableEmit { self_ref, label, data, resolved, owner_prov, cx } = spec;
    // Cell bboxes take their page from `cell_page`; the walk context page
    // is for the attachments walked below, never a cell bbox's frame.
    let owner_page = first_prov_page(owner_prov).map(|p| p as u32);

    let mut visited_refs = BTreeSet::new();
    for (&target, ref_str) in &resolved.refs {
        b.mark_subtree_visited(ref_str, target, None)?;
        visited_refs.insert(target);
    }
    if !resolved.placed.is_empty() {
        emit_placed_grid(b, self_ref, label, data, &resolved, owner_prov, cx)?;
    }
    let unplaced_pages = CellPageSources { row: None, data, table_prov: owner_prov, target: None };
    emit_unplaced_cells(b, self_ref, label, &resolved.unplaced, unplaced_pages, cx)?;
    let attach_cx = WalkContext { page: owner_page.or(cx.page), ..cx };
    for &target in &visited_refs {
        b.walk_cell_subtree_attachments(target, attach_cx, None)?;
    }
    Ok(visited_refs)
}
