//! Rich `TableCell.ref` ownership claiming, table cell span resolution, and
//! `GraphData` (`GraphCell.item_ref` and `GraphLink`) validation for
//! `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::prov::effective_text_and_orig;
use super::types::{GraphData, RawDocument, RawTableCell};
use super::validate::{
    RefTarget, ValidationIndex, bad, parent_of, ref_name, resolve_item_ref, resolve_ref, validate_prov,
};

struct CellClaim<'a> {
    field_name: &'static str,
    root_ref: &'a str,
    claimed: &'a mut HashSet<RefTarget>,
    forbidden: Option<&'a HashSet<RefTarget>>,
}

struct CellWalk<'a> {
    doc: &'a RawDocument,
    owner_ref: &'a str,
    active: BTreeSet<RefTarget>,
    claim: Option<CellClaim<'a>>,
    nodes: Vec<RefTarget>,
    parts: Vec<String>,
}

fn collect_cell_subtree_parts(
    walk: &mut CellWalk<'_>,
    raw_ref: &str,
    target: RefTarget,
) -> Result<(), PipestreamError> {
    if !walk.active.insert(target) {
        return Err(bad(
            raw_ref,
            format!("cycle detected in cell target '{raw_ref}' referenced by '{}'", walk.owner_ref),
        ));
    }
    if walk.active.len() > 128 {
        walk.active.remove(&target);
        return Err(bad(raw_ref, "cell target group nesting exceeds maximum depth 128"));
    }
    if let Some(cl) = walk.claim.as_mut() {
        if cl.forbidden.is_some_and(|f| f.contains(&target)) {
            walk.active.remove(&target);
            return Err(bad(
                walk.owner_ref,
                format!("{} '{}' conflicts with TableCell.ref target '{raw_ref}'", cl.field_name, cl.root_ref),
            ));
        }
        if !cl.claimed.insert(target) {
            walk.active.remove(&target);
            let detail = if raw_ref == cl.root_ref {
                format!("duplicate {} '{}'", cl.field_name, cl.root_ref)
            } else {
                format!("duplicate {} '{}' (target '{raw_ref}' already claimed)", cl.field_name, cl.root_ref)
            };
            return Err(bad(walk.owner_ref, detail));
        }
    }
    walk.nodes.push(target);
    let doc = walk.doc;
    let res = match target {
        RefTarget::Text(i) => {
            let Some(v) = &doc.texts[i].variant else {
                walk.active.remove(&target);
                return Err(bad(raw_ref, "BaseTextItem has no active item oneof variant"));
            };
            let base = v.base();
            let (eff_raw, _) = effective_text_and_orig(&base.text, &base.orig);
            let s = trim_ws(eff_raw);
            if !s.is_empty() {
                walk.parts.push(s.to_owned());
            }
            for c in &base.children {
                let ct = resolve_item_ref(doc, &base.self_ref, c)?;
                collect_cell_subtree_parts(walk, c, ct)?;
            }
            Ok(())
        }
        RefTarget::Group(i) => {
            let g = &doc.groups[i];
            for c in &g.children {
                let ct = resolve_item_ref(doc, &g.self_ref, c)?;
                collect_cell_subtree_parts(walk, c, ct)?;
            }
            Ok(())
        }
        _ => {
            Err(bad(raw_ref, format!("unsupported non-text/non-group cell target '{raw_ref}' in '{}'", walk.owner_ref)))
        }
    };
    walk.active.remove(&target);
    res
}

fn collect_cell_target_with_claim(
    doc: &RawDocument,
    owner_ref: &str,
    raw_ref: &str,
    claim: Option<CellClaim<'_>>,
) -> Result<(RefTarget, String, Vec<RefTarget>), PipestreamError> {
    let target = resolve_item_ref(doc, owner_ref, raw_ref)?;
    let mut walk = CellWalk { doc, owner_ref, active: BTreeSet::new(), claim, nodes: Vec::new(), parts: Vec::new() };
    collect_cell_subtree_parts(&mut walk, raw_ref, target)?;
    Ok((target, walk.parts.join(" "), walk.nodes))
}

/// Collects reading-order text across a pre-validated `GraphCell.item_ref`
/// target (`Text` or nested `Group` subtree).
pub(super) fn collect_cell_target_text(
    doc: &RawDocument,
    owner_ref: &str,
    raw_ref: &str,
) -> Result<(RefTarget, String), PipestreamError> {
    let (target, text, _) = collect_cell_target_with_claim(doc, owner_ref, raw_ref, None)?;
    Ok((target, text))
}

/// Validates `TableCell.ref` ownership (`target.parent == owner_target`),
/// collects reading-order text, and claims every node in `raw_ref`'s subtree.
pub(super) fn claim_table_cell_target(
    doc: &RawDocument,
    owner_ref: &str,
    owner_target: RefTarget,
    raw_ref: &str,
    index: &ValidationIndex,
    claimed: &mut HashSet<RefTarget>,
) -> Result<(RefTarget, String), PipestreamError> {
    let target = resolve_item_ref(doc, owner_ref, raw_ref)?;
    if let Some(p) = parent_of(doc, target).filter(|s| !s.is_empty()) {
        let pt = resolve_ref(doc, raw_ref, p)?;
        if pt != owner_target {
            return Err(bad(raw_ref, format!("cell target '{raw_ref}' declares parent '{p}', expected '{owner_ref}'")));
        }
    }
    if let Some(co) = index.child_owner_of(target)
        && co != owner_target
    {
        return Err(bad(
            raw_ref,
            format!("cell target '{raw_ref}' belongs to '{}', expected '{owner_ref}'", ref_name(doc, co)),
        ));
    }
    let (target, text, _) = collect_cell_target_with_claim(
        doc,
        owner_ref,
        raw_ref,
        Some(CellClaim { field_name: "TableCell.ref", root_ref: raw_ref, claimed, forbidden: None }),
    )?;
    Ok((target, text))
}

fn claim_unparented_graph_nodes(
    doc: &RawDocument,
    self_ref: &str,
    owner_target: RefTarget,
    raw_ref: &str,
    rt: RefTarget,
    nodes: &[RefTarget],
    index: &mut ValidationIndex,
) -> Result<(), PipestreamError> {
    for &node in nodes {
        if let Some(&prev) = index.graph_owner.get(&node)
            && prev != owner_target
        {
            return Err(bad(
                self_ref,
                format!(
                    "duplicate unparented GraphCell.item_ref '{raw_ref}' already claimed by '{}'",
                    ref_name(doc, prev)
                ),
            ));
        }
    }
    let unparented = !index.is_parented(rt) && !index.is_caption(rt) && !index.is_footnote(rt);
    if unparented {
        let matches_owner = match parent_of(doc, rt).filter(|s| !s.is_empty()) {
            Some(p) => resolve_ref(doc, raw_ref, p)? == owner_target,
            None => true,
        };
        if matches_owner {
            for &node in nodes {
                index.graph_owner.insert(node, owner_target);
            }
            index.extra_owned_edges.insert((owner_target, rt));
        }
    }
    Ok(())
}

pub(super) fn validate_graph(
    doc: &RawDocument,
    self_ref: &str,
    owner_target: RefTarget,
    graph: &GraphData,
    index: &mut ValidationIndex,
) -> Result<(), PipestreamError> {
    let mut ids: HashMap<i32, Option<RefTarget>> = HashMap::with_capacity(graph.cells.len());
    let mut local_claimed = HashSet::with_capacity(graph.cells.len());
    for cell in &graph.cells {
        let (cell_target, ref_text) = match cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
            Some(r) => {
                let claim = CellClaim {
                    field_name: "GraphCell.item_ref",
                    root_ref: r,
                    claimed: &mut local_claimed,
                    forbidden: Some(&index.claimed_table_targets),
                };
                let (rt, txt, nodes) = collect_cell_target_with_claim(doc, self_ref, r, Some(claim))?;
                claim_unparented_graph_nodes(doc, self_ref, owner_target, r, rt, &nodes, index)?;
                (Some(rt), Some(txt))
            }
            None => (None, None),
        };
        if ids.insert(cell.cell_id, cell_target).is_some() {
            return Err(bad(self_ref, format!("duplicate GraphCell cell_id {}", cell.cell_id)));
        }
        let (eff_text, eff_orig) = effective_text_and_orig(&cell.text, &cell.orig);
        let max_chars = if !eff_text.is_empty() {
            eff_text.chars().count().max(eff_orig.chars().count())
        } else if cell_target.is_some() {
            ref_text.as_deref().unwrap_or_default().chars().count()
        } else {
            cell.text.chars().count().max(cell.orig.chars().count())
        };
        if let Some(p) = &cell.prov {
            validate_prov(&doc.pages, self_ref, std::slice::from_ref(p), Some(max_chars))?;
        }
    }
    for link in &graph.links {
        if !ids.contains_key(&link.source_cell_id) || !ids.contains_key(&link.target_cell_id) {
            return Err(bad(
                self_ref,
                format!("GraphLink ({} -> {}) references unknown cell_id", link.source_cell_id, link.target_cell_id),
            ));
        }
    }
    Ok(())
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
            if end.checked_sub(start) != Some(raw_span) {
                return Err(bad(self_ref, format!("inconsistent {axis}_span {raw_span} vs start {start}..end {end}")));
            }
            raw_span
        }
        (true, false) => raw_span,
        (false, true) => end
            .checked_sub(start)
            .ok_or_else(|| bad(self_ref, format!("table cell {axis} range {start}..{end} overflows i32")))?,
        (false, false) => 1,
    };
    if !(1..=255).contains(&span_i32) {
        return Err(bad(self_ref, format!("invalid table cell {axis}_span {span_i32} (expected 1..=255)")));
    }
    Ok(span_i32 as u8)
}

/// Resolves a cell's `(row_span, col_span)` from its declared spans and end offsets.
pub(super) fn cell_spans(self_ref: &str, raw: &RawTableCell) -> Result<(u8, u8), PipestreamError> {
    let (sr, sc) = (raw.start_row_offset_idx, raw.start_col_offset_idx);
    Ok((
        resolve_span_dim(self_ref, "row", sr, raw.row_span, raw.has_row_span, raw.end_row_offset_idx, raw.has_end_row)?,
        resolve_span_dim(self_ref, "col", sc, raw.col_span, raw.has_col_span, raw.end_col_offset_idx, raw.has_end_col)?,
    ))
}
