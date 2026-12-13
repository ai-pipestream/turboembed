//! Rich `TableCell.ref` ownership claiming and `GraphData` (`GraphCell.item_ref`
//! and `GraphLink`) validation for `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::types::{GraphData, GraphLinkLabel, RawDocument};
use super::validate::{
    RefTarget, ValidationIndex, bad, parent_of, ref_name, resolve_item_ref, resolve_ref, validate_prov,
};

struct CellClaim<'a> {
    field_name: &'static str,
    root_ref: &'a str,
    claimed: &'a mut HashSet<RefTarget>,
    forbidden: Option<&'a HashSet<RefTarget>>,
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
    if let Some(cl) = claim.as_mut() {
        if cl.forbidden.is_some_and(|f| f.contains(&target)) {
            active.remove(&target);
            return Err(bad(
                owner_ref,
                format!("{} '{}' conflicts with TableCell.ref target '{}'", cl.field_name, cl.root_ref, raw_ref),
            ));
        }
        if !cl.claimed.insert(target) {
            active.remove(&target);
            let detail = if raw_ref == cl.root_ref {
                format!("duplicate {} '{}'", cl.field_name, cl.root_ref)
            } else {
                format!("duplicate {} '{}' (target '{}' already claimed)", cl.field_name, cl.root_ref, raw_ref)
            };
            return Err(bad(owner_ref, detail));
        }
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

fn collect_cell_target_with_claim(
    doc: &RawDocument,
    owner_ref: &str,
    raw_ref: &str,
    mut claim: Option<CellClaim<'_>>,
) -> Result<(RefTarget, String), PipestreamError> {
    let target = resolve_item_ref(doc, owner_ref, raw_ref)?;
    let mut active = BTreeSet::new();
    let mut parts = Vec::new();
    collect_cell_subtree_parts(doc, owner_ref, raw_ref, target, &mut active, &mut claim, &mut parts)?;
    Ok((target, parts.join(" ")))
}

/// Collects reading-order text across a pre-validated `GraphCell.item_ref`
/// target (`Text` or nested `Group` subtree).
pub(super) fn collect_cell_target_text(
    doc: &RawDocument,
    owner_ref: &str,
    raw_ref: &str,
) -> Result<(RefTarget, String), PipestreamError> {
    collect_cell_target_with_claim(doc, owner_ref, raw_ref, None)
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
    collect_cell_target_with_claim(
        doc,
        owner_ref,
        raw_ref,
        Some(CellClaim { field_name: "TableCell.ref", root_ref: raw_ref, claimed, forbidden: None }),
    )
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
                let (rt, txt) = collect_cell_target_with_claim(doc, self_ref, r, Some(claim))?;
                let unparented = !index.is_parented(rt) && !index.is_caption(rt) && !index.is_footnote(rt);
                if unparented {
                    let matches_owner = match parent_of(doc, rt).filter(|s| !s.is_empty()) {
                        Some(p) => resolve_ref(doc, r, p)? == owner_target,
                        None => true,
                    };
                    if matches_owner && *index.graph_owner.entry(rt).or_insert(owner_target) == owner_target {
                        index.extra_owned_edges.insert((owner_target, rt));
                    }
                }
                (Some(rt), Some(txt))
            }
            None => (None, None),
        };
        if ids.insert(cell.cell_id, cell_target).is_some() {
            return Err(bad(self_ref, format!("duplicate GraphCell cell_id {}", cell.cell_id)));
        }
        let has_inline = !trim_ws(&cell.text).is_empty() || !trim_ws(&cell.orig).is_empty();
        let max_chars = if has_inline {
            cell.text.chars().count().max(cell.orig.chars().count())
        } else {
            ref_text.as_deref().unwrap_or_default().chars().count()
        };
        if let Some(p) = &cell.prov {
            validate_prov(&doc.pages, self_ref, std::slice::from_ref(p), Some(max_chars))?;
        }
    }
    for link in &graph.links {
        let (Some(&src_t), Some(&dst_t)) = (ids.get(&link.source_cell_id), ids.get(&link.target_cell_id)) else {
            return Err(bad(
                self_ref,
                format!("GraphLink ({} -> {}) references unknown cell_id", link.source_cell_id, link.target_cell_id),
            ));
        };
        let pair = match link.label {
            GraphLinkLabel::ToValue => src_t.zip(dst_t),
            GraphLinkLabel::ToKey => dst_t.zip(src_t),
            GraphLinkLabel::Unspecified | GraphLinkLabel::ToParent | GraphLinkLabel::ToChild => None,
        };
        if let Some(kv) = pair {
            index.graph_kv_pairs.insert(kv);
        }
    }
    Ok(())
}
