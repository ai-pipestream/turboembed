//! `GraphData` cell resolution and `KeyValueItem` / `FormItem` graph layout
//! emission into `turbo:key-value-pairs`.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};

use turbo_analysis_layers::Block;

use super::PipestreamError;
use super::convert::{Builder, LeafSpec, WalkContext};
use super::convert_kv::{KvEmit, checkbox_state_text, emit_kv_pair, walk_field_children};
use super::convert_tables::trim_ws;
use super::prov::{
    ResolvedProv, effective_text_and_orig, extract_media_time, furniture_kind, has_boxed_nonempty_charspan,
    resolve_cell_target_prov, resolve_own_prov, resolve_text_prov,
};
use super::types::{DocItemLabel, GraphCell, GraphData, GraphLinkLabel, KeyValueItem, ProvenanceItem};
use super::validate::{RefTarget, collect_cell_target_text, resolve_item_ref};

struct ResolvedGraphCell<'a> {
    raw_ref: Option<&'a str>,
    target: Option<RefTarget>,
    owned_target: bool,
    delegated_target: bool,
    has_cell_prov: bool,
    has_override: bool,
    raw_text: Cow<'a, str>,
    prov: ResolvedProv,
}

impl ResolvedGraphCell<'_> {
    fn has_external_target(&self) -> bool {
        self.target.is_some() && !self.owned_target
    }

    fn is_graph_rendered_target(&self) -> bool {
        self.owned_target || self.delegated_target
    }
}

fn resolve_graph_cell<'a>(
    b: &Builder<'a>,
    owner_ref: &str,
    owner_target: RefTarget,
    cell: &'a GraphCell,
) -> Result<ResolvedGraphCell<'a>, PipestreamError> {
    let doc = b.doc;
    let (inline_raw, inline_orig) = effective_text_and_orig(&cell.text, &cell.orig);
    let has_inline = !inline_raw.is_empty();
    let ref_info = match cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
        Some(r) => {
            let (rt, txt) = collect_cell_target_text(doc, owner_ref, r)?;
            Some((r, rt, txt))
        }
        None => None,
    };
    let owned_target = ref_info.as_ref().is_some_and(|(_, rt, _)| b.index.is_graph_cell_owner(owner_target, *rt));
    let delegated_target = ref_info.as_ref().is_some_and(|(_, rt, _)| !owned_target && b.plan.is_delegated(*rt));
    let mut strip_cs = false;
    let raw_text = if has_inline {
        Cow::Borrowed(inline_raw)
    } else if let Some((_, rt, txt)) = &ref_info {
        if !txt.is_empty() {
            Cow::Owned(txt.clone())
        } else if let RefTarget::Text(i) = *rt
            && let Some(fb) = doc.texts[i]
                .variant
                .as_ref()
                .filter(|v| v.base().children.is_empty())
                .and_then(|v| checkbox_state_text(v.base().label))
        {
            strip_cs = true;
            Cow::Borrowed(fb)
        } else {
            Cow::Borrowed("")
        }
    } else {
        Cow::Borrowed("")
    };
    let inline_overrides_target = has_inline && ref_info.as_ref().is_none_or(|(_, _, txt)| trim_ws(inline_raw) != txt);
    let prov = if let Some(p) = &cell.prov {
        let mut rp = if has_inline {
            resolve_text_prov(&doc.pages, std::slice::from_ref(p), inline_raw, inline_orig)
        } else {
            resolve_text_prov(&doc.pages, std::slice::from_ref(p), &raw_text, "")
        };
        if strip_cs {
            rp.strip_charspans();
        }
        rp
    } else if let Some((_, rt, _)) = &ref_info {
        let mut target_prov = resolve_cell_target_prov(doc, *rt);
        if inline_overrides_target || strip_cs {
            target_prov.strip_charspans();
        }
        target_prov
    } else {
        ResolvedProv::default()
    };
    Ok(ResolvedGraphCell {
        raw_ref: ref_info.as_ref().map(|(r, _, _)| *r),
        target: ref_info.as_ref().map(|(_, rt, _)| *rt),
        owned_target,
        delegated_target,
        has_cell_prov: cell.prov.is_some(),
        has_override: inline_overrides_target || cell.prov.is_some(),
        raw_text,
        prov,
    })
}

pub(super) fn collect_graph_pairs(graph: &GraphData) -> Vec<(usize, usize)> {
    let mut id_to_idx = HashMap::with_capacity(graph.cells.len());
    for (idx, cell) in graph.cells.iter().enumerate() {
        id_to_idx.insert(cell.cell_id, idx);
    }
    let mut pairs = Vec::with_capacity(graph.links.len());
    let mut seen_pairs = HashSet::with_capacity(graph.links.len());
    for link in &graph.links {
        let pair = match link.label {
            GraphLinkLabel::ToValue => Some((id_to_idx[&link.source_cell_id], id_to_idx[&link.target_cell_id])),
            GraphLinkLabel::ToKey => Some((id_to_idx[&link.target_cell_id], id_to_idx[&link.source_cell_id])),
            GraphLinkLabel::Unspecified | GraphLinkLabel::ToParent | GraphLinkLabel::ToChild => None,
        };
        if let Some(p) = pair
            && seen_pairs.insert(p)
        {
            pairs.push(p);
        }
    }
    pairs
}

fn mark_cell_visited(
    b: &mut Builder<'_>,
    cell: &ResolvedGraphCell<'_>,
    idx: usize,
    cell_visited: &mut [bool],
    rendered_refs: &mut BTreeSet<RefTarget>,
    attachments_todo: &mut Vec<(RefTarget, BTreeSet<RefTarget>)>,
) -> Result<(), PipestreamError> {
    if !cell_visited[idx] {
        cell_visited[idx] = true;
        if cell.is_graph_rendered_target()
            && let (Some(r), Some(rt)) = (cell.raw_ref, cell.target)
        {
            let mut newly_visited = BTreeSet::new();
            b.mark_subtree_visited(r, rt, Some(&mut newly_visited))?;
            if !newly_visited.is_empty() {
                attachments_todo.push((rt, newly_visited));
            }
            if cell.owned_target {
                rendered_refs.insert(rt);
            }
        }
    }
    Ok(())
}

fn claim_subtree_boxes(
    b: &mut Builder<'_>,
    target: RefTarget,
    active: &mut BTreeSet<RefTarget>,
    all_fresh: &mut bool,
    stripped_boxed_charspan: &mut bool,
    mut unclaimed_provs: Option<&mut Vec<ProvenanceItem>>,
) {
    if !active.insert(target) || active.len() > 128 {
        active.remove(&target);
        return;
    }
    let fresh = b.claim_node_box(target);
    if !fresh {
        *all_fresh = false;
    }
    let doc = b.doc;
    match target {
        RefTarget::Text(i) => {
            if let Some(v) = &doc.texts[i].variant {
                let base = v.base();
                if fresh && let Some(out) = unclaimed_provs.as_deref_mut() {
                    for p in &base.prov {
                        *stripped_boxed_charspan |= has_boxed_nonempty_charspan(p);
                        let mut stripped = p.clone();
                        stripped.charspan = None;
                        out.push(stripped);
                    }
                }
                for c in &base.children {
                    if let Ok(ct) = resolve_item_ref(doc, &base.self_ref, c) {
                        claim_subtree_boxes(
                            b,
                            ct,
                            active,
                            all_fresh,
                            stripped_boxed_charspan,
                            unclaimed_provs.as_deref_mut(),
                        );
                    }
                }
            }
        }
        RefTarget::Group(i) => {
            let g = &doc.groups[i];
            for c in &g.children {
                if let Ok(ct) = resolve_item_ref(doc, &g.self_ref, c) {
                    claim_subtree_boxes(
                        b,
                        ct,
                        active,
                        all_fresh,
                        stripped_boxed_charspan,
                        unclaimed_provs.as_deref_mut(),
                    );
                }
            }
        }
        _ => {}
    }
    active.remove(&target);
}

impl Builder<'_> {
    /// Claims `LayoutBoxes` emission across every node in `target`'s subtree so
    /// overlapping `Group` and descendant `Text` cell references never emit the
    /// same bounding box twice.
    pub(super) fn claim_target_boxes(&mut self, target: RefTarget) -> bool {
        let mut active = BTreeSet::new();
        let mut all_fresh = true;
        let mut stripped_boxed_charspan = false;
        claim_subtree_boxes(self, target, &mut active, &mut all_fresh, &mut stripped_boxed_charspan, None);
        all_fresh
    }
}

fn select_cell_prov<'p>(
    b: &mut Builder<'_>,
    cell: &'p ResolvedGraphCell<'_>,
    idx: usize,
    cell_box_claimed: &mut [bool],
    stripped_slot: &'p mut ResolvedProv,
) -> &'p ResolvedProv {
    if std::mem::replace(&mut cell_box_claimed[idx], true) {
        *stripped_slot = cell.prov.without_boxes();
        return stripped_slot;
    }
    match (cell.has_cell_prov, cell.target) {
        (false, Some(rt)) => {
            let mut active = BTreeSet::new();
            let mut all_fresh = true;
            let mut stripped_boxed_charspan = false;
            let mut unclaimed = Vec::new();
            claim_subtree_boxes(b, rt, &mut active, &mut all_fresh, &mut stripped_boxed_charspan, Some(&mut unclaimed));
            if all_fresh {
                return &cell.prov;
            }
            if !unclaimed.is_empty() {
                *stripped_slot = resolve_own_prov(&b.doc.pages, &unclaimed);
                stripped_slot.remap_cleared_charspan = stripped_boxed_charspan;
            } else {
                *stripped_slot = cell.prov.without_boxes();
            }
            stripped_slot
        }
        (true, Some(rt)) => {
            let _ = b.claim_target_boxes(rt);
            &cell.prov
        }
        (_, None) => &cell.prov,
    }
}

fn emit_graph_data(
    b: &mut Builder<'_>,
    owner_ref: &str,
    owner_target: RefTarget,
    label: &'static str,
    graph: &GraphData,
    cx: WalkContext<'_>,
    child_targets: &BTreeSet<RefTarget>,
) -> Result<BTreeSet<RefTarget>, PipestreamError> {
    let cells: Vec<ResolvedGraphCell<'_>> = graph
        .cells
        .iter()
        .map(|cell| resolve_graph_cell(b, owner_ref, owner_target, cell))
        .collect::<Result<Vec<_>, _>>()?;
    let pairs = collect_graph_pairs(graph);
    let mut used = vec![false; cells.len()];
    let mut cell_visited = vec![false; cells.len()];
    let mut cell_box_claimed = vec![false; cells.len()];
    let mut rendered_refs = BTreeSet::new();

    for (ki, vi) in pairs {
        let kc = &cells[ki];
        let vc = &cells[vi];
        if trim_ws(&kc.raw_text).is_empty() {
            continue;
        }
        used[ki] = true;
        used[vi] = true;
        if kc.has_external_target()
            && vc.has_external_target()
            && let (Some(kt), Some(vt)) = (kc.target, vc.target)
            && (b.plan.is_hierarchy_pair(kt, vt)
                || (!kc.has_override && !vc.has_override && !b.claim_ext_graph_pair(kt, vt)))
        {
            continue;
        }
        let mut attachments = Vec::new();
        mark_cell_visited(b, kc, ki, &mut cell_visited, &mut rendered_refs, &mut attachments)?;
        mark_cell_visited(b, vc, vi, &mut cell_visited, &mut rendered_refs, &mut attachments)?;
        let (mut k_stripped, mut v_stripped) = (ResolvedProv::default(), ResolvedProv::default());
        let k_prov = select_cell_prov(b, kc, ki, &mut cell_box_claimed, &mut k_stripped);
        let v_prov = select_cell_prov(b, vc, vi, &mut cell_box_claimed, &mut v_stripped);
        emit_kv_pair(
            b,
            KvEmit {
                owner_ref,
                key_ref: kc.raw_ref.filter(|_| kc.is_graph_rendered_target()).unwrap_or(owner_ref),
                val_ref: vc.raw_ref.filter(|_| vc.is_graph_rendered_target()).unwrap_or(owner_ref),
                label,
                key_text: &kc.raw_text,
                val_text: &vc.raw_text,
                key_prov: k_prov,
                val_prov: v_prov,
                media_time: cx.media_time,
                furniture: cx.furniture,
            },
        )?;
        for (rt, newly_visited) in attachments {
            b.walk_cell_subtree_attachments(rt, cx, Some(&newly_visited))?;
        }
    }

    for (i, rc) in cells.iter().enumerate() {
        if used[i] || rc.has_external_target() || rc.target.is_some_and(|rt| child_targets.contains(&rt)) {
            continue;
        }
        let mut attachments = Vec::new();
        mark_cell_visited(b, rc, i, &mut cell_visited, &mut rendered_refs, &mut attachments)?;
        if !trim_ws(&rc.raw_text).is_empty() {
            let c_ref = rc.raw_ref.filter(|_| rc.owned_target).unwrap_or(owner_ref);
            let mut stripped = ResolvedProv::default();
            let c_prov = select_cell_prov(b, rc, i, &mut cell_box_claimed, &mut stripped);
            b.emit_leaf_block(
                LeafSpec {
                    self_ref: c_ref,
                    container_ref: (c_ref != owner_ref).then_some(owner_ref),
                    label,
                    raw_text: &rc.raw_text,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: c_prov,
                },
                WalkContext { page: c_prov.page.or(cx.page), ..cx },
            )?;
        }
        for (rt, newly_visited) in attachments {
            b.walk_cell_subtree_attachments(rt, cx, Some(&newly_visited))?;
        }
    }
    Ok(rendered_refs)
}

pub(super) fn emit_kv_item(
    b: &mut Builder<'_>,
    owner_target: RefTarget,
    kv: &KeyValueItem,
    default_label: &'static str,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let label = if kv.label == DocItemLabel::Unspecified { default_label } else { kv.label.as_str() };
    let furn = furniture_kind(cx.furniture, kv.content_layer, kv.label);
    let own_prov = resolve_own_prov(&b.doc.pages, &kv.prov);
    let time = extract_media_time(&kv.track_sources, &kv.prov, cx.media_time);
    let child_targets: BTreeSet<RefTarget> =
        kv.children.iter().filter_map(|r| resolve_item_ref(b.doc, &kv.self_ref, r).ok()).collect();
    let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };
    let rendered = match &kv.graph {
        Some(g) => emit_graph_data(b, &kv.self_ref, owner_target, label, g, child_cx, &child_targets)?,
        None => BTreeSet::new(),
    };
    walk_field_children(b, &kv.self_ref, None, &kv.children, &rendered, child_cx)?;
    b.walk_unparented_attachments(&kv.self_ref, &kv.captions, &kv.footnotes, child_cx)
}
