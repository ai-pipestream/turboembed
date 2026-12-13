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
    ResolvedProv, extract_media_time, furniture_kind, resolve_cell_target_prov, resolve_own_prov, resolve_text_prov,
};
use super::types::{DocItemLabel, GraphCell, GraphData, GraphLinkLabel, KeyValueItem};
use super::validate::{RefTarget, collect_cell_target_text, resolve_item_ref};

struct ResolvedGraphCell<'a> {
    raw_ref: Option<&'a str>,
    target: Option<RefTarget>,
    owned_target: bool,
    raw_text: Cow<'a, str>,
    prov: ResolvedProv,
}

impl ResolvedGraphCell<'_> {
    fn has_external_target(&self) -> bool {
        self.target.is_some() && !self.owned_target
    }
}

fn resolve_graph_cell<'a>(
    b: &Builder<'a>,
    owner_ref: &str,
    owner_target: RefTarget,
    cell: &'a GraphCell,
    base_page: Option<u32>,
) -> Result<ResolvedGraphCell<'a>, PipestreamError> {
    let doc = b.doc;
    let has_inline = !trim_ws(&cell.text).is_empty() || !trim_ws(&cell.orig).is_empty();
    let inline_raw = if !trim_ws(&cell.text).is_empty() { cell.text.as_str() } else { cell.orig.as_str() };
    let ref_info = match cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
        Some(r) => {
            let (rt, txt) = collect_cell_target_text(doc, owner_ref, r)?;
            Some((r, rt, txt))
        }
        None => None,
    };
    let owned_target = ref_info.as_ref().is_some_and(|(_, rt, _)| b.index.is_graph_cell_owner(owner_target, *rt));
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
    let prov = if let Some(p) = &cell.prov {
        let mut rp = if has_inline {
            resolve_text_prov(&doc.pages, std::slice::from_ref(p), &cell.text, &cell.orig, base_page)
        } else {
            resolve_text_prov(&doc.pages, std::slice::from_ref(p), &raw_text, "", base_page)
        };
        if strip_cs {
            rp.strip_charspans();
        }
        rp
    } else if let Some((_, rt, _)) = &ref_info {
        let mut target_prov = resolve_cell_target_prov(doc, *rt, base_page);
        if has_inline || strip_cs {
            target_prov.strip_charspans();
        }
        target_prov
    } else {
        ResolvedProv::page_only(base_page)
    };
    Ok(ResolvedGraphCell {
        raw_ref: ref_info.as_ref().map(|(r, _, _)| *r),
        target: ref_info.as_ref().map(|(_, rt, _)| *rt),
        owned_target,
        raw_text,
        prov,
    })
}

fn collect_graph_pairs(graph: &GraphData) -> Vec<(usize, usize)> {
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
) -> Result<(), PipestreamError> {
    if !cell_visited[idx] {
        cell_visited[idx] = true;
        if cell.owned_target
            && let (Some(r), Some(rt)) = (cell.raw_ref, cell.target)
        {
            b.mark_subtree_visited(r, rt)?;
            rendered_refs.insert(rt);
        }
    }
    Ok(())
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
        .map(|cell| resolve_graph_cell(b, owner_ref, owner_target, cell, cx.page))
        .collect::<Result<Vec<_>, _>>()?;
    let pairs = collect_graph_pairs(graph);
    let mut used = vec![false; cells.len()];
    let mut cell_visited = vec![false; cells.len()];
    let mut rendered_refs = BTreeSet::new();

    for (ki, vi) in pairs {
        let kc = &cells[ki];
        let vc = &cells[vi];
        if trim_ws(&kc.raw_text).is_empty() {
            continue;
        }
        used[ki] = true;
        used[vi] = true;
        if kc.has_external_target() && vc.has_external_target() {
            continue;
        }
        mark_cell_visited(b, kc, ki, &mut cell_visited, &mut rendered_refs)?;
        mark_cell_visited(b, vc, vi, &mut cell_visited, &mut rendered_refs)?;
        emit_kv_pair(
            b,
            KvEmit {
                owner_ref,
                key_ref: kc.raw_ref.filter(|_| kc.owned_target).unwrap_or(owner_ref),
                val_ref: vc.raw_ref.filter(|_| vc.owned_target).unwrap_or(owner_ref),
                label,
                key_text: &kc.raw_text,
                val_text: &vc.raw_text,
                key_prov: &kc.prov,
                val_prov: &vc.prov,
                media_time: cx.media_time,
                furniture: cx.furniture,
            },
        )?;
    }

    for (i, rc) in cells.iter().enumerate() {
        if used[i] || rc.has_external_target() || rc.target.is_some_and(|rt| child_targets.contains(&rt)) {
            continue;
        }
        mark_cell_visited(b, rc, i, &mut cell_visited, &mut rendered_refs)?;
        if !trim_ws(&rc.raw_text).is_empty() {
            let c_ref = rc.raw_ref.filter(|_| rc.owned_target).unwrap_or(owner_ref);
            b.emit_leaf_block(
                LeafSpec {
                    self_ref: c_ref,
                    container_ref: (c_ref != owner_ref).then_some(owner_ref),
                    label,
                    raw_text: &rc.raw_text,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: &rc.prov,
                },
                WalkContext { page: rc.prov.page, ..cx },
            )?;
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
    let own_prov = resolve_own_prov(&b.doc.pages, &kv.prov, cx.page);
    let time = extract_media_time(&kv.track_sources, &kv.prov, cx.media_time);
    let child_targets: BTreeSet<RefTarget> =
        kv.children.iter().filter_map(|r| resolve_item_ref(b.doc, &kv.self_ref, r).ok()).collect();
    let child_cx = WalkContext { page: own_prov.page, media_time: time.as_ref(), furniture: furn };
    let rendered = match &kv.graph {
        Some(g) => emit_graph_data(b, &kv.self_ref, owner_target, label, g, child_cx, &child_targets)?,
        None => BTreeSet::new(),
    };
    walk_field_children(b, &kv.self_ref, None, &kv.children, &rendered, child_cx)?;
    b.walk_unparented_attachments(&kv.self_ref, &kv.captions, &kv.footnotes, child_cx)
}
