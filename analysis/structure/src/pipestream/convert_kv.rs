//! Key-value and form extraction into `turbo:key-value-pairs` (`KeyValuePairs`)
//! from `KeyValueItem`, `FormItem`, `FieldItem`, and paired `FieldHeading` /
//! `FieldValue` children inside `FieldRegionItem` and form groups.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, BoilerplateKind, KeyValuePair};

use super::PipestreamError;
use super::convert::{
    Builder, InheritedProv, LeafSpec, WalkContext, extract_media_time, furniture_kind, normalize_prov_slice,
};
use super::convert_tables::trim_ws;
use super::locate::{MediaTimeRange, SeededItem};
use super::types::{
    DocItemLabel, FieldItem, GraphCell, GraphData, GraphLinkLabel, KeyValueItem, RawDocument, TextVariant,
};
use super::validate::{RefTarget, resolve_item_ref};

pub(super) struct KvEmit<'a> {
    pub(super) owner_ref: &'a str,
    pub(super) key_ref: &'a str,
    pub(super) val_ref: &'a str,
    pub(super) label: &'static str,
    pub(super) key_text: &'a str,
    pub(super) val_text: &'a str,
    pub(super) key_prov: InheritedProv,
    pub(super) val_prov: InheritedProv,
    pub(super) media_time: Option<&'a MediaTimeRange>,
    pub(super) furniture: Option<BoilerplateKind>,
}

pub(super) fn emit_kv_pair(b: &mut Builder<'_>, kv: KvEmit<'_>) -> Result<(), PipestreamError> {
    let key_text = trim_ws(kv.key_text);
    let val_text = trim_ws(kv.val_text);
    if key_text.is_empty() {
        if !val_text.is_empty() {
            b.emit_leaf_block(
                LeafSpec {
                    self_ref: kv.val_ref,
                    container_ref: (kv.val_ref != kv.owner_ref).then_some(kv.owner_ref),
                    label: kv.label,
                    raw_text: val_text,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                WalkContext { prov: kv.val_prov, media_time: kv.media_time, furniture: kv.furniture },
            )?;
        }
        return Ok(());
    }

    b.close_implicit_list();
    b.separate_block()?;
    let k_start = b.pos();
    let parent = b.materialize_containers(k_start, kv.furniture);
    let block_ix = b.push_block(k_start, Block::Paragraph, 0, parent, kv.furniture);

    b.push_raw(key_text, kv.owner_ref)?;
    let k_end = b.pos();
    let k_span = Span::new(k_start, k_end);
    b.record_layout_box(k_span, kv.key_prov.0, kv.key_prov.1);
    b.items.push(SeededItem {
        self_ref: kv.key_ref.to_owned(),
        container_ref: (kv.key_ref != kv.owner_ref).then(|| kv.owner_ref.to_owned()),
        label: kv.label,
        span: k_span,
        page: kv.key_prov.0,
        bbox: kv.key_prov.1,
        cell: None,
        media_time: kv.media_time.cloned(),
        furniture: kv.furniture.is_some(),
    });

    b.push_raw(":", kv.owner_ref)?;
    let sep_span = Span::new(k_end, k_end + 1);

    let v_span = if !val_text.is_empty() {
        b.push_raw(" ", kv.owner_ref)?;
        let v_start = b.pos();
        b.push_raw(val_text, kv.owner_ref)?;
        let v_end = b.pos();
        let vs = Span::new(v_start, v_end);
        b.record_layout_box(vs, kv.val_prov.0, kv.val_prov.1);
        b.items.push(SeededItem {
            self_ref: kv.val_ref.to_owned(),
            container_ref: (kv.val_ref != kv.owner_ref).then(|| kv.owner_ref.to_owned()),
            label: kv.label,
            span: vs,
            page: kv.val_prov.0,
            bbox: kv.val_prov.1,
            cell: None,
            media_time: kv.media_time.cloned(),
            furniture: kv.furniture.is_some(),
        });
        vs
    } else {
        let p = b.pos();
        Span::new(p, p)
    };

    let env_end = b.pos();
    let env_span = Span::new(k_start, env_end);
    b.set_block_end(block_ix, env_end);
    b.extend_ancestors(parent, env_end);
    let _ = b.kv_pairs.spans.push(env_span);
    b.kv_pairs.pairs.push(KeyValuePair { key: k_span, value: v_span, separator: sep_span });
    Ok(())
}

fn graph_cell_text<'a>(doc: &'a RawDocument, owner_ref: &str, cell: &'a GraphCell) -> &'a str {
    let direct = trim_ws(if !cell.text.is_empty() { &cell.text } else { &cell.orig });
    if !direct.is_empty() {
        return direct;
    }
    if let Some(r) = cell.item_ref.as_deref().filter(|s| !s.is_empty())
        && let Ok(RefTarget::Text(ti)) = resolve_item_ref(doc, owner_ref, r)
        && let Some(v) = &doc.texts[ti].variant
    {
        let base = v.base();
        return trim_ws(if !base.text.is_empty() { &base.text } else { &base.orig });
    }
    ""
}

fn emit_graph_data(
    b: &mut Builder<'_>,
    owner_ref: &str,
    label: &'static str,
    graph: &GraphData,
    cx: WalkContext<'_>,
    child_targets: &BTreeSet<RefTarget>,
) -> Result<BTreeSet<RefTarget>, PipestreamError> {
    let WalkContext { prov: base_prov, media_time, furniture } = cx;
    let mut id_to_idx = BTreeMap::new();
    for (idx, cell) in graph.cells.iter().enumerate() {
        id_to_idx.insert(cell.cell_id, idx);
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen_pairs = BTreeSet::new();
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

    let mut used = vec![false; graph.cells.len()];
    let mut rendered_refs = BTreeSet::new();
    for (ki, vi) in pairs {
        let kc = &graph.cells[ki];
        let vc = &graph.cells[vi];
        let k_text = graph_cell_text(b.doc, owner_ref, kc);
        let v_text = graph_cell_text(b.doc, owner_ref, vc);
        if k_text.is_empty() {
            continue;
        }
        used[ki] = true;
        used[vi] = true;
        let k_ref = kc.item_ref.as_deref().filter(|s| !s.is_empty()).unwrap_or(owner_ref);
        let v_ref = vc.item_ref.as_deref().filter(|s| !s.is_empty()).unwrap_or(owner_ref);
        if let Some(r) = kc.item_ref.as_deref().filter(|s| !s.is_empty()) {
            rendered_refs.insert(resolve_item_ref(b.doc, owner_ref, r)?);
        }
        if let Some(r) = vc.item_ref.as_deref().filter(|s| !s.is_empty()) {
            rendered_refs.insert(resolve_item_ref(b.doc, owner_ref, r)?);
        }
        let k_prov = kc
            .prov
            .as_ref()
            .map(|p| normalize_prov_slice(&b.doc.pages, std::slice::from_ref(p), base_prov))
            .unwrap_or(base_prov);
        let v_prov = vc
            .prov
            .as_ref()
            .map(|p| normalize_prov_slice(&b.doc.pages, std::slice::from_ref(p), base_prov))
            .unwrap_or(base_prov);
        emit_kv_pair(
            b,
            KvEmit {
                owner_ref,
                key_ref: k_ref,
                val_ref: v_ref,
                label,
                key_text: k_text,
                val_text: v_text,
                key_prov: k_prov,
                val_prov: v_prov,
                media_time,
                furniture,
            },
        )?;
    }

    for (i, cell) in graph.cells.iter().enumerate() {
        if used[i] {
            continue;
        }
        if let Some(r) = cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
            let rt = resolve_item_ref(b.doc, owner_ref, r)?;
            if child_targets.contains(&rt) {
                continue;
            }
        }
        let txt = graph_cell_text(b.doc, owner_ref, cell);
        if !txt.is_empty() {
            let c_ref = cell.item_ref.as_deref().filter(|s| !s.is_empty()).unwrap_or(owner_ref);
            let c_prov = cell
                .prov
                .as_ref()
                .map(|p| normalize_prov_slice(&b.doc.pages, std::slice::from_ref(p), base_prov))
                .unwrap_or(base_prov);
            b.emit_leaf_block(
                LeafSpec {
                    self_ref: c_ref,
                    container_ref: (c_ref != owner_ref).then_some(owner_ref),
                    label,
                    raw_text: txt,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                WalkContext { prov: c_prov, media_time, furniture },
            )?;
        }
    }
    Ok(rendered_refs)
}

pub(super) fn emit_kv_item(
    b: &mut Builder<'_>,
    kv: &KeyValueItem,
    default_label: &'static str,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let label = if kv.label == DocItemLabel::Unspecified { default_label } else { kv.label.as_str() };
    let furn = furniture_kind(cx.furniture, kv.content_layer, kv.label);
    let prov = normalize_prov_slice(&b.doc.pages, &kv.prov, cx.prov);
    let time = extract_media_time(&kv.track_sources, &kv.prov, cx.media_time);
    let child_targets: BTreeSet<RefTarget> =
        kv.children.iter().filter_map(|r| resolve_item_ref(b.doc, &kv.self_ref, r).ok()).collect();
    let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };
    let rendered = match &kv.graph {
        Some(g) => emit_graph_data(b, &kv.self_ref, label, g, child_cx, &child_targets)?,
        None => BTreeSet::new(),
    };
    walk_field_children(b, &kv.self_ref, &kv.children, &rendered, child_cx)?;
    b.walk_unparented_attachments(&kv.self_ref, &kv.captions, &kv.footnotes, child_cx)
}

fn as_field_key_leaf(b: &Builder<'_>, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if b.index.caption_targets.contains(&t) || b.index.footnote_targets.contains(&t) {
        return None;
    }
    let v = b.doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty() {
        return None;
    }
    let is_key = matches!(v, TextVariant::FieldHeading { .. })
        || matches!(base.label, DocItemLabel::FieldHeading | DocItemLabel::FieldKey);
    let txt = trim_ws(if !base.text.is_empty() { &base.text } else { &base.orig });
    (is_key && !txt.is_empty()).then_some(i)
}

fn as_field_val_leaf(b: &Builder<'_>, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if b.index.caption_targets.contains(&t) || b.index.footnote_targets.contains(&t) {
        return None;
    }
    let v = b.doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty() {
        return None;
    }
    let is_val = matches!(v, TextVariant::FieldValue { .. })
        || matches!(base.label, DocItemLabel::FieldValue | DocItemLabel::EmptyValue);
    is_val.then_some(i)
}

/// Walks children of a `FieldRegionItem`, `FieldItem`, `FormArea`, `KeyValueArea`,
/// `KeyValueItem`, or `FormItem`, pairing adjacent `(FieldHeading|FieldKey, FieldValue)`
/// leaf siblings into `KeyValuePairs`.
pub(super) fn walk_field_children(
    b: &mut Builder<'_>,
    owner_ref: &str,
    children: &[String],
    skip_rendered: &BTreeSet<RefTarget>,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let mut i = 0usize;
    while i < children.len() {
        let ct = resolve_item_ref(b.doc, owner_ref, &children[i])?;
        if skip_rendered.contains(&ct) {
            b.mark_subtree_visited(&children[i], ct)?;
            i += 1;
            continue;
        }
        if let Some(next_raw) = children.get(i + 1) {
            let nt = resolve_item_ref(b.doc, owner_ref, next_raw)?;
            if !skip_rendered.contains(&nt)
                && let (Some(ki), Some(vi)) = (as_field_key_leaf(b, ct), as_field_val_leaf(b, nt))
            {
                b.mark_visited(&children[i], ct)?;
                b.mark_visited(next_raw, nt)?;
                let kb = b.doc.texts[ki].variant.as_ref().expect("validated").base();
                let vb = b.doc.texts[vi].variant.as_ref().expect("validated").base();
                let k_txt = if !kb.text.is_empty() { &kb.text } else { &kb.orig };
                let v_txt = if !vb.text.is_empty() { &vb.text } else { &vb.orig };
                let furn = furniture_kind(cx.furniture, kb.content_layer, kb.label)
                    .or_else(|| furniture_kind(cx.furniture, vb.content_layer, vb.label));
                let k_prov = normalize_prov_slice(&b.doc.pages, &kb.prov, cx.prov);
                let v_prov = normalize_prov_slice(&b.doc.pages, &vb.prov, cx.prov);
                let time = extract_media_time(&kb.track_sources, &kb.prov, cx.media_time);
                emit_kv_pair(
                    b,
                    KvEmit {
                        owner_ref,
                        key_ref: &kb.self_ref,
                        val_ref: &vb.self_ref,
                        label: "field_item",
                        key_text: k_txt,
                        val_text: v_txt,
                        key_prov: k_prov,
                        val_prov: v_prov,
                        media_time: time.as_ref(),
                        furniture: furn,
                    },
                )?;
                i += 2;
                continue;
            }
        }
        b.walk_target(&children[i], ct, cx)?;
        i += 1;
    }
    Ok(())
}

pub(super) fn emit_field_item(b: &mut Builder<'_>, f: &FieldItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
    let label = if f.label == DocItemLabel::Unspecified { "field_item" } else { f.label.as_str() };
    let furn = furniture_kind(cx.furniture, f.content_layer, f.label);
    let prov = normalize_prov_slice(&b.doc.pages, &f.prov, cx.prov);
    let time = extract_media_time(&f.track_sources, &f.prov, cx.media_time);
    let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };

    let raw_val = f
        .value
        .as_deref()
        .or_else(|| f.selected_index.and_then(|ix| f.options.get(ix as usize)).map(String::as_str))
        .or(f.default_value.as_deref())
        .unwrap_or("");
    let key_str = f.field_name.as_deref().map(trim_ws).unwrap_or("");
    let val_str = trim_ws(raw_val);

    let child_has_key = f
        .children
        .iter()
        .filter_map(|r| resolve_item_ref(b.doc, &f.self_ref, r).ok())
        .any(|t| as_field_key_leaf(b, t).is_some());

    if !key_str.is_empty() && !child_has_key {
        emit_kv_pair(
            b,
            KvEmit {
                owner_ref: &f.self_ref,
                key_ref: &f.self_ref,
                val_ref: &f.self_ref,
                label,
                key_text: key_str,
                val_text: val_str,
                key_prov: prov,
                val_prov: prov,
                media_time: time.as_ref(),
                furniture: furn,
            },
        )?;
    } else if f.children.is_empty() && !val_str.is_empty() {
        b.emit_leaf_block(
            LeafSpec {
                self_ref: &f.self_ref,
                container_ref: None,
                label,
                raw_text: val_str,
                kind: Block::Paragraph,
                depth: 0,
            },
            child_cx,
        )?;
    }
    if !f.children.is_empty() {
        walk_field_children(b, &f.self_ref, &f.children, &BTreeSet::new(), child_cx)?;
    } else if let Some(desc) =
        f.description.as_deref().map(trim_ws).filter(|d| !d.is_empty() && *d != key_str && *d != val_str)
    {
        b.emit_leaf_block(
            LeafSpec {
                self_ref: &f.self_ref,
                container_ref: None,
                label,
                raw_text: desc,
                kind: Block::Paragraph,
                depth: 0,
            },
            child_cx,
        )?;
    }
    Ok(())
}
