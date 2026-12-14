//! Key-value and form field pairing into `turbo:key-value-pairs` (`KeyValuePairs`)
//! from `FieldItem`, `FieldRegionItem`, and paired `FieldHeading` / `FieldKey` /
//! `FieldValue` or checkbox/radio children.

use std::collections::BTreeSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, BoilerplateKind, KeyValuePair};

use super::PipestreamError;
use super::convert::{Builder, LeafSpec, WalkContext};
use super::convert_tables::trim_ws;
use super::locate::{MediaTimeRange, SeededItem};
use super::prov::{
    ResolvedProv, effective_text_and_orig, extract_media_time, furniture_kind, item_local_charspans,
    record_prov_layout_boxes, resolve_own_prov, resolve_text_prov,
};
use super::types::{ContentLayer, DocItemLabel, FieldItem, FieldRegionItem, RawDocument, TextVariant};
use super::validate::{RefTarget, ValidationIndex, resolve_item_ref};

pub(super) struct KvEmit<'a> {
    pub(super) owner_ref: &'a str,
    pub(super) key_ref: &'a str,
    pub(super) val_ref: &'a str,
    pub(super) label: &'static str,
    pub(super) key_text: &'a str,
    pub(super) val_text: &'a str,
    pub(super) key_prov: &'a ResolvedProv,
    pub(super) val_prov: &'a ResolvedProv,
    pub(super) media_time: Option<&'a MediaTimeRange>,
    pub(super) furniture: Option<BoilerplateKind>,
}

fn push_kv_item(b: &mut Builder<'_>, kv: &KvEmit<'_>, self_ref: &str, span: Span, raw_text: &str, prov: &ResolvedProv) {
    b.items.push(SeededItem {
        self_ref: self_ref.to_owned(),
        container_ref: (self_ref != kv.owner_ref).then(|| kv.owner_ref.to_owned()),
        label: kv.label,
        span,
        page: prov.page,
        pages: prov.pages.clone(),
        bbox: prov.bbox,
        bboxes: prov.bboxes.clone(),
        charspans: item_local_charspans(raw_text, &prov.charspans),
        cell: None,
        media_time: kv.media_time.cloned(),
        furniture: kv.furniture.is_some(),
    });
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
                    raw_text: kv.val_text,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: kv.val_prov,
                },
                WalkContext { page: kv.val_prov.page, media_time: kv.media_time, furniture: kv.furniture },
            )?;
        }
        return Ok(());
    }

    b.close_implicit_list();
    b.separate_block()?;
    let k_start = b.pos();
    let parent = b.materialize_containers(k_start);
    let block_ix = b.push_block(k_start, Block::Paragraph, 0, parent, kv.furniture);

    b.push_raw(key_text, kv.owner_ref)?;
    let k_end = b.pos();
    let k_span = Span::new(k_start, k_end);
    record_prov_layout_boxes(&mut b.layout_boxes, kv.owner_ref, k_span, kv.key_text, key_text, kv.key_prov)?;
    push_kv_item(b, &kv, kv.key_ref, k_span, kv.key_text, kv.key_prov);

    b.push_raw(":", kv.owner_ref)?;
    let sep_span = Span::new(k_end, k_end + 1);

    let v_span = if !val_text.is_empty() {
        b.push_raw(" ", kv.owner_ref)?;
        let v_start = b.pos();
        b.push_raw(val_text, kv.owner_ref)?;
        let v_end = b.pos();
        let vs = Span::new(v_start, v_end);
        record_prov_layout_boxes(&mut b.layout_boxes, kv.owner_ref, vs, kv.val_text, val_text, kv.val_prov)?;
        push_kv_item(b, &kv, kv.val_ref, vs, kv.val_text, kv.val_prov);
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

pub(super) fn checkbox_state_text(label: DocItemLabel) -> Option<&'static str> {
    match label {
        DocItemLabel::CheckboxSelected => Some("checked"),
        DocItemLabel::CheckboxUnselected => Some("unchecked"),
        _ => None,
    }
}

pub(super) fn as_field_key_leaf(doc: &RawDocument, index: &ValidationIndex, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if index.is_caption(t) || index.is_footnote(t) {
        return None;
    }
    let v = doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty()
        || base.content_layer == ContentLayer::Notes
        || matches!(base.label, DocItemLabel::FieldHint | DocItemLabel::Caption | DocItemLabel::Footnote)
    {
        return None;
    }
    let is_key = matches!(v, TextVariant::FieldHeading { .. })
        || matches!(base.label, DocItemLabel::FieldHeading | DocItemLabel::FieldKey);
    let (eff, _) = effective_text_and_orig(&base.text, &base.orig);
    (is_key && !eff.is_empty()).then_some(i)
}

pub(super) fn as_field_val_leaf(doc: &RawDocument, index: &ValidationIndex, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if index.is_caption(t) || index.is_footnote(t) {
        return None;
    }
    let v = doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty()
        || base.content_layer == ContentLayer::Notes
        || matches!(base.label, DocItemLabel::FieldHint | DocItemLabel::Caption | DocItemLabel::Footnote)
    {
        return None;
    }
    let is_val = matches!(v, TextVariant::FieldValue { .. })
        || matches!(
            base.label,
            DocItemLabel::FieldValue
                | DocItemLabel::EmptyValue
                | DocItemLabel::CheckboxSelected
                | DocItemLabel::CheckboxUnselected
        );
    is_val.then_some(i)
}

struct LeafPair<'a> {
    owner_ref: &'a str,
    owner_field: Option<&'a FieldItem>,
    key: (&'a str, RefTarget, usize),
    val: (&'a str, RefTarget, usize),
}

fn emit_paired_leaves(b: &mut Builder<'_>, pair: LeafPair<'_>, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
    let ((k_raw, kt, ki), (v_raw, vt, vi)) = (pair.key, pair.val);
    b.mark_visited(k_raw, kt)?;
    b.mark_visited(v_raw, vt)?;
    let _ = b.claim_node_box(kt);
    let _ = b.claim_node_box(vt);
    let doc = b.doc;
    let kb = doc.texts[ki].variant.as_ref().expect("validated").base();
    let vb = doc.texts[vi].variant.as_ref().expect("validated").base();
    let (k_txt, k_orig) = effective_text_and_orig(&kb.text, &kb.orig);
    let (own_val, v_orig) = effective_text_and_orig(&vb.text, &vb.orig);
    let k_prov = resolve_text_prov(&doc.pages, &kb.prov, k_txt, k_orig);
    let mut v_prov = resolve_text_prov(&doc.pages, &vb.prov, own_val, v_orig);
    let v_txt = if !own_val.is_empty() {
        own_val
    } else if let Some(state_fb) = checkbox_state_text(vb.label) {
        v_prov.strip_entries_and_charspans();
        pair.owner_field.and_then(|f| f.value.as_deref()).map(trim_ws).filter(|s| !s.is_empty()).unwrap_or(state_fb)
    } else {
        own_val
    };
    let furn = furniture_kind(cx.furniture, kb.content_layer, kb.label)
        .or_else(|| furniture_kind(cx.furniture, vb.content_layer, vb.label));
    let time = extract_media_time(&kb.track_sources, &kb.prov, cx.media_time);
    emit_kv_pair(
        b,
        KvEmit {
            owner_ref: pair.owner_ref,
            key_ref: &kb.self_ref,
            val_ref: &vb.self_ref,
            label: "field_item",
            key_text: k_txt,
            val_text: v_txt,
            key_prov: &k_prov,
            val_prov: &v_prov,
            media_time: time.as_ref(),
            furniture: furn,
        },
    )?;
    b.walk_unparented_attachments(
        &kb.self_ref,
        &kb.captions,
        &kb.footnotes,
        WalkContext { page: k_prov.page.or(cx.page), ..cx },
    )?;
    b.walk_unparented_attachments(
        &vb.self_ref,
        &vb.captions,
        &vb.footnotes,
        WalkContext { page: v_prov.page.or(cx.page), ..cx },
    )
}

pub(super) fn walk_plain_children(
    b: &mut Builder<'_>,
    owner_ref: &str,
    children: &[String],
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    walk_field_children(b, owner_ref, None, children, &BTreeSet::new(), cx)
}

/// Walks a container's `children`, emitting pre-planned key-value leaf pairs
/// (across optional intervening `FieldHint` or comment/footnote items) and
/// skipping external targets delegated to `GraphData`.
pub(super) fn walk_field_children(
    b: &mut Builder<'_>,
    owner_ref: &str,
    owner_field: Option<&FieldItem>,
    children: &[String],
    skip_rendered: &BTreeSet<RefTarget>,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    if skip_rendered.is_empty() && b.plan.is_empty() {
        for c in children {
            let ct = resolve_item_ref(b.doc, owner_ref, c)?;
            b.walk_target(c, ct, cx)?;
        }
        return Ok(());
    }
    let mut i = 0usize;
    while i < children.len() {
        let ct = resolve_item_ref(b.doc, owner_ref, &children[i])?;
        if skip_rendered.contains(&ct) || b.plan.is_delegated(ct) {
            i += 1;
            continue;
        }
        if let Some(&(vt, ki, vi)) = b.plan.in_place_pairs.get(&ct)
            && !skip_rendered.contains(&vt)
            && !b.plan.is_delegated(vt)
        {
            let mut found_j = None;
            for (offset, cand_raw) in children[i + 1..].iter().enumerate() {
                if resolve_item_ref(b.doc, owner_ref, cand_raw)? == vt {
                    found_j = Some(i + 1 + offset);
                    break;
                }
            }
            if let Some(j) = found_j {
                let lp = LeafPair { owner_ref, owner_field, key: (&children[i], ct, ki), val: (&children[j], vt, vi) };
                emit_paired_leaves(b, lp, cx)?;
                for raw_mid in &children[i + 1..j] {
                    let mt = resolve_item_ref(b.doc, owner_ref, raw_mid)?;
                    if !skip_rendered.contains(&mt) && !b.plan.is_delegated(mt) {
                        b.walk_target(raw_mid, mt, cx)?;
                    }
                }
                i = j + 1;
                continue;
            }
        }
        b.walk_target(&children[i], ct, cx)?;
        i += 1;
    }
    Ok(())
}

struct NamedFieldVal<'a> {
    field: &'a FieldItem,
    label: &'static str,
    key_str: &'a str,
    fallback_val: &'a str,
    val_child: (&'a str, RefTarget, usize),
    own_prov: &'a ResolvedProv,
}

fn emit_field_with_child_val(
    b: &mut Builder<'_>,
    spec: NamedFieldVal<'_>,
    child_cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let NamedFieldVal { field: f, label, key_str, fallback_val, val_child, own_prov } = spec;
    let (v_raw, vt, vi) = val_child;
    b.mark_visited(v_raw, vt)?;
    let _ = b.claim_node_box(vt);
    let vb = b.doc.texts[vi].variant.as_ref().expect("validated").base();
    let (own_val, v_orig) = effective_text_and_orig(&vb.text, &vb.orig);
    let mut v_prov = resolve_text_prov(&b.doc.pages, &vb.prov, own_val, v_orig);
    let v_txt = if !own_val.is_empty() {
        own_val
    } else if !fallback_val.is_empty() {
        v_prov.strip_entries_and_charspans();
        fallback_val
    } else if let Some(state_fb) = checkbox_state_text(vb.label) {
        v_prov.strip_entries_and_charspans();
        state_fb
    } else {
        ""
    };
    let furn = furniture_kind(child_cx.furniture, vb.content_layer, vb.label);
    let time = extract_media_time(&vb.track_sources, &vb.prov, child_cx.media_time);
    emit_kv_pair(
        b,
        KvEmit {
            owner_ref: &f.self_ref,
            key_ref: &f.self_ref,
            val_ref: &vb.self_ref,
            label,
            key_text: key_str,
            val_text: v_txt,
            key_prov: own_prov,
            val_prov: &v_prov,
            media_time: time.as_ref(),
            furniture: furn,
        },
    )?;
    b.walk_unparented_attachments(
        &vb.self_ref,
        &vb.captions,
        &vb.footnotes,
        WalkContext { page: v_prov.page.or(child_cx.page), ..child_cx },
    )
}

pub(super) fn emit_field_region(
    b: &mut Builder<'_>,
    reg: &FieldRegionItem,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let furn = furniture_kind(cx.furniture, reg.content_layer, reg.label);
    let own_prov = resolve_own_prov(&b.doc.pages, &reg.prov);
    let time = extract_media_time(&reg.track_sources, &reg.prov, cx.media_time);
    let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };
    walk_field_children(b, &reg.self_ref, None, &reg.children, &BTreeSet::new(), child_cx)
}

pub(super) fn emit_field_item(b: &mut Builder<'_>, f: &FieldItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
    let label = if f.label == DocItemLabel::Unspecified { "field_item" } else { f.label.as_str() };
    let furn = furniture_kind(cx.furniture, f.content_layer, f.label);
    let mut own_prov = resolve_own_prov(&b.doc.pages, &f.prov);
    own_prov.strip_entries_and_charspans();
    let time = extract_media_time(&f.track_sources, &f.prov, cx.media_time);
    let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };

    let raw_val = f
        .value
        .as_deref()
        .or_else(|| f.selected_index.and_then(|ix| f.options.get(ix as usize)).map(String::as_str))
        .or(f.default_value.as_deref())
        .unwrap_or("");
    let key_str = f.field_name.as_deref().map(trim_ws).unwrap_or("");
    let val_str = trim_ws(raw_val);

    let mut child_has_key = false;
    let mut active_vals = Vec::new();
    let mut delegated_vals = 0usize;
    for raw in &f.children {
        let ct = resolve_item_ref(b.doc, &f.self_ref, raw)?;
        if as_field_key_leaf(b.doc, &b.index, ct).is_some() || b.plan.in_place_pairs.contains_key(&ct) {
            child_has_key = true;
        } else if let Some(vi) = as_field_val_leaf(b.doc, &b.index, ct) {
            if b.plan.is_delegated(ct) {
                delegated_vals += 1;
            } else {
                active_vals.push((raw.as_str(), ct, vi));
            }
        }
    }

    let mut skip = BTreeSet::new();
    if !key_str.is_empty() && !child_has_key {
        if active_vals.len() == 1 && delegated_vals == 0 {
            let vc = active_vals[0];
            emit_field_with_child_val(
                b,
                NamedFieldVal { field: f, label, key_str, fallback_val: val_str, val_child: vc, own_prov: &own_prov },
                child_cx,
            )?;
            skip.insert(vc.1);
        } else if delegated_vals == 0 || !active_vals.is_empty() {
            emit_kv_pair(
                b,
                KvEmit {
                    owner_ref: &f.self_ref,
                    key_ref: &f.self_ref,
                    val_ref: &f.self_ref,
                    label,
                    key_text: key_str,
                    val_text: val_str,
                    key_prov: &own_prov,
                    val_prov: &own_prov,
                    media_time: time.as_ref(),
                    furniture: furn,
                },
            )?;
        }
    } else if f.children.is_empty() && !val_str.is_empty() {
        b.emit_leaf_block(
            LeafSpec {
                self_ref: &f.self_ref,
                container_ref: None,
                label,
                raw_text: val_str,
                kind: Block::Paragraph,
                depth: 0,
                prov: &own_prov,
            },
            child_cx,
        )?;
    }
    if !f.children.is_empty() {
        walk_field_children(b, &f.self_ref, Some(f), &f.children, &skip, child_cx)?;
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
                prov: &own_prov,
            },
            child_cx,
        )?;
    }
    Ok(())
}
