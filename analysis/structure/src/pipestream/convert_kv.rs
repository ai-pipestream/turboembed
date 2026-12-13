//! Key-value and form field pairing into `turbo:key-value-pairs` (`KeyValuePairs`)
//! from `FieldItem`, `FieldRegionItem`, and paired `FieldHeading` / `FieldValue`
//! or checkbox/radio children.

use std::collections::BTreeSet;

use turbo_analysis::Span;
use turbo_analysis_layers::{Block, BoilerplateKind, KeyValuePair};

use super::PipestreamError;
use super::convert::{Builder, LeafSpec, WalkContext};
use super::convert_tables::trim_ws;
use super::locate::{MediaTimeRange, SeededItem};
use super::prov::{
    ResolvedProv, extract_media_time, furniture_kind, record_prov_layout_boxes, resolve_own_prov, resolve_text_prov,
};
use super::types::{DocItemLabel, FieldItem, TextVariant};
use super::validate::{RefTarget, resolve_item_ref};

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

fn push_kv_item(b: &mut Builder<'_>, kv: &KvEmit<'_>, self_ref: &str, span: Span, prov: &ResolvedProv) {
    b.items.push(SeededItem {
        self_ref: self_ref.to_owned(),
        container_ref: (self_ref != kv.owner_ref).then(|| kv.owner_ref.to_owned()),
        label: kv.label,
        span,
        page: prov.page,
        pages: prov.pages.clone(),
        bbox: prov.bbox,
        bboxes: prov.bboxes.clone(),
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
    push_kv_item(b, &kv, kv.key_ref, k_span, kv.key_prov);

    b.push_raw(":", kv.owner_ref)?;
    let sep_span = Span::new(k_end, k_end + 1);

    let v_span = if !val_text.is_empty() {
        b.push_raw(" ", kv.owner_ref)?;
        let v_start = b.pos();
        b.push_raw(val_text, kv.owner_ref)?;
        let v_end = b.pos();
        let vs = Span::new(v_start, v_end);
        record_prov_layout_boxes(&mut b.layout_boxes, kv.owner_ref, vs, kv.val_text, val_text, kv.val_prov)?;
        push_kv_item(b, &kv, kv.val_ref, vs, kv.val_prov);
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

fn plain_kv_leaf(b: &Builder<'_>, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if b.index.is_caption(t) || b.index.is_footnote(t) {
        return None;
    }
    let v = b.doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty()
        || base.admonition_kind.as_deref().is_some_and(|s| !s.is_empty())
        || base.admonition_kind_enum != 0
    {
        return None;
    }
    let ok = match v {
        TextVariant::FieldHeading { level, .. } => *level <= 0,
        TextVariant::FieldValue { .. } => true,
        TextVariant::Text(_) => !matches!(
            base.label,
            DocItemLabel::Title
                | DocItemLabel::SectionHeader
                | DocItemLabel::ListItem
                | DocItemLabel::Code
                | DocItemLabel::Algorithm
                | DocItemLabel::Formula
                | DocItemLabel::Caption
                | DocItemLabel::Footnote
                | DocItemLabel::PageHeader
                | DocItemLabel::PageFooter
                | DocItemLabel::Quote
                | DocItemLabel::Aside
        ),
        _ => false,
    };
    ok.then_some(i)
}

fn as_field_key_leaf(b: &Builder<'_>, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if b.index.is_caption(t) || b.index.is_footnote(t) {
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
    if b.index.is_caption(t) || b.index.is_footnote(t) {
        return None;
    }
    let v = b.doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty() {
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
    let doc = b.doc;
    let kb = doc.texts[ki].variant.as_ref().expect("validated").base();
    let vb = doc.texts[vi].variant.as_ref().expect("validated").base();
    let k_txt = if !trim_ws(&kb.text).is_empty() { &kb.text } else { &kb.orig };
    let own_val = if !trim_ws(&vb.text).is_empty() { &vb.text } else { &vb.orig };
    let k_prov = resolve_text_prov(&doc.pages, &kb.prov, &kb.text, &kb.orig, cx.page);
    let mut v_prov = resolve_text_prov(&doc.pages, &vb.prov, &vb.text, &vb.orig, cx.page);
    let v_txt = if !trim_ws(own_val).is_empty() {
        own_val
    } else if let Some(state_fb) = checkbox_state_text(vb.label) {
        v_prov.entries.clear();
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
    b.walk_unparented_attachments(&kb.self_ref, &kb.captions, &kb.footnotes, WalkContext { page: k_prov.page, ..cx })?;
    b.walk_unparented_attachments(&vb.self_ref, &vb.captions, &vb.footnotes, WalkContext { page: v_prov.page, ..cx })
}

/// Walks a general container's children, pairing adjacent leaf text siblings
/// only when a `GraphData` explicitly links them as `(key -> value)`.
pub(super) fn walk_plain_children(
    b: &mut Builder<'_>,
    owner_ref: &str,
    children: &[String],
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    if b.index.graph_kv_pairs.is_empty() {
        for c in children {
            let ct = resolve_item_ref(b.doc, owner_ref, c)?;
            b.walk_target(c, ct, cx)?;
        }
        return Ok(());
    }
    let mut i = 0usize;
    while i < children.len() {
        let ct = resolve_item_ref(b.doc, owner_ref, &children[i])?;
        if let Some(next_raw) = children.get(i + 1) {
            let nt = resolve_item_ref(b.doc, owner_ref, next_raw)?;
            if b.index.graph_kv_pairs.contains(&(ct, nt))
                && let (Some(ki), Some(vi)) = (plain_kv_leaf(b, ct), plain_kv_leaf(b, nt))
            {
                let kb = b.doc.texts[ki].variant.as_ref().expect("validated").base();
                if !trim_ws(&kb.text).is_empty() || !trim_ws(&kb.orig).is_empty() {
                    let lp =
                        LeafPair { owner_ref, owner_field: None, key: (&children[i], ct, ki), val: (next_raw, nt, vi) };
                    emit_paired_leaves(b, lp, cx)?;
                    i += 2;
                    continue;
                }
            }
        }
        b.walk_target(&children[i], ct, cx)?;
        i += 1;
    }
    Ok(())
}

/// Walks children of a `FieldRegionItem`, `FieldItem`, `FormArea`, `KeyValueArea`,
/// `KeyValueItem`, or `FormItem`, pairing adjacent `(FieldHeading|FieldKey, FieldValue|Checkbox)`
/// leaf siblings into `KeyValuePairs`.
pub(super) fn walk_field_children(
    b: &mut Builder<'_>,
    owner_ref: &str,
    owner_field: Option<&FieldItem>,
    children: &[String],
    skip_rendered: &BTreeSet<RefTarget>,
    cx: WalkContext<'_>,
) -> Result<(), PipestreamError> {
    let mut i = 0usize;
    while i < children.len() {
        let ct = resolve_item_ref(b.doc, owner_ref, &children[i])?;
        if skip_rendered.contains(&ct) {
            i += 1;
            continue;
        }
        if let Some(next_raw) = children.get(i + 1) {
            let nt = resolve_item_ref(b.doc, owner_ref, next_raw)?;
            let pair = if !skip_rendered.contains(&nt) {
                as_field_key_leaf(b, ct).zip(as_field_val_leaf(b, nt)).or_else(|| {
                    b.index.graph_kv_pairs.contains(&(ct, nt)).then(|| {
                        let ki = plain_kv_leaf(b, ct)?;
                        let kb = b.doc.texts[ki].variant.as_ref()?.base();
                        (!trim_ws(&kb.text).is_empty() || !trim_ws(&kb.orig).is_empty())
                            .then(|| (ki, plain_kv_leaf(b, nt)))
                            .and_then(|(k, v)| Some((k, v?)))
                    })?
                })
            } else {
                None
            };
            if let Some((ki, vi)) = pair {
                let lp = LeafPair { owner_ref, owner_field, key: (&children[i], ct, ki), val: (next_raw, nt, vi) };
                emit_paired_leaves(b, lp, cx)?;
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
    let mut own_prov = resolve_own_prov(&b.doc.pages, &f.prov, cx.page);
    own_prov.entries.clear();
    let time = extract_media_time(&f.track_sources, &f.prov, cx.media_time);
    let child_cx = WalkContext { page: own_prov.page, media_time: time.as_ref(), furniture: furn };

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
                key_prov: &own_prov,
                val_prov: &own_prov,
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
                prov: &own_prov,
            },
            child_cx,
        )?;
    }
    if !f.children.is_empty() {
        walk_field_children(b, &f.self_ref, Some(f), &f.children, &BTreeSet::new(), child_cx)?;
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
