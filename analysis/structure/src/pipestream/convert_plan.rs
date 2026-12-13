//! Upfront `GraphData` vs hierarchy key-value pairing planner so external
//! `GraphCell.item_ref` links never drop non-adjacent pairs or duplicate items.

use std::collections::{HashMap, HashSet};

use super::PipestreamError;
use super::convert_graph::collect_graph_pairs;
use super::convert_kv::{as_field_key_leaf, as_field_val_leaf, checkbox_state_text};
use super::convert_tables::trim_ws;
use super::prov::effective_text_and_orig;
use super::types::{ContentLayer, DocItemLabel, GraphCell, GraphData, GroupLabel, RawDocument, TextVariant};
use super::validate::{RefTarget, ValidationIndex, children_of, collect_cell_target_text, ref_name, resolve_item_ref};

#[derive(Default)]
pub(super) struct GraphPlan {
    /// Hierarchy-paired key leaf `RefTarget` mapped to `(val_target, key_text_idx, val_text_idx)`.
    pub(super) in_place_pairs: HashMap<RefTarget, (RefTarget, usize, usize)>,
    /// External `(key_target, val_target)` links satisfied in place by the hierarchy walk.
    pub(super) hierarchy_pairs: HashSet<(RefTarget, RefTarget)>,
    /// External `RefTarget`s owned for rendering by `emit_graph_data`.
    pub(super) delegated: HashSet<RefTarget>,
}

impl GraphPlan {
    pub(super) fn is_empty(&self) -> bool {
        self.in_place_pairs.is_empty() && self.delegated.is_empty()
    }

    pub(super) fn is_delegated(&self, t: RefTarget) -> bool {
        !self.delegated.is_empty() && self.delegated.contains(&t)
    }

    pub(super) fn is_hierarchy_pair(&self, kt: RefTarget, vt: RefTarget) -> bool {
        !self.hierarchy_pairs.is_empty() && self.hierarchy_pairs.contains(&(kt, vt))
    }
}

fn is_leaf_text(doc: &RawDocument, t: RefTarget) -> bool {
    matches!(t, RefTarget::Text(i) if doc.texts[i].variant.as_ref().is_some_and(|v| v.base().children.is_empty()))
}

fn is_intervening_field_meta(doc: &RawDocument, index: &ValidationIndex, t: RefTarget) -> bool {
    if index.is_caption(t) || index.is_footnote(t) {
        return true;
    }
    match t {
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().is_some_and(|v| {
            let base = v.base();
            matches!(base.label, DocItemLabel::FieldHint | DocItemLabel::Caption | DocItemLabel::Footnote)
                || base.content_layer == ContentLayer::Notes
        }),
        RefTarget::Group(i) => {
            doc.groups[i].label == GroupLabel::CommentSection || doc.groups[i].content_layer == ContentLayer::Notes
        }
        _ => false,
    }
}

fn plain_kv_leaf(doc: &RawDocument, index: &ValidationIndex, t: RefTarget) -> Option<usize> {
    let RefTarget::Text(i) = t else { return None };
    if index.is_caption(t) || index.is_footnote(t) {
        return None;
    }
    let v = doc.texts[i].variant.as_ref()?;
    let base = v.base();
    if !base.children.is_empty()
        || base.content_layer == ContentLayer::Notes
        || base.admonition_kind.as_deref().is_some_and(|s| !s.is_empty())
        || base.admonition_kind_enum != 0
    {
        return None;
    }
    let ok = match v {
        TextVariant::FieldHeading { .. } | TextVariant::FieldValue { .. } => {
            !matches!(base.label, DocItemLabel::FieldHint | DocItemLabel::Caption | DocItemLabel::Footnote)
        }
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
                | DocItemLabel::FieldHint
        ),
        _ => false,
    };
    ok.then_some(i)
}

fn plain_key_leaf(doc: &RawDocument, index: &ValidationIndex, t: RefTarget) -> Option<usize> {
    let i = plain_kv_leaf(doc, index, t)?;
    let base = doc.texts[i].variant.as_ref()?.base();
    let (eff, _) = effective_text_and_orig(&base.text, &base.orig);
    (!eff.is_empty()).then_some(i)
}

fn push_attachments(
    doc: &RawDocument,
    owner_ref: &str,
    captions: &[String],
    footnotes: &[String],
    stack: &mut Vec<RefTarget>,
) -> Result<(), PipestreamError> {
    for raw in captions.iter().chain(footnotes.iter()) {
        stack.push(resolve_item_ref(doc, owner_ref, raw)?);
    }
    Ok(())
}

fn push_graph_targets(
    doc: &RawDocument,
    owner_ref: &str,
    graph: Option<&GraphData>,
    stack: &mut Vec<RefTarget>,
) -> Result<(), PipestreamError> {
    if let Some(g) = graph {
        for cell in &g.cells {
            if let Some(r) = cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
                stack.push(resolve_item_ref(doc, owner_ref, r)?);
            }
        }
    }
    Ok(())
}

fn collect_reachable_nodes(doc: &RawDocument, index: &ValidationIndex) -> Result<Vec<bool>, PipestreamError> {
    let mut reachable = vec![false; index.total_slots()];
    let mut stack = Vec::new();
    if doc.body.is_some() {
        stack.push(RefTarget::Body);
    }
    if doc.furniture.is_some() {
        stack.push(RefTarget::Furniture);
    }
    while let Some(t) = stack.pop() {
        let slot = index.slot(t);
        if reachable[slot] {
            continue;
        }
        reachable[slot] = true;
        let owner_ref = ref_name(doc, t);
        for c in children_of(doc, t) {
            stack.push(resolve_item_ref(doc, owner_ref, c)?);
        }
        if let Some(rtbl) = index.resolved_tables.get(&t) {
            stack.extend(rtbl.refs.keys().copied());
        }
        match t {
            RefTarget::Text(i) => {
                if let Some(v) = &doc.texts[i].variant {
                    push_attachments(doc, owner_ref, &v.base().captions, &v.base().footnotes, &mut stack)?;
                }
            }
            RefTarget::Picture(i) => {
                push_attachments(doc, owner_ref, &doc.pictures[i].captions, &doc.pictures[i].footnotes, &mut stack)?;
            }
            RefTarget::Table(i) => {
                push_attachments(doc, owner_ref, &doc.tables[i].captions, &doc.tables[i].footnotes, &mut stack)?;
            }
            RefTarget::KeyValue(i) => {
                let kv = &doc.key_value_items[i];
                push_attachments(doc, owner_ref, &kv.captions, &kv.footnotes, &mut stack)?;
                push_graph_targets(doc, owner_ref, kv.graph.as_ref(), &mut stack)?;
            }
            RefTarget::Form(i) => {
                let fm = &doc.form_items[i];
                push_attachments(doc, owner_ref, &fm.captions, &fm.footnotes, &mut stack)?;
                push_graph_targets(doc, owner_ref, fm.graph.as_ref(), &mut stack)?;
            }
            RefTarget::Track(i) => {
                push_attachments(doc, owner_ref, &doc.tracks[i].captions, &doc.tracks[i].footnotes, &mut stack)?;
            }
            _ => {}
        }
    }
    Ok(reachable)
}

fn mark_subtree(
    doc: &RawDocument,
    owner_ref: &str,
    t: RefTarget,
    out: &mut HashSet<RefTarget>,
) -> Result<(), PipestreamError> {
    if out.insert(t) {
        for c in children_of(doc, t) {
            let ct = resolve_item_ref(doc, owner_ref, c)?;
            mark_subtree(doc, c, ct, out)?;
        }
    }
    Ok(())
}

#[derive(Copy, Clone)]
struct PlanCell {
    target: Option<RefTarget>,
    has_text: bool,
    has_override: bool,
}

fn inspect_plan_cell(doc: &RawDocument, owner_ref: &str, cell: &GraphCell) -> Result<PlanCell, PipestreamError> {
    let (inline_raw, _) = effective_text_and_orig(&cell.text, &cell.orig);
    let inline_trimmed = trim_ws(inline_raw);
    let has_inline_text = !inline_trimmed.is_empty();
    if let Some(r) = cell.item_ref.as_deref().filter(|s| !s.is_empty()) {
        let (rt, txt) = collect_cell_target_text(doc, owner_ref, r)?;
        let has_cb = txt.is_empty()
            && matches!(
                rt,
                RefTarget::Text(i)
                    if doc.texts[i]
                        .variant
                        .as_ref()
                        .is_some_and(|v| v.base().children.is_empty() && checkbox_state_text(v.base().label).is_some())
            );
        let has_override = cell.prov.is_some() || (has_inline_text && inline_trimmed != txt);
        Ok(PlanCell { target: Some(rt), has_text: has_inline_text || !txt.is_empty() || has_cb, has_override })
    } else {
        Ok(PlanCell { target: None, has_text: has_inline_text, has_override: has_inline_text || cell.prov.is_some() })
    }
}

#[derive(Default)]
struct LinkSurvey {
    degree: HashMap<RefTarget, usize>,
    ext_pairs: HashSet<(RefTarget, RefTarget)>,
    overridden_ext_pairs: HashSet<(RefTarget, RefTarget)>,
    ext_links: Vec<(Option<RefTarget>, Option<RefTarget>)>,
    non_leaf_targets: HashSet<RefTarget>,
}

fn survey_graph(
    doc: &RawDocument,
    index: &ValidationIndex,
    owner_target: RefTarget,
    owner_ref: &str,
    graph: &GraphData,
    survey: &mut LinkSurvey,
) -> Result<(), PipestreamError> {
    let mut cells = Vec::with_capacity(graph.cells.len());
    for cell in &graph.cells {
        let pc = inspect_plan_cell(doc, owner_ref, cell)?;
        if let Some(rt) = pc.target
            && index.is_graph_cell_owner(owner_target, rt)
            && !is_leaf_text(doc, rt)
        {
            mark_subtree(doc, owner_ref, rt, &mut survey.non_leaf_targets)?;
        }
        cells.push(pc);
    }
    for (ki, vi) in collect_graph_pairs(graph) {
        let kc = cells[ki];
        if !kc.has_text {
            continue;
        }
        let vc = cells[vi];
        let k_owned = kc.target.is_some_and(|rt| index.is_graph_cell_owner(owner_target, rt));
        let v_owned = vc.target.is_some_and(|rt| index.is_graph_cell_owner(owner_target, rt));
        let k_ext = kc.target.filter(|_| !k_owned);
        let v_ext = vc.target.filter(|_| !v_owned);
        for ext_rt in [k_ext, v_ext].into_iter().flatten() {
            if !is_leaf_text(doc, ext_rt) {
                mark_subtree(doc, owner_ref, ext_rt, &mut survey.non_leaf_targets)?;
            }
        }
        let pair_overridden = kc.has_override || vc.has_override;
        if let (Some(k_rt), Some(v_rt)) = (k_ext, v_ext) {
            if !pair_overridden && !survey.overridden_ext_pairs.contains(&(k_rt, v_rt)) {
                if survey.ext_pairs.insert((k_rt, v_rt)) {
                    *survey.degree.entry(k_rt).or_insert(0) += 1;
                    *survey.degree.entry(v_rt).or_insert(0) += 1;
                    survey.ext_links.push((Some(k_rt), Some(v_rt)));
                }
            } else {
                let was_pure = survey.ext_pairs.remove(&(k_rt, v_rt));
                survey.overridden_ext_pairs.insert((k_rt, v_rt));
                *survey.degree.entry(k_rt).or_insert(0) += 1;
                *survey.degree.entry(v_rt).or_insert(0) += 1;
                if !was_pure {
                    survey.ext_links.push((Some(k_rt), Some(v_rt)));
                }
            }
        } else {
            if let Some(rt) = kc.target {
                *survey.degree.entry(rt).or_insert(0) += 1;
            }
            if let Some(rt) = vc.target {
                *survey.degree.entry(rt).or_insert(0) += 1;
            }
            if k_ext.is_some() || v_ext.is_some() {
                survey.ext_links.push((k_ext, v_ext));
            }
        }
    }
    Ok(())
}

fn scan_container_children(
    doc: &RawDocument,
    index: &ValidationIndex,
    owner_ref: &str,
    children: &[String],
    survey: &LinkSurvey,
    plan: &mut GraphPlan,
) -> Result<(), PipestreamError> {
    let mut i = 0usize;
    while i < children.len() {
        let ct = resolve_item_ref(doc, owner_ref, &children[i])?;
        let c_deg = survey.degree.get(&ct).copied().unwrap_or(0);
        let can_key = match c_deg {
            0 => as_field_key_leaf(doc, index, ct).is_some(),
            1 => as_field_key_leaf(doc, index, ct).is_some() || plain_key_leaf(doc, index, ct).is_some(),
            _ => false,
        };
        let mut paired_end = None;
        if can_key {
            let mut j = i + 1;
            while j < children.len() {
                let jt = resolve_item_ref(doc, owner_ref, &children[j])?;
                let j_deg = survey.degree.get(&jt).copied().unwrap_or(0);
                let matched = if c_deg == 0 && j_deg == 0 {
                    as_field_key_leaf(doc, index, ct).zip(as_field_val_leaf(doc, index, jt))
                } else if c_deg == 1 && j_deg == 1 && survey.ext_pairs.contains(&(ct, jt)) {
                    as_field_key_leaf(doc, index, ct)
                        .zip(as_field_val_leaf(doc, index, jt))
                        .or_else(|| plain_key_leaf(doc, index, ct).zip(plain_kv_leaf(doc, index, jt)))
                } else {
                    None
                };
                if let Some((ki, vi)) = matched {
                    plan.in_place_pairs.insert(ct, (jt, ki, vi));
                    if survey.ext_pairs.contains(&(ct, jt)) {
                        plan.hierarchy_pairs.insert((ct, jt));
                    }
                    paired_end = Some(j + 1);
                    break;
                } else if is_intervening_field_meta(doc, index, jt) {
                    j += 1;
                } else {
                    break;
                }
            }
        }
        i = paired_end.unwrap_or(i + 1);
    }
    Ok(())
}

pub(super) fn build_graph_plan(doc: &RawDocument, index: &ValidationIndex) -> Result<GraphPlan, PipestreamError> {
    let has_graph = !doc.key_value_items.is_empty() || !doc.form_items.is_empty();
    if !has_graph && !index.has_field_keys {
        return Ok(GraphPlan::default());
    }

    let reachable = collect_reachable_nodes(doc, index)?;
    let mut survey = LinkSurvey::default();
    for (i, kv) in doc.key_value_items.iter().enumerate() {
        let t = RefTarget::KeyValue(i);
        if reachable[index.slot(t)]
            && let Some(g) = &kv.graph
        {
            survey_graph(doc, index, t, &kv.self_ref, g, &mut survey)?;
        }
    }
    for (i, fm) in doc.form_items.iter().enumerate() {
        let t = RefTarget::Form(i);
        if reachable[index.slot(t)]
            && let Some(g) = &fm.graph
        {
            survey_graph(doc, index, t, &fm.self_ref, g, &mut survey)?;
        }
    }

    let mut plan = GraphPlan::default();
    let containers = doc
        .body
        .iter()
        .map(|_| RefTarget::Body)
        .chain(doc.furniture.iter().map(|_| RefTarget::Furniture))
        .chain((0..doc.groups.len()).filter_map(|i| {
            (!matches!(doc.groups[i].label, GroupLabel::List | GroupLabel::OrderedList | GroupLabel::CommentSection))
                .then_some(RefTarget::Group(i))
        }))
        .chain((0..doc.field_regions.len()).map(RefTarget::FieldRegion))
        .chain((0..doc.field_items.len()).map(RefTarget::FieldItem))
        .chain((0..doc.key_value_items.len()).map(RefTarget::KeyValue))
        .chain((0..doc.form_items.len()).map(RefTarget::Form));

    for ct in containers {
        if reachable[index.slot(ct)] && !survey.non_leaf_targets.contains(&ct) {
            scan_container_children(doc, index, ref_name(doc, ct), children_of(doc, ct), &survey, &mut plan)?;
        }
    }

    for (k_ext, v_ext) in survey.ext_links {
        if let (Some(kt), Some(vt)) = (k_ext, v_ext)
            && plan.hierarchy_pairs.contains(&(kt, vt))
        {
            continue;
        }
        if let Some(kt) = k_ext {
            plan.delegated.insert(kt);
        }
        if let Some(vt) = v_ext {
            plan.delegated.insert(vt);
        }
    }
    Ok(plan)
}
