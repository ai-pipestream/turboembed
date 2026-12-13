//! Whole-document arena and hierarchy validation for `ai.pipestream.document.v1.Document`.

use std::collections::BTreeSet;

use super::PipestreamError;
use super::types::{
    BaseTextItem, DocItemLabel, FieldItem, FieldRegionItem, GroupItem, KeyValueItem, PictureItem, RawDocument,
    TableItem, TextVariant, TrackItem,
};
use super::validate::{
    RefTarget, ValidationIndex, all_arena_targets, bad, check_f32_finite, children_of, parent_of, ref_name,
    resolve_item_ref, resolve_ref, validate_graph, validate_media_ref, validate_prov, validate_track_sources,
};
use super::validate_tables::{TableBudget, check_document_table_budget, resolve_table_data};

struct LinkSpec<'a> {
    self_ref: &'a str,
    self_target: RefTarget,
    parent: Option<&'a str>,
    children: &'a [String],
    captions: &'a [String],
    footnotes: &'a [String],
    references: &'a [String],
}

fn validate_links(doc: &RawDocument, index: &mut ValidationIndex, spec: LinkSpec<'_>) -> Result<(), PipestreamError> {
    if let Some(p) = spec.parent.filter(|s| !s.is_empty()) {
        let pt = resolve_ref(doc, spec.self_ref, p)?;
        if pt == spec.self_target {
            return Err(bad(spec.self_ref, "item parent points to itself"));
        }
    }
    for c in spec.children {
        let ct = resolve_item_ref(doc, spec.self_ref, c)?;
        if ct == spec.self_target {
            return Err(bad(spec.self_ref, format!("cycle in children: '{c}' points to itself")));
        }
        if !index.parented_targets.insert(ct) {
            index.duplicate_parents.push((spec.self_ref.to_owned(), c.clone()));
        }
    }
    for cap in spec.captions {
        index.caption_targets.insert(resolve_item_ref(doc, spec.self_ref, cap)?);
    }
    for foot in spec.footnotes {
        index.footnote_targets.insert(resolve_item_ref(doc, spec.self_ref, foot)?);
    }
    for r in spec.references {
        let _ = resolve_item_ref(doc, spec.self_ref, r)?;
    }
    Ok(())
}

fn expect_self_ref(actual: &str, expected: &str) -> Result<(), PipestreamError> {
    if actual.is_empty() {
        return Err(bad(expected, format!("missing self_ref (expected '{expected}')")));
    }
    if actual != expected {
        return Err(bad(actual, format!("self_ref '{actual}' does not match arena slot '{expected}'")));
    }
    Ok(())
}

fn validate_text_item(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    i: usize,
    item: &BaseTextItem,
) -> Result<(), PipestreamError> {
    let expected = format!("#/texts/{i}");
    let Some(variant) = &item.variant else {
        return Err(bad(&expected, "BaseTextItem has no active item oneof variant"));
    };
    let base = variant.base();
    expect_self_ref(&base.self_ref, &expected)?;
    if let TextVariant::SectionHeader { level, .. } | TextVariant::FieldHeading { level, .. } = variant {
        let eff = if *level == 0 { 1 } else { *level };
        if *level < 0 || eff > 254 {
            return Err(bad(&base.self_ref, format!("heading level {level} is outside 0..=254")));
        }
    }
    let raw_txt = if !base.text.is_empty() { &base.text } else { &base.orig };
    validate_prov(&doc.pages, &base.self_ref, &base.prov, Some(raw_txt.chars().count()))?;
    validate_track_sources(&base.self_ref, &base.track_sources)?;
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &base.self_ref,
            self_target: RefTarget::Text(i),
            parent: base.parent.as_deref(),
            children: &base.children,
            captions: &base.captions,
            footnotes: &base.footnotes,
            references: &base.references,
        },
    )
}

fn validate_group_arena(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    i: usize,
    g: &GroupItem,
) -> Result<(), PipestreamError> {
    expect_self_ref(&g.self_ref, &format!("#/groups/{i}"))?;
    validate_track_sources(&g.self_ref, &g.track_sources)?;
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &g.self_ref,
            self_target: RefTarget::Group(i),
            parent: g.parent.as_deref(),
            children: &g.children,
            captions: &[],
            footnotes: &[],
            references: &[],
        },
    )
}

fn validate_table_arena(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    budget: &mut TableBudget,
    i: usize,
    t: &TableItem,
) -> Result<(), PipestreamError> {
    let target = RefTarget::Table(i);
    expect_self_ref(&t.self_ref, &format!("#/tables/{i}"))?;
    validate_prov(&doc.pages, &t.self_ref, &t.prov, None)?;
    validate_track_sources(&t.self_ref, &t.track_sources)?;
    if let Some(d) = &t.data {
        let resolved =
            resolve_table_data(doc, &t.self_ref, target, &t.prov, d, budget, &mut index.claimed_cell_targets)?;
        index.resolved_tables.insert(target, resolved);
    }
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &t.self_ref,
            self_target: target,
            parent: t.parent.as_deref(),
            children: &t.children,
            captions: &t.captions,
            footnotes: &t.footnotes,
            references: &t.references,
        },
    )
}

fn validate_picture_arena(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    budget: &mut TableBudget,
    i: usize,
    p: &PictureItem,
) -> Result<(), PipestreamError> {
    let target = RefTarget::Picture(i);
    expect_self_ref(&p.self_ref, &format!("#/pictures/{i}"))?;
    validate_prov(&doc.pages, &p.self_ref, &p.prov, None)?;
    validate_track_sources(&p.self_ref, &p.track_sources)?;
    if let Some(chart) = &p.tabular_chart
        && let Some(data) = &chart.chart_data
    {
        let resolved =
            resolve_table_data(doc, &p.self_ref, target, &p.prov, data, budget, &mut index.claimed_cell_targets)?;
        index.resolved_tables.insert(target, resolved);
    }
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &p.self_ref,
            self_target: target,
            parent: p.parent.as_deref(),
            children: &p.children,
            captions: &p.captions,
            footnotes: &p.footnotes,
            references: &p.references,
        },
    )
}

fn validate_kv_arena(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    arena: &str,
    i: usize,
    target: RefTarget,
    kv: &KeyValueItem,
) -> Result<(), PipestreamError> {
    expect_self_ref(&kv.self_ref, &format!("#/{arena}/{i}"))?;
    validate_prov(&doc.pages, &kv.self_ref, &kv.prov, None)?;
    validate_track_sources(&kv.self_ref, &kv.track_sources)?;
    if let Some(g) = &kv.graph {
        validate_graph(doc, &kv.self_ref, target, g, &mut index.claimed_cell_targets)?;
    }
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &kv.self_ref,
            self_target: target,
            parent: kv.parent.as_deref(),
            children: &kv.children,
            captions: &kv.captions,
            footnotes: &kv.footnotes,
            references: &kv.references,
        },
    )
}

fn validate_field_arenas(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    regions: &[FieldRegionItem],
    fields: &[FieldItem],
    tracks: &[TrackItem],
) -> Result<(), PipestreamError> {
    for (i, reg) in regions.iter().enumerate() {
        expect_self_ref(&reg.self_ref, &format!("#/field_regions/{i}"))?;
        validate_prov(&doc.pages, &reg.self_ref, &reg.prov, None)?;
        validate_track_sources(&reg.self_ref, &reg.track_sources)?;
        validate_links(
            doc,
            index,
            LinkSpec {
                self_ref: &reg.self_ref,
                self_target: RefTarget::FieldRegion(i),
                parent: reg.parent.as_deref(),
                children: &reg.children,
                captions: &[],
                footnotes: &[],
                references: &[],
            },
        )?;
    }
    for (i, f) in fields.iter().enumerate() {
        expect_self_ref(&f.self_ref, &format!("#/field_items/{i}"))?;
        validate_prov(&doc.pages, &f.self_ref, &f.prov, None)?;
        validate_track_sources(&f.self_ref, &f.track_sources)?;
        if let Some(sel) = f.selected_index
            && (sel < 0 || (sel as usize) >= f.options.len())
        {
            return Err(bad(&f.self_ref, format!("selected_index {sel} out of range for {} options", f.options.len())));
        }
        validate_links(
            doc,
            index,
            LinkSpec {
                self_ref: &f.self_ref,
                self_target: RefTarget::FieldItem(i),
                parent: f.parent.as_deref(),
                children: &f.children,
                captions: &[],
                footnotes: &[],
                references: &[],
            },
        )?;
    }
    for (i, tr) in tracks.iter().enumerate() {
        expect_self_ref(&tr.self_ref, &format!("#/tracks/{i}"))?;
        if !matches!(tr.label, DocItemLabel::Unspecified | DocItemLabel::Track) {
            return Err(bad(&tr.self_ref, format!("TrackItem carries non-track label '{}'", tr.label.as_str())));
        }
        validate_prov(&doc.pages, &tr.self_ref, &tr.prov, None)?;
        validate_track_sources(&tr.self_ref, &tr.track_sources)?;
        if let Some(a) = &tr.audio {
            validate_media_ref(&tr.self_ref, a, false)?;
        }
        if let Some(v) = &tr.video {
            validate_media_ref(&tr.self_ref, v, true)?;
        }
        validate_links(
            doc,
            index,
            LinkSpec {
                self_ref: &tr.self_ref,
                self_target: RefTarget::Track(i),
                parent: tr.parent.as_deref(),
                children: &tr.children,
                captions: &tr.captions,
                footnotes: &tr.footnotes,
                references: &tr.references,
            },
        )?;
    }
    Ok(())
}

fn parent_owns_child(
    doc: &RawDocument,
    index: &ValidationIndex,
    parent: RefTarget,
    child: RefTarget,
    child_ref: &str,
) -> bool {
    if children_of(doc, parent).iter().any(|c| c == child_ref) {
        return true;
    }
    let has_attachment = match parent {
        RefTarget::Text(i) => doc.texts[i]
            .variant
            .as_ref()
            .is_some_and(|v| v.base().captions.iter().chain(&v.base().footnotes).any(|c| c == child_ref)),
        RefTarget::Picture(i) => {
            doc.pictures[i].captions.iter().chain(&doc.pictures[i].footnotes).any(|c| c == child_ref)
        }
        RefTarget::Table(i) => doc.tables[i].captions.iter().chain(&doc.tables[i].footnotes).any(|c| c == child_ref),
        RefTarget::KeyValue(i) => {
            doc.key_value_items[i].captions.iter().chain(&doc.key_value_items[i].footnotes).any(|c| c == child_ref)
        }
        RefTarget::Form(i) => {
            doc.form_items[i].captions.iter().chain(&doc.form_items[i].footnotes).any(|c| c == child_ref)
        }
        RefTarget::Track(i) => doc.tracks[i].captions.iter().chain(&doc.tracks[i].footnotes).any(|c| c == child_ref),
        _ => false,
    };
    if has_attachment || index.resolved_tables.get(&parent).is_some_and(|rt| rt.refs.contains_key(&child)) {
        return true;
    }
    let graph = match parent {
        RefTarget::KeyValue(i) => doc.key_value_items[i].graph.as_ref(),
        RefTarget::Form(i) => doc.form_items[i].graph.as_ref(),
        _ => None,
    };
    graph.is_some_and(|g| g.cells.iter().any(|c| c.item_ref.as_deref() == Some(child_ref)))
}

fn validate_parent_symmetry(doc: &RawDocument, index: &ValidationIndex) -> Result<(), PipestreamError> {
    for target in all_arena_targets(doc) {
        if let Some(parent_raw) = parent_of(doc, target).filter(|s| !s.is_empty()) {
            let self_ref = ref_name(doc, target);
            let pt = resolve_ref(doc, self_ref, parent_raw)?;
            if !parent_owns_child(doc, index, pt, target, self_ref) {
                return Err(bad(
                    self_ref,
                    format!("declared parent '{parent_raw}' does not list '{self_ref}' in children or owned cells"),
                ));
            }
        }
    }
    Ok(())
}

fn check_acyclic(
    doc: &RawDocument,
    t: RefTarget,
    active: &mut BTreeSet<RefTarget>,
    done: &mut BTreeSet<RefTarget>,
) -> Result<(), PipestreamError> {
    if !active.insert(t) {
        return Err(bad(ref_name(doc, t), "cycle detected in document children hierarchy"));
    }
    if active.len() > 128 {
        return Err(bad(ref_name(doc, t), "document hierarchy depth exceeds maximum 128"));
    }
    if done.insert(t) {
        for raw in children_of(doc, t) {
            let child = resolve_item_ref(doc, ref_name(doc, t), raw)?;
            check_acyclic(doc, child, active, done)?;
        }
    }
    active.remove(&t);
    Ok(())
}

fn validate_pages_and_roots(doc: &RawDocument, index: &mut ValidationIndex) -> Result<(), PipestreamError> {
    for (&k, page) in &doc.pages {
        let label = format!("pages[{k}]");
        if k < 1 || (page.page_no != 0 && page.page_no != k) {
            return Err(bad(&label, format!("invalid page key {k} / page_no {}", page.page_no)));
        }
        if let Some(sz) = &page.size {
            check_f32_finite(&label, "size.width", sz.width)?;
            check_f32_finite(&label, "size.height", sz.height)?;
            if sz.width < 0.0 || sz.height < 0.0 {
                return Err(bad(&label, format!("negative page size ({}, {})", sz.width, sz.height)));
            }
        }
    }
    if doc.body.is_none() && doc.furniture.is_none() && all_arena_targets(doc).next().is_some() {
        return Err(bad("#/body", "document contains arena items without a body or furniture root"));
    }
    for (root_opt, expected, root_target) in
        [(doc.body.as_ref(), "#/body", RefTarget::Body), (doc.furniture.as_ref(), "#/furniture", RefTarget::Furniture)]
    {
        if let Some(root) = root_opt {
            if !root.self_ref.is_empty() && root.self_ref != expected {
                return Err(bad(&root.self_ref, format!("root self_ref must be '{expected}'")));
            }
            if root.parent.as_deref().is_some_and(|s| !s.is_empty()) {
                return Err(bad(expected, format!("root container '{expected}' cannot declare a parent")));
            }
            validate_track_sources(expected, &root.track_sources)?;
            validate_links(
                doc,
                index,
                LinkSpec {
                    self_ref: expected,
                    self_target: root_target,
                    parent: None,
                    children: &root.children,
                    captions: &[],
                    footnotes: &[],
                    references: &[],
                },
            )?;
        }
    }
    Ok(())
}

/// Validates every arena, root container, `$ref` pointer, coordinate, table grid,
/// parent-child symmetry link, and hierarchy edge in `doc`.
pub(super) fn validate_document(doc: &RawDocument) -> Result<ValidationIndex, PipestreamError> {
    check_document_table_budget(doc)?;
    let mut index = ValidationIndex::default();
    let mut table_budget = TableBudget::default();
    validate_pages_and_roots(doc, &mut index)?;
    for (i, g) in doc.groups.iter().enumerate() {
        validate_group_arena(doc, &mut index, i, g)?;
    }
    for (i, t) in doc.texts.iter().enumerate() {
        validate_text_item(doc, &mut index, i, t)?;
    }
    for (i, t) in doc.tables.iter().enumerate() {
        validate_table_arena(doc, &mut index, &mut table_budget, i, t)?;
    }
    for (i, p) in doc.pictures.iter().enumerate() {
        validate_picture_arena(doc, &mut index, &mut table_budget, i, p)?;
    }
    for (i, kv) in doc.key_value_items.iter().enumerate() {
        validate_kv_arena(doc, &mut index, "key_value_items", i, RefTarget::KeyValue(i), kv)?;
    }
    for (i, f) in doc.form_items.iter().enumerate() {
        validate_kv_arena(doc, &mut index, "form_items", i, RefTarget::Form(i), f)?;
    }
    validate_field_arenas(doc, &mut index, &doc.field_regions, &doc.field_items, &doc.tracks)?;
    validate_parent_symmetry(doc, &index)?;

    let mut active = BTreeSet::new();
    let mut done = BTreeSet::new();
    let roots = doc
        .body
        .iter()
        .map(|_| RefTarget::Body)
        .chain(doc.furniture.iter().map(|_| RefTarget::Furniture))
        .chain(all_arena_targets(doc));
    for root in roots {
        check_acyclic(doc, root, &mut active, &mut done)?;
    }
    if let Some((owner, dup)) = index.duplicate_parents.first() {
        return Err(bad(owner, format!("duplicate DAG reference to '{dup}' across children lists")));
    }
    Ok(index)
}
