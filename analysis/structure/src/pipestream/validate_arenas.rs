//! Whole-document arena and hierarchy validation for `ai.pipestream.document.v1.Document`.

use std::collections::BTreeSet;

use super::PipestreamError;
use super::types::{
    BaseTextItem, DocItemLabel, FieldItem, FieldRegionItem, GroupItem, KeyValueItem, PictureItem, RawDocument,
    TableItem, TextVariant, TrackItem,
};
use super::validate::{
    RefTarget, ValidationIndex, bad, check_f32_finite, resolve_item_ref, resolve_ref, validate_graph,
    validate_media_ref, validate_prov, validate_table_data, validate_track_sources,
};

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
    validate_prov(&doc.pages, &base.self_ref, &base.prov)?;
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
    let expected = format!("#/groups/{i}");
    expect_self_ref(&g.self_ref, &expected)?;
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
    i: usize,
    t: &TableItem,
) -> Result<(), PipestreamError> {
    let expected = format!("#/tables/{i}");
    expect_self_ref(&t.self_ref, &expected)?;
    validate_prov(&doc.pages, &t.self_ref, &t.prov)?;
    validate_track_sources(&t.self_ref, &t.track_sources)?;
    if let Some(d) = &t.data {
        validate_table_data(doc, &t.self_ref, d)?;
    }
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &t.self_ref,
            self_target: RefTarget::Table(i),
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
    i: usize,
    p: &PictureItem,
) -> Result<(), PipestreamError> {
    let expected = format!("#/pictures/{i}");
    expect_self_ref(&p.self_ref, &expected)?;
    validate_prov(&doc.pages, &p.self_ref, &p.prov)?;
    validate_track_sources(&p.self_ref, &p.track_sources)?;
    if let Some(chart) = &p.tabular_chart
        && let Some(data) = &chart.chart_data
    {
        validate_table_data(doc, &p.self_ref, data)?;
    }
    validate_links(
        doc,
        index,
        LinkSpec {
            self_ref: &p.self_ref,
            self_target: RefTarget::Picture(i),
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
    let expected = format!("#/{arena}/{i}");
    expect_self_ref(&kv.self_ref, &expected)?;
    validate_prov(&doc.pages, &kv.self_ref, &kv.prov)?;
    validate_track_sources(&kv.self_ref, &kv.track_sources)?;
    if let Some(g) = &kv.graph {
        validate_graph(doc, &kv.self_ref, g)?;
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
        validate_prov(&doc.pages, &reg.self_ref, &reg.prov)?;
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
        validate_prov(&doc.pages, &f.self_ref, &f.prov)?;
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
        validate_prov(&doc.pages, &tr.self_ref, &tr.prov)?;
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

pub(super) fn children_of(doc: &RawDocument, t: RefTarget) -> &[String] {
    match t {
        RefTarget::Body => doc.body.as_ref().map_or(&[], |g| &g.children),
        RefTarget::Furniture => doc.furniture.as_ref().map_or(&[], |g| &g.children),
        RefTarget::Group(i) => &doc.groups[i].children,
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().map_or(&[], |v| &v.base().children),
        RefTarget::Picture(i) => &doc.pictures[i].children,
        RefTarget::Table(i) => &doc.tables[i].children,
        RefTarget::KeyValue(i) => &doc.key_value_items[i].children,
        RefTarget::Form(i) => &doc.form_items[i].children,
        RefTarget::FieldRegion(i) => &doc.field_regions[i].children,
        RefTarget::FieldItem(i) => &doc.field_items[i].children,
        RefTarget::Track(i) => &doc.tracks[i].children,
    }
}

pub(super) fn ref_name(doc: &RawDocument, t: RefTarget) -> &str {
    match t {
        RefTarget::Body => "#/body",
        RefTarget::Furniture => "#/furniture",
        RefTarget::Group(i) => &doc.groups[i].self_ref,
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().map_or("#/texts/?", |v| &v.base().self_ref),
        RefTarget::Picture(i) => &doc.pictures[i].self_ref,
        RefTarget::Table(i) => &doc.tables[i].self_ref,
        RefTarget::KeyValue(i) => &doc.key_value_items[i].self_ref,
        RefTarget::Form(i) => &doc.form_items[i].self_ref,
        RefTarget::FieldRegion(i) => &doc.field_regions[i].self_ref,
        RefTarget::FieldItem(i) => &doc.field_items[i].self_ref,
        RefTarget::Track(i) => &doc.tracks[i].self_ref,
    }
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

/// Validates every arena, root container, `$ref` pointer, coordinate, table grid,
/// and hierarchy edge in `doc`.
pub(super) fn validate_document(doc: &RawDocument) -> Result<ValidationIndex, PipestreamError> {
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
    let has_items = !doc.groups.is_empty()
        || !doc.texts.is_empty()
        || !doc.pictures.is_empty()
        || !doc.tables.is_empty()
        || !doc.key_value_items.is_empty()
        || !doc.form_items.is_empty()
        || !doc.field_regions.is_empty()
        || !doc.field_items.is_empty()
        || !doc.tracks.is_empty();
    if doc.body.is_none() && doc.furniture.is_none() && has_items {
        return Err(bad("#/body", "document contains arena items without a body or furniture root"));
    }
    let mut index = ValidationIndex::default();
    if let Some(body) = &doc.body {
        if !body.self_ref.is_empty() && body.self_ref != "#/body" {
            return Err(bad(&body.self_ref, "body root self_ref must be '#/body'"));
        }
        validate_track_sources("#/body", &body.track_sources)?;
        validate_links(
            doc,
            &mut index,
            LinkSpec {
                self_ref: "#/body",
                self_target: RefTarget::Body,
                parent: body.parent.as_deref(),
                children: &body.children,
                captions: &[],
                footnotes: &[],
                references: &[],
            },
        )?;
    }
    if let Some(furn) = &doc.furniture {
        if !furn.self_ref.is_empty() && furn.self_ref != "#/furniture" {
            return Err(bad(&furn.self_ref, "furniture root self_ref must be '#/furniture'"));
        }
        validate_track_sources("#/furniture", &furn.track_sources)?;
        validate_links(
            doc,
            &mut index,
            LinkSpec {
                self_ref: "#/furniture",
                self_target: RefTarget::Furniture,
                parent: furn.parent.as_deref(),
                children: &furn.children,
                captions: &[],
                footnotes: &[],
                references: &[],
            },
        )?;
    }
    for (i, g) in doc.groups.iter().enumerate() {
        validate_group_arena(doc, &mut index, i, g)?;
    }
    for (i, t) in doc.texts.iter().enumerate() {
        validate_text_item(doc, &mut index, i, t)?;
    }
    for (i, p) in doc.pictures.iter().enumerate() {
        validate_picture_arena(doc, &mut index, i, p)?;
    }
    for (i, t) in doc.tables.iter().enumerate() {
        validate_table_arena(doc, &mut index, i, t)?;
    }
    for (i, kv) in doc.key_value_items.iter().enumerate() {
        validate_kv_arena(doc, &mut index, "key_value_items", i, RefTarget::KeyValue(i), kv)?;
    }
    for (i, f) in doc.form_items.iter().enumerate() {
        validate_kv_arena(doc, &mut index, "form_items", i, RefTarget::Form(i), f)?;
    }
    validate_field_arenas(doc, &mut index, &doc.field_regions, &doc.field_items, &doc.tracks)?;

    let mut active = BTreeSet::new();
    let mut done = BTreeSet::new();
    if doc.body.is_some() {
        check_acyclic(doc, RefTarget::Body, &mut active, &mut done)?;
    }
    if doc.furniture.is_some() {
        check_acyclic(doc, RefTarget::Furniture, &mut active, &mut done)?;
    }
    for i in 0..doc.groups.len() {
        check_acyclic(doc, RefTarget::Group(i), &mut active, &mut done)?;
    }
    for i in 0..doc.texts.len() {
        check_acyclic(doc, RefTarget::Text(i), &mut active, &mut done)?;
    }
    for i in 0..doc.pictures.len() {
        check_acyclic(doc, RefTarget::Picture(i), &mut active, &mut done)?;
    }
    for i in 0..doc.tables.len() {
        check_acyclic(doc, RefTarget::Table(i), &mut active, &mut done)?;
    }
    for i in 0..doc.key_value_items.len() {
        check_acyclic(doc, RefTarget::KeyValue(i), &mut active, &mut done)?;
    }
    for i in 0..doc.form_items.len() {
        check_acyclic(doc, RefTarget::Form(i), &mut active, &mut done)?;
    }
    for i in 0..doc.field_regions.len() {
        check_acyclic(doc, RefTarget::FieldRegion(i), &mut active, &mut done)?;
    }
    for i in 0..doc.field_items.len() {
        check_acyclic(doc, RefTarget::FieldItem(i), &mut active, &mut done)?;
    }
    for i in 0..doc.tracks.len() {
        check_acyclic(doc, RefTarget::Track(i), &mut active, &mut done)?;
    }
    if let Some((owner, dup)) = index.duplicate_parents.first() {
        return Err(bad(owner, format!("duplicate DAG reference to '{dup}' across children lists")));
    }
    Ok(index)
}
