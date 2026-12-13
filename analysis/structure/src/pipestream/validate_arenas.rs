//! Whole-document arena and hierarchy validation for `ai.pipestream.document.v1.Document`.

use super::PipestreamError;
use super::prov::effective_text_and_orig;
use super::types::{
    BaseTextItem, DocItemLabel, FieldItem, FieldRegionItem, GroupItem, MediaRef, ProvenanceItem, RawDocument,
    TextVariant, TrackItem, TrackSource,
};
use super::validate::{
    RefTarget, ValidationIndex, all_arena_targets, bad, check_f32_finite, children_of, parent_of,
    parse_canonical_index, ref_name, resolve_item_ref, resolve_ref, validate_graph, validate_prov,
};
use super::validate_tables::{TableBudget, TableResolveSpec, check_document_table_budget, resolve_table_data};

fn validate_track_sources(self_ref: &str, sources: &[TrackSource]) -> Result<(), PipestreamError> {
    for ts in sources {
        match (ts.start_time, ts.end_time) {
            (Some(s), Some(e)) => {
                if !s.is_finite() || !e.is_finite() {
                    return Err(bad(self_ref, "TrackSource has non-finite start_time or end_time"));
                }
                if e < s {
                    return Err(bad(self_ref, format!("TrackSource is inverted: end_time {e} < start_time {s}")));
                }
            }
            (None, None) => {}
            _ => return Err(bad(self_ref, "TrackSource must set both start_time and end_time or neither")),
        }
    }
    Ok(())
}

fn validate_media_ref(self_ref: &str, media: &MediaRef, is_video: bool) -> Result<(), PipestreamError> {
    let valid_mime = if is_video { (9..=18).contains(&media.mimetype) } else { (1..=8).contains(&media.mimetype) };
    if !valid_mime {
        return Err(bad(self_ref, format!("invalid media mimetype {} (video={is_video})", media.mimetype)));
    }
    let loc = media.url.as_deref().or(media.file_path.as_deref()).unwrap_or("");
    if loc.trim().is_empty() {
        return Err(bad(self_ref, "MediaRef requires a non-empty url or file_path"));
    }
    if loc.trim_start().to_ascii_lowercase().starts_with("data:") {
        return Err(bad(self_ref, "MediaRef forbids inline data: URIs"));
    }
    Ok(())
}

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
        if !index.record_child(spec.self_target, ct) {
            index.duplicate_parents.push((spec.self_ref.to_owned(), c.clone()));
        }
    }
    for cap in spec.captions {
        let ct = resolve_item_ref(doc, spec.self_ref, cap)?;
        index.mark_caption(spec.self_target, ct);
    }
    for foot in spec.footnotes {
        let ft = resolve_item_ref(doc, spec.self_ref, foot)?;
        index.mark_footnote(spec.self_target, ft);
    }
    for r in spec.references {
        let _ = resolve_item_ref(doc, spec.self_ref, r)?;
    }
    Ok(())
}

fn expect_arena_ref(actual: &str, arena: &str, idx: usize) -> Result<(), PipestreamError> {
    if let Some(rest) = actual.strip_prefix("#/")
        && let Some((a, idx_str)) = rest.split_once('/')
        && a == arena
        && parse_canonical_index(idx_str) == Some(idx)
    {
        return Ok(());
    }
    let expected = format!("#/{arena}/{idx}");
    if actual.is_empty() {
        return Err(bad(&expected, format!("missing self_ref (expected '{expected}')")));
    }
    Err(bad(actual, format!("self_ref '{actual}' does not match arena slot '{expected}'")))
}

fn validate_text_item(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    i: usize,
    item: &BaseTextItem,
) -> Result<(), PipestreamError> {
    let Some(variant) = &item.variant else {
        return Err(bad(&format!("#/texts/{i}"), "BaseTextItem has no active item oneof variant"));
    };
    let base = variant.base();
    if matches!(variant, TextVariant::FieldHeading { .. })
        || matches!(base.label, DocItemLabel::FieldHeading | DocItemLabel::FieldKey)
    {
        index.has_field_keys = true;
    }
    expect_arena_ref(&base.self_ref, "texts", i)?;
    if let TextVariant::SectionHeader { level, .. } | TextVariant::FieldHeading { level, .. } = variant {
        let eff = if *level == 0 { 1 } else { *level };
        if *level < 0 || eff > 254 {
            return Err(bad(&base.self_ref, format!("heading level {level} is outside 0..=254")));
        }
    }
    if !base.prov.is_empty() {
        let (eff_text, eff_orig) = effective_text_and_orig(&base.text, &base.orig);
        let max_chars = if !eff_text.is_empty() {
            eff_text.chars().count().max(eff_orig.chars().count())
        } else {
            base.text.chars().count().max(base.orig.chars().count())
        };
        validate_prov(&doc.pages, &base.self_ref, &base.prov, Some(max_chars))?;
    }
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
    expect_arena_ref(&g.self_ref, "groups", i)?;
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

fn validate_item_meta(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    arena: &str,
    idx: usize,
    prov: &[ProvenanceItem],
    sources: &[TrackSource],
    spec: LinkSpec<'_>,
) -> Result<(), PipestreamError> {
    expect_arena_ref(spec.self_ref, arena, idx)?;
    validate_prov(&doc.pages, spec.self_ref, prov, None)?;
    validate_track_sources(spec.self_ref, sources)?;
    validate_links(doc, index, spec)
}

fn validate_field_arenas(
    doc: &RawDocument,
    index: &mut ValidationIndex,
    regions: &[FieldRegionItem],
    fields: &[FieldItem],
    tracks: &[TrackItem],
) -> Result<(), PipestreamError> {
    for (i, r) in regions.iter().enumerate() {
        let spec = LinkSpec {
            self_ref: &r.self_ref,
            self_target: RefTarget::FieldRegion(i),
            parent: r.parent.as_deref(),
            children: &r.children,
            captions: &[],
            footnotes: &[],
            references: &[],
        };
        validate_item_meta(doc, index, "field_regions", i, &r.prov, &r.track_sources, spec)?;
    }
    for (i, f) in fields.iter().enumerate() {
        let spec = LinkSpec {
            self_ref: &f.self_ref,
            self_target: RefTarget::FieldItem(i),
            parent: f.parent.as_deref(),
            children: &f.children,
            captions: &[],
            footnotes: &[],
            references: &[],
        };
        validate_item_meta(doc, index, "field_items", i, &f.prov, &f.track_sources, spec)?;
        if let Some(sel) = f.selected_index
            && (sel < 0 || (sel as usize) >= f.options.len())
        {
            return Err(bad(&f.self_ref, format!("selected_index {sel} out of range for {} options", f.options.len())));
        }
    }
    for (i, tr) in tracks.iter().enumerate() {
        let spec = LinkSpec {
            self_ref: &tr.self_ref,
            self_target: RefTarget::Track(i),
            parent: tr.parent.as_deref(),
            children: &tr.children,
            captions: &tr.captions,
            footnotes: &tr.footnotes,
            references: &tr.references,
        };
        validate_item_meta(doc, index, "tracks", i, &tr.prov, &tr.track_sources, spec)?;
        if !matches!(tr.label, DocItemLabel::Unspecified | DocItemLabel::Track) {
            return Err(bad(&tr.self_ref, format!("TrackItem carries non-track label '{}'", tr.label.as_str())));
        }
        if let Some(a) = &tr.audio {
            validate_media_ref(&tr.self_ref, a, false)?;
        }
        if let Some(v) = &tr.video {
            validate_media_ref(&tr.self_ref, v, true)?;
        }
    }
    Ok(())
}

fn validate_floating_arenas(doc: &RawDocument, index: &mut ValidationIndex) -> Result<(), PipestreamError> {
    for (i, t) in doc.tables.iter().enumerate() {
        let spec = LinkSpec {
            self_ref: &t.self_ref,
            self_target: RefTarget::Table(i),
            parent: t.parent.as_deref(),
            children: &t.children,
            captions: &t.captions,
            footnotes: &t.footnotes,
            references: &t.references,
        };
        validate_item_meta(doc, index, "tables", i, &t.prov, &t.track_sources, spec)?;
    }
    for (i, p) in doc.pictures.iter().enumerate() {
        let spec = LinkSpec {
            self_ref: &p.self_ref,
            self_target: RefTarget::Picture(i),
            parent: p.parent.as_deref(),
            children: &p.children,
            captions: &p.captions,
            footnotes: &p.footnotes,
            references: &p.references,
        };
        validate_item_meta(doc, index, "pictures", i, &p.prov, &p.track_sources, spec)?;
    }
    for (arena, items, ctor) in [
        ("key_value_items", &doc.key_value_items, RefTarget::KeyValue as fn(usize) -> RefTarget),
        ("form_items", &doc.form_items, RefTarget::Form as fn(usize) -> RefTarget),
    ] {
        for (i, kv) in items.iter().enumerate() {
            let spec = LinkSpec {
                self_ref: &kv.self_ref,
                self_target: ctor(i),
                parent: kv.parent.as_deref(),
                children: &kv.children,
                captions: &kv.captions,
                footnotes: &kv.footnotes,
                references: &kv.references,
            };
            validate_item_meta(doc, index, arena, i, &kv.prov, &kv.track_sources, spec)?;
        }
    }
    Ok(())
}

fn resolve_tables_and_graphs(doc: &RawDocument, index: &mut ValidationIndex) -> Result<(), PipestreamError> {
    let mut budget = TableBudget::default();
    let mut claimed_table = std::mem::take(&mut index.claimed_table_targets);
    for (i, t) in doc.tables.iter().enumerate() {
        if let Some(data) = &t.data {
            let owner_target = RefTarget::Table(i);
            let spec = TableResolveSpec { self_ref: &t.self_ref, owner_target, owner_prov: &t.prov, data };
            let resolved = resolve_table_data(doc, spec, &mut budget, index, &mut claimed_table)?;
            for &rt in resolved.refs.keys() {
                index.extra_owned_edges.insert((owner_target, rt));
            }
            index.resolved_tables.insert(owner_target, resolved);
        }
    }
    for (i, p) in doc.pictures.iter().enumerate() {
        if let Some(data) = p.tabular_chart.as_ref().and_then(|c| c.chart_data.as_ref()) {
            let owner_target = RefTarget::Picture(i);
            let spec = TableResolveSpec { self_ref: &p.self_ref, owner_target, owner_prov: &p.prov, data };
            let resolved = resolve_table_data(doc, spec, &mut budget, index, &mut claimed_table)?;
            for &rt in resolved.refs.keys() {
                index.extra_owned_edges.insert((owner_target, rt));
            }
            index.resolved_tables.insert(owner_target, resolved);
        }
    }
    index.claimed_table_targets = claimed_table;
    for (i, kv) in doc.key_value_items.iter().enumerate() {
        if let Some(g) = &kv.graph {
            validate_graph(doc, &kv.self_ref, RefTarget::KeyValue(i), g, index)?;
        }
    }
    for (i, f) in doc.form_items.iter().enumerate() {
        if let Some(g) = &f.graph {
            validate_graph(doc, &f.self_ref, RefTarget::Form(i), g, index)?;
        }
    }
    Ok(())
}

fn validate_parent_symmetry(doc: &RawDocument, index: &ValidationIndex) -> Result<(), PipestreamError> {
    for target in all_arena_targets(doc) {
        if let Some(parent_raw) = parent_of(doc, target).filter(|s| !s.is_empty()) {
            let self_ref = ref_name(doc, target);
            let pt = resolve_ref(doc, self_ref, parent_raw)?;
            if !index.owns_edge(pt, target) {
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
    index: &ValidationIndex,
    t: RefTarget,
    active: &mut [u8],
    active_depth: &mut usize,
    done: &mut [u8],
) -> Result<(), PipestreamError> {
    let slot = index.slot(t);
    if active[slot] != 0 {
        return Err(bad(ref_name(doc, t), "cycle detected in document children hierarchy"));
    }
    if *active_depth >= 128 {
        return Err(bad(ref_name(doc, t), "document hierarchy depth exceeds maximum 128"));
    }
    active[slot] = 1;
    *active_depth += 1;
    if done[slot] == 0 {
        done[slot] = 1;
        for raw in children_of(doc, t) {
            let child = resolve_item_ref(doc, ref_name(doc, t), raw)?;
            check_acyclic(doc, index, child, active, active_depth, done)?;
        }
    }
    *active_depth -= 1;
    active[slot] = 0;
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
    let mut index = ValidationIndex::for_doc(doc);
    validate_pages_and_roots(doc, &mut index)?;
    for (i, g) in doc.groups.iter().enumerate() {
        validate_group_arena(doc, &mut index, i, g)?;
    }
    for (i, t) in doc.texts.iter().enumerate() {
        validate_text_item(doc, &mut index, i, t)?;
    }
    validate_floating_arenas(doc, &mut index)?;
    validate_field_arenas(doc, &mut index, &doc.field_regions, &doc.field_items, &doc.tracks)?;
    resolve_tables_and_graphs(doc, &mut index)?;
    validate_parent_symmetry(doc, &index)?;

    let mut active = vec![0u8; index.total_slots()];
    let mut active_depth = 0usize;
    let mut done = vec![0u8; index.total_slots()];
    let roots = doc
        .body
        .iter()
        .map(|_| RefTarget::Body)
        .chain(doc.furniture.iter().map(|_| RefTarget::Furniture))
        .chain(all_arena_targets(doc));
    for root in roots {
        check_acyclic(doc, &index, root, &mut active, &mut active_depth, &mut done)?;
    }
    if let Some((owner, dup)) = index.duplicate_parents.first() {
        return Err(bad(owner, format!("duplicate DAG reference to '{dup}' across children lists")));
    }
    Ok(index)
}
