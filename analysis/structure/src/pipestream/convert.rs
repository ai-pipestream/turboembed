//! Reading-order layout builder and `turbo-analysis-layers` assembly for
//! `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeSet, HashSet};

use turbo_analysis::{Ix, Layer, OffsetTable, Span, Spans, ViewId, ViewTextDigest};
use turbo_analysis_layers::{Block, Boilerplate, BoilerplateKind, KeyValuePairs, LayoutBoxes, Structure, Tables};

use super::convert_graph::emit_kv_item;
use super::convert_kv::{emit_field_item, walk_field_children, walk_plain_children};
use super::convert_plan::{GraphPlan, build_graph_plan};
use super::convert_tables::trim_ws;
use super::locate::{MediaTimeRange, SeededItem};
use super::prov::{ResolvedProv, extract_media_time, furniture_kind, record_prov_layout_boxes, resolve_own_prov};
use super::types::{DocItemLabel, RawDocument};
use super::validate::{RefTarget, ValidationIndex, all_arena_targets, bad, children_of, ref_name, resolve_item_ref};
use super::validate_arenas::validate_document;
use super::{PipestreamError, PipestreamSeed};

/// Maximum UTF-8 bytes emitted into a single laid-out document view during conversion.
const MAX_LAID_OUT_TEXT_BYTES: usize = 128 << 20;

pub(super) struct LeafSpec<'a> {
    pub(super) self_ref: &'a str,
    pub(super) container_ref: Option<&'a str>,
    pub(super) label: &'static str,
    pub(super) raw_text: &'a str,
    pub(super) kind: Block,
    pub(super) depth: u8,
    pub(super) prov: &'a ResolvedProv,
}

#[derive(Copy, Clone)]
pub(super) struct WalkContext<'a> {
    pub(super) page: Option<u32>,
    pub(super) media_time: Option<&'a MediaTimeRange>,
    pub(super) furniture: Option<BoilerplateKind>,
}

pub(super) struct Container {
    pub(super) kind: Block,
    pub(super) depth: u8,
    pub(super) block_ix: Option<usize>,
    pub(super) items_laid: usize,
    pub(super) implicit: bool,
    pub(super) furniture: Option<BoilerplateKind>,
}

pub(super) struct Builder<'a> {
    pub(super) doc: &'a RawDocument,
    pub(super) index: ValidationIndex,
    pub(super) plan: GraphPlan,
    pub(super) text: String,
    pub(super) items: Vec<SeededItem>,
    pub(super) spans: Vec<(u32, u32)>,
    pub(super) kind: Vec<Block>,
    pub(super) parent: Vec<Option<usize>>,
    pub(super) depth: Vec<u8>,
    pub(super) boilerplate_kind: Vec<Option<BoilerplateKind>>,
    pub(super) boilerplate_score: Vec<f32>,
    sections: Vec<usize>,
    containers: Vec<Container>,
    pub(super) tables: Tables,
    pub(super) layout_boxes: LayoutBoxes,
    pub(super) kv_pairs: KeyValuePairs,
    visited: Vec<u8>,
    box_emitted: Vec<u8>,
    emitted_ext_pairs: HashSet<(RefTarget, RefTarget)>,
    active: Vec<u8>,
    active_depth: usize,
}

impl<'a> Builder<'a> {
    fn new(doc: &'a RawDocument, index: ValidationIndex, plan: GraphPlan) -> Self {
        let slots = index.total_slots();
        let cap = slots.saturating_sub(2);
        Self {
            doc,
            index,
            plan,
            text: String::with_capacity(cap.saturating_mul(16)),
            items: Vec::with_capacity(cap),
            spans: Vec::with_capacity(cap),
            kind: Vec::with_capacity(cap),
            parent: Vec::with_capacity(cap),
            depth: Vec::with_capacity(cap),
            boilerplate_kind: Vec::with_capacity(cap),
            boilerplate_score: Vec::with_capacity(cap),
            sections: Vec::new(),
            containers: Vec::new(),
            tables: Tables::new(ViewId::SOURCE),
            layout_boxes: LayoutBoxes::new(ViewId::SOURCE),
            kv_pairs: KeyValuePairs::new(ViewId::SOURCE),
            visited: vec![0; slots],
            box_emitted: vec![0; slots],
            emitted_ext_pairs: HashSet::new(),
            active: vec![0; slots],
            active_depth: 0,
        }
    }

    pub(super) fn is_visited(&self, target: RefTarget) -> bool {
        self.visited[self.index.slot(target)] != 0
    }

    pub(super) fn claim_target_boxes(&mut self, target: RefTarget) -> bool {
        let slot = self.index.slot(target);
        std::mem::replace(&mut self.box_emitted[slot], 1) == 0
    }

    pub(super) fn claim_ext_graph_pair(&mut self, kt: RefTarget, vt: RefTarget) -> bool {
        self.emitted_ext_pairs.insert((kt, vt))
    }

    pub(super) fn pos(&self) -> u32 {
        self.text.len() as u32
    }

    pub(super) fn push_container(&mut self, c: Container) {
        self.containers.push(c);
    }

    pub(super) fn finish_list_item_container(&mut self, li_ix: Option<usize>) {
        self.close_implicit_list();
        let popped = self.containers.pop();
        if li_ix.is_none() {
            if popped.is_some_and(|c| c.block_ix.is_some()) {
                if let Some(list_c) = self.containers.last_mut() {
                    list_c.items_laid += 1;
                }
            } else if self.containers.last().is_some_and(|c| c.implicit && c.block_ix.is_none() && c.items_laid == 0) {
                self.containers.pop();
            }
        }
    }

    pub(super) fn pop_container(&mut self) {
        self.containers.pop();
    }

    pub(super) fn ensure_list_container(&mut self, furniture: Option<BoilerplateKind>) -> u8 {
        if !self.containers.last().is_some_and(|c| c.kind == Block::List) {
            let depth = self.next_depth(Block::List);
            self.containers.push(Container {
                kind: Block::List,
                depth,
                block_ix: None,
                items_laid: 0,
                implicit: true,
                furniture,
            });
        }
        self.containers.last().map_or(1, |c| c.depth)
    }

    pub(super) fn push_raw(&mut self, s: &str, self_ref: &str) -> Result<(), PipestreamError> {
        let next_len = self.text.len().saturating_add(s.len());
        if next_len > MAX_LAID_OUT_TEXT_BYTES || u32::try_from(next_len).is_err() {
            return Err(bad(
                self_ref,
                format!("laid-out document text length {next_len} exceeds {MAX_LAID_OUT_TEXT_BYTES} byte limit"),
            ));
        }
        self.text.push_str(s);
        Ok(())
    }

    pub(super) fn separate_block(&mut self) -> Result<(), PipestreamError> {
        if !self.text.is_empty() {
            let sep = if self.containers.last().is_some_and(|c| c.kind == Block::List && c.items_laid > 0) {
                "\n"
            } else {
                "\n\n"
            };
            self.push_raw(sep, "#/body")?;
        }
        if let Some(c) = self.containers.last_mut() {
            c.items_laid += 1;
        }
        Ok(())
    }

    fn separate_list_item(
        &mut self,
        self_ref: &str,
        list_furniture: Option<BoilerplateKind>,
    ) -> Result<u8, PipestreamError> {
        let list_depth = self.ensure_list_container(list_furniture);
        let has_prev = self.containers.last().is_some_and(|c| c.items_laid > 0);
        if !self.text.is_empty() {
            self.push_raw(if has_prev { "\n" } else { "\n\n" }, self_ref)?;
        }
        if let Some(c) = self.containers.last_mut() {
            c.items_laid += 1;
        }
        Ok(list_depth)
    }

    pub(super) fn close_implicit_list(&mut self) {
        while self.containers.last().is_some_and(|c| c.implicit) {
            self.containers.pop();
        }
    }

    pub(super) fn next_depth(&self, target: Block) -> u8 {
        let cur = self.containers.iter().rev().find(|c| c.kind == target).map_or(0u8, |c| c.depth);
        cur.saturating_add(1).max(1)
    }

    fn close_sections(&mut self, min_depth: u8) {
        while let Some(&top) = self.sections.last() {
            if self.depth[top] < min_depth {
                break;
            }
            self.sections.pop();
        }
    }

    pub(super) fn push_block(
        &mut self,
        start: u32,
        kind: Block,
        depth: u8,
        parent: Option<usize>,
        furniture: Option<BoilerplateKind>,
    ) -> usize {
        self.spans.push((start, start));
        self.kind.push(kind);
        self.parent.push(parent);
        self.depth.push(depth);
        self.boilerplate_kind.push(furniture);
        self.boilerplate_score.push(if furniture.is_some() { 1.0 } else { 0.0 });
        self.spans.len() - 1
    }

    pub(super) fn set_block_end(&mut self, ix: usize, end: u32) {
        self.spans[ix].1 = self.spans[ix].1.max(end);
    }

    pub(super) fn finish_last_block(&mut self, end: u32) {
        let ix = self.spans.len() - 1;
        self.set_block_end(ix, end);
    }

    pub(super) fn extend_ancestors(&mut self, mut cur: Option<usize>, end: u32) {
        while let Some(ix) = cur {
            self.spans[ix].1 = self.spans[ix].1.max(end);
            cur = self.parent[ix];
        }
    }

    pub(super) fn materialize_containers(&mut self, start: u32) -> Option<usize> {
        let mut parent = self.sections.last().copied();
        for i in 0..self.containers.len() {
            if let Some(ix) = self.containers[i].block_ix {
                parent = Some(ix);
            } else {
                let kind = self.containers[i].kind;
                let depth = self.containers[i].depth;
                let c_furn = self.containers[i].furniture;
                let ix = self.push_block(start, kind, depth, parent, c_furn);
                self.containers[i].block_ix = Some(ix);
                parent = Some(ix);
            }
        }
        parent
    }

    pub(super) fn emit_leaf_block(
        &mut self,
        spec: LeafSpec<'_>,
        cx: WalkContext<'_>,
    ) -> Result<Option<usize>, PipestreamError> {
        let LeafSpec { self_ref, container_ref, label, raw_text, kind, depth, prov } = spec;
        let WalkContext { media_time, furniture, .. } = cx;
        let text = trim_ws(raw_text);
        if text.is_empty() {
            return Ok(None);
        }
        let (start, parent, eff_depth) = if kind == Block::ListItem {
            let d = self.separate_list_item(self_ref, furniture)?;
            let s = self.pos();
            let p = self.materialize_containers(s);
            (s, p, d)
        } else {
            self.close_implicit_list();
            self.separate_block()?;
            let s = self.pos();
            let p = if kind == Block::Heading && self.containers.is_empty() && furniture.is_none() {
                self.close_sections(depth);
                let sec = self.push_block(s, Block::Section, depth, self.sections.last().copied(), None);
                self.sections.push(sec);
                Some(sec)
            } else {
                self.materialize_containers(s)
            };
            (s, p, depth)
        };
        let b_ix = self.push_block(start, kind, eff_depth, parent, furniture);
        self.push_raw(text, self_ref)?;
        let end = self.pos();
        self.set_block_end(b_ix, end);
        self.extend_ancestors(parent, end);

        let span = Span::new(start, end);
        record_prov_layout_boxes(&mut self.layout_boxes, self_ref, span, raw_text, text, prov)?;
        self.items.push(SeededItem {
            self_ref: self_ref.to_owned(),
            container_ref: container_ref.map(str::to_owned),
            label,
            span,
            page: prov.page,
            pages: prov.pages.clone(),
            bbox: prov.bbox,
            bboxes: prov.bboxes.clone(),
            cell: None,
            media_time: media_time.cloned(),
            furniture: furniture.is_some(),
        });
        Ok(Some(b_ix))
    }

    pub(super) fn mark_visited(&mut self, raw_ref: &str, target: RefTarget) -> Result<(), PipestreamError> {
        let slot = self.index.slot(target);
        if self.active[slot] != 0 {
            return Err(bad(raw_ref, "cycle detected in document reference walk"));
        }
        if self.visited[slot] != 0 {
            return Err(bad(raw_ref, "duplicate DAG reference; target already visited"));
        }
        self.visited[slot] = 1;
        Ok(())
    }

    pub(super) fn mark_subtree_visited(&mut self, raw_ref: &str, target: RefTarget) -> Result<(), PipestreamError> {
        if self.active_depth >= 128 {
            return Err(bad(raw_ref, "reference nesting exceeds maximum depth 128"));
        }
        self.mark_visited(raw_ref, target)?;
        let slot = self.index.slot(target);
        self.active[slot] = 1;
        self.active_depth += 1;
        let doc = self.doc;
        for c in children_of(doc, target) {
            let ct = resolve_item_ref(doc, raw_ref, c)?;
            self.mark_subtree_visited(c, ct)?;
        }
        self.active_depth -= 1;
        self.active[slot] = 0;
        Ok(())
    }

    pub(super) fn walk_target(
        &mut self,
        raw_ref: &str,
        target: RefTarget,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        if self.plan.is_delegated(target) {
            return Ok(());
        }
        if self.active_depth >= 128 {
            return Err(bad(raw_ref, "reference nesting exceeds maximum depth 128"));
        }
        self.mark_visited(raw_ref, target)?;
        let slot = self.index.slot(target);
        self.active[slot] = 1;
        self.active_depth += 1;
        let res = match target {
            RefTarget::Body | RefTarget::Furniture => Err(bad(raw_ref, "unexpected root reference inside walk")),
            RefTarget::Group(i) => self.visit_group(&self.doc.groups[i], cx),
            RefTarget::Text(i) => self.visit_text(target, i, cx),
            RefTarget::Table(i) => self.visit_table(target, &self.doc.tables[i], cx),
            RefTarget::Picture(i) => self.visit_picture(target, &self.doc.pictures[i], cx),
            RefTarget::KeyValue(i) => emit_kv_item(self, target, &self.doc.key_value_items[i], "key_value_region", cx),
            RefTarget::Form(i) => emit_kv_item(self, target, &self.doc.form_items[i], "form", cx),
            RefTarget::FieldRegion(i) => {
                let reg = &self.doc.field_regions[i];
                let furn = furniture_kind(cx.furniture, reg.content_layer, reg.label);
                let own_prov = resolve_own_prov(&self.doc.pages, &reg.prov, cx.page);
                let time = extract_media_time(&reg.track_sources, &reg.prov, cx.media_time);
                let child_cx = WalkContext { page: own_prov.page, media_time: time.as_ref(), furniture: furn };
                walk_field_children(self, &reg.self_ref, None, &reg.children, &BTreeSet::new(), child_cx)
            }
            RefTarget::FieldItem(i) => emit_field_item(self, &self.doc.field_items[i], cx),
            RefTarget::Track(i) => self.visit_track(&self.doc.tracks[i], cx),
        };
        self.active_depth -= 1;
        self.active[slot] = 0;
        res
    }

    fn check_all_arenas_visited(&self) -> Result<(), PipestreamError> {
        for target in all_arena_targets(self.doc) {
            if self.visited[self.index.slot(target)] == 0 {
                return Err(bad(
                    ref_name(self.doc, target),
                    "unreferenced arena item is not reachable from #/body or #/furniture",
                ));
            }
        }
        Ok(())
    }
}

pub(super) fn convert_document(doc: RawDocument) -> Result<PipestreamSeed, PipestreamError> {
    let index = validate_document(&doc)?;
    let plan = build_graph_plan(&doc, &index)?;
    let mut b = Builder::new(&doc, index, plan);

    if let Some(body) = &doc.body {
        let furn = furniture_kind(None, body.content_layer, DocItemLabel::Unspecified);
        let time = extract_media_time(&body.track_sources, &[], None);
        let cx = WalkContext { page: None, media_time: time.as_ref(), furniture: furn };
        walk_plain_children(&mut b, "#/body", &body.children, cx)?;
    }
    b.close_implicit_list();
    b.close_sections(0);

    if let Some(furn_root) = &doc.furniture {
        let time = extract_media_time(&furn_root.track_sources, &[], None);
        let cx = WalkContext { page: None, media_time: time.as_ref(), furniture: Some(BoilerplateKind::Template) };
        walk_plain_children(&mut b, "#/furniture", &furn_root.children, cx)?;
        b.close_implicit_list();
    }

    b.check_all_arenas_visited()?;

    let Builder {
        text,
        items,
        spans: raw_spans,
        kind,
        parent: raw_parent,
        depth,
        boilerplate_kind,
        boilerplate_score,
        tables,
        layout_boxes,
        kv_pairs,
        ..
    } = b;
    let mut spans = Spans::with_capacity(ViewId::SOURCE, raw_spans.len());
    for &(s, e) in &raw_spans {
        spans.push(Span::new(s, e));
    }
    let parent = raw_parent.into_iter().map(|p| p.map(|ix| Ix::new(ix as u32))).collect();
    let structure = Structure { spans, kind, parent, depth };
    let boilerplate = Boilerplate::<Structure>::new(boilerplate_kind, boilerplate_score);

    structure.check().map_err(|e| PipestreamError::Layer { layer: Structure::ID, detail: e })?;
    tables.check().map_err(|e| PipestreamError::Layer { layer: Tables::ID, detail: e })?;
    layout_boxes.check().map_err(|e| PipestreamError::Layer { layer: LayoutBoxes::ID, detail: e })?;
    kv_pairs.check().map_err(|e| PipestreamError::Layer { layer: KeyValuePairs::ID, detail: e })?;
    boilerplate.check().map_err(|e| PipestreamError::Layer { layer: Boilerplate::<Structure>::ID, detail: e })?;

    let offsets = OffsetTable::build(&text);
    let text_digest = ViewTextDigest(turbo_sha256::sha256(text.as_bytes()));

    Ok(PipestreamSeed {
        name: doc.name,
        origin: doc.origin,
        parse: doc.parse,
        source_title: doc.source_title,
        source_language: doc.source_language,
        text,
        offsets,
        text_digest,
        items,
        structure,
        tables,
        layout_boxes,
        key_value_pairs: kv_pairs,
        boilerplate,
    })
}
