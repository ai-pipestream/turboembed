//! Per-node visitor methods on [`Builder`] for groups, text items, tables,
//! pictures, and media tracks.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis_layers::{Block, BoilerplateKind, PageBoundingBox};

use super::PipestreamError;
use super::convert::{Builder, Container, InheritedProv, LeafSpec, WalkContext};
use super::convert_kv::walk_field_children;
use super::convert_tables::{TableEmit, emit_resolved_table, trim_ws};
use super::locate::MediaTimeRange;
use super::types::{
    BoundingBox, ContentLayer, CoordOrigin, DocItemLabel, GroupItem, GroupLabel, PageItem, PictureItem, ProvenanceItem,
    TableItem, TextVariant, TrackItem, TrackSource,
};
use super::validate::{RefTarget, resolve_item_ref};

pub(super) fn normalize_bbox(pages: &BTreeMap<i32, PageItem>, page: u32, b: &BoundingBox) -> PageBoundingBox {
    let x0 = b.l.min(b.r) as f32;
    let x1 = b.l.max(b.r) as f32;
    let bottom_left = b.coord_origin == CoordOrigin::BottomLeft
        || b.coord_origin_raw.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("BOTTOMLEFT"));
    let (y0, y1) = if bottom_left {
        if let Some(h) = pages.get(&(page as i32)).and_then(|p| p.size.as_ref()).map(|s| s.height).filter(|&h| h > 0.0)
        {
            let ya = (h - b.t) as f32;
            let yb = (h - b.b) as f32;
            (ya.min(yb), ya.max(yb))
        } else {
            (b.t.min(b.b) as f32, b.t.max(b.b) as f32)
        }
    } else {
        (b.t.min(b.b) as f32, b.t.max(b.b) as f32)
    };
    PageBoundingBox::new(page, x0, y0, x1, y1)
}

pub(super) fn normalize_prov_slice(
    pages: &BTreeMap<i32, PageItem>,
    prov: &[ProvenanceItem],
    inherited: InheritedProv,
) -> InheritedProv {
    for p in prov {
        if p.has_page_no && p.page_no >= 1 {
            let page = p.page_no as u32;
            let bbox = p.bbox.as_ref().map(|b| normalize_bbox(pages, page, b));
            return (Some(page), bbox);
        }
    }
    inherited
}

pub(super) fn extract_media_time(
    sources: &[TrackSource],
    prov: &[ProvenanceItem],
    inherited: Option<&MediaTimeRange>,
) -> Option<MediaTimeRange> {
    for ts in sources {
        if let (Some(s), Some(e)) = (ts.start_time, ts.end_time) {
            let speaker = ts.voice.clone().or_else(|| ts.identifier.clone());
            return Some(MediaTimeRange { start_time: s, end_time: e, speaker });
        }
    }
    for p in prov {
        if let Some(t) = &p.time {
            return Some(MediaTimeRange {
                start_time: t.start_ms / 1000.0,
                end_time: t.end_ms / 1000.0,
                speaker: t.speaker.clone(),
            });
        }
    }
    inherited.cloned()
}

pub(super) fn furniture_kind(
    inherited: Option<BoilerplateKind>,
    layer: ContentLayer,
    label: DocItemLabel,
) -> Option<BoilerplateKind> {
    match label {
        DocItemLabel::PageHeader => Some(BoilerplateKind::Header),
        DocItemLabel::PageFooter => Some(BoilerplateKind::Footer),
        DocItemLabel::DocumentIndex if inherited.is_some() || layer.is_furniture() => Some(BoilerplateKind::Navigation),
        _ if inherited.is_some() => inherited,
        _ if layer.is_furniture() => Some(BoilerplateKind::Template),
        _ => None,
    }
}

impl<'a> Builder<'a> {
    pub(super) fn visit_group(&mut self, g: &GroupItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
        let furn = furniture_kind(cx.furniture, g.content_layer, DocItemLabel::Unspecified);
        let time = extract_media_time(&g.track_sources, &[], cx.media_time);
        let child_cx = WalkContext { prov: cx.prov, media_time: time.as_ref(), furniture: furn };

        match g.label {
            GroupLabel::List | GroupLabel::OrderedList => {
                self.close_implicit_list();
                let depth = self.next_depth(Block::List);
                self.push_container(Container {
                    kind: Block::List,
                    depth,
                    block_ix: None,
                    items_laid: 0,
                    implicit: false,
                });
                for c in &g.children {
                    let ct = resolve_item_ref(self.doc, &g.self_ref, c)?;
                    self.walk_target(c, ct, child_cx)?;
                }
                self.close_implicit_list();
                self.pop_container();
                Ok(())
            }
            GroupLabel::CommentSection => {
                self.close_implicit_list();
                let depth = self.next_depth(Block::Quote);
                self.push_container(Container {
                    kind: Block::Quote,
                    depth,
                    block_ix: None,
                    items_laid: 0,
                    implicit: false,
                });
                for c in &g.children {
                    let ct = resolve_item_ref(self.doc, &g.self_ref, c)?;
                    self.walk_target(c, ct, child_cx)?;
                }
                self.close_implicit_list();
                self.pop_container();
                Ok(())
            }
            GroupLabel::FormArea | GroupLabel::KeyValueArea => {
                walk_field_children(self, &g.self_ref, &g.children, &BTreeSet::new(), child_cx)
            }
            _ => {
                for c in &g.children {
                    let ct = resolve_item_ref(self.doc, &g.self_ref, c)?;
                    self.walk_target(c, ct, child_cx)?;
                }
                self.close_implicit_list();
                Ok(())
            }
        }
    }

    pub(super) fn visit_text(
        &mut self,
        target: RefTarget,
        i: usize,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let variant = self.doc.texts[i].variant.as_ref().expect("validated");
        let base = variant.base();
        let furn = furniture_kind(cx.furniture, base.content_layer, base.label);
        let prov = normalize_prov_slice(&self.doc.pages, &base.prov, cx.prov);
        let time = extract_media_time(&base.track_sources, &base.prov, cx.media_time);
        let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };
        let raw_txt = if !base.text.is_empty() { &base.text } else { &base.orig };

        let is_caption = self.index.caption_targets.contains(&target) || base.label == DocItemLabel::Caption;
        let is_footnote = self.index.footnote_targets.contains(&target) || base.label == DocItemLabel::Footnote;
        let is_quote = matches!(base.label, DocItemLabel::Quote | DocItemLabel::Aside)
            || base.admonition_kind.as_deref().is_some_and(|s| !s.is_empty())
            || base.admonition_kind_enum != 0;

        let (kind, depth, label) = classify_text(variant, is_caption, is_footnote);

        if is_quote && kind == Block::Paragraph {
            self.close_implicit_list();
            let qd = self.next_depth(Block::Quote);
            self.push_container(Container {
                kind: Block::Quote,
                depth: qd,
                block_ix: None,
                items_laid: 0,
                implicit: false,
            });
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &base.self_ref,
                    container_ref: None,
                    label,
                    raw_text: raw_txt,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                child_cx,
            )?;
            for c in &base.children {
                let ct = resolve_item_ref(self.doc, &base.self_ref, c)?;
                self.walk_target(c, ct, child_cx)?;
            }
            self.close_implicit_list();
            self.pop_container();
        } else if kind == Block::ListItem && !base.children.is_empty() {
            let li_ix = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &base.self_ref,
                    container_ref: None,
                    label,
                    raw_text: raw_txt,
                    kind: Block::ListItem,
                    depth: 1,
                },
                child_cx,
            )?;
            let li_depth = self.current_list_depth();
            self.push_container(Container {
                kind: Block::ListItem,
                depth: li_depth,
                block_ix: li_ix,
                items_laid: usize::from(li_ix.is_some()),
                implicit: false,
            });
            for c in &base.children {
                let ct = resolve_item_ref(self.doc, &base.self_ref, c)?;
                self.walk_target(c, ct, child_cx)?;
            }
            self.close_implicit_list();
            self.pop_container();
        } else {
            let _ = self.emit_leaf_block(
                LeafSpec { self_ref: &base.self_ref, container_ref: None, label, raw_text: raw_txt, kind, depth },
                child_cx,
            )?;
            for c in &base.children {
                let ct = resolve_item_ref(self.doc, &base.self_ref, c)?;
                self.walk_target(c, ct, child_cx)?;
            }
        }
        self.walk_unparented_attachments(&base.self_ref, &base.captions, &base.footnotes, child_cx)
    }

    pub(super) fn visit_table(
        &mut self,
        target: RefTarget,
        t: &TableItem,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let label = if t.label == DocItemLabel::Unspecified { "table" } else { t.label.as_str() };
        let furn = furniture_kind(cx.furniture, t.content_layer, t.label);
        let prov = normalize_prov_slice(&self.doc.pages, &t.prov, cx.prov);
        let time = extract_media_time(&t.track_sources, &t.prov, cx.media_time);
        let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };
        let table_cx = WalkContext { prov: cx.prov, media_time: time.as_ref(), furniture: furn };

        let cell_refs = match (&t.data, self.index.resolved_tables.remove(&target)) {
            (Some(data), Some(resolved)) => emit_resolved_table(
                self,
                TableEmit { self_ref: &t.self_ref, label, data, resolved, owner_prov: &t.prov, cx: table_cx },
            )?,
            _ => BTreeSet::new(),
        };
        if let Some(desc) = t.description.as_deref() {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &t.self_ref,
                    container_ref: None,
                    label,
                    raw_text: desc,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                child_cx,
            )?;
        }
        for c in &t.children {
            let ct = resolve_item_ref(self.doc, &t.self_ref, c)?;
            if cell_refs.contains(&ct)
                && !self.index.caption_targets.contains(&ct)
                && !self.index.footnote_targets.contains(&ct)
            {
                self.mark_subtree_visited(c, ct)?;
            } else {
                self.walk_target(c, ct, child_cx)?;
            }
        }
        self.walk_unparented_attachments(&t.self_ref, &t.captions, &t.footnotes, child_cx)
    }

    pub(super) fn visit_picture(
        &mut self,
        target: RefTarget,
        p: &PictureItem,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let label = if p.label == DocItemLabel::Unspecified { "picture" } else { p.label.as_str() };
        let furn = furniture_kind(cx.furniture, p.content_layer, p.label);
        let prov = normalize_prov_slice(&self.doc.pages, &p.prov, cx.prov);
        let time = extract_media_time(&p.track_sources, &p.prov, cx.media_time);
        let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };
        let table_cx = WalkContext { prov: cx.prov, media_time: time.as_ref(), furniture: furn };

        let alt = p.alt_text.as_deref().or(p.accessibility_title.as_deref()).map(trim_ws).unwrap_or("");
        if !alt.is_empty() {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &p.self_ref,
                    container_ref: None,
                    label,
                    raw_text: alt,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                child_cx,
            )?;
        }
        if let Some(desc) = p.description.as_deref().map(trim_ws).filter(|d| !d.is_empty() && *d != alt) {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &p.self_ref,
                    container_ref: None,
                    label,
                    raw_text: desc,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                child_cx,
            )?;
        }
        if let Some(code) = p.code_text.as_deref() {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &p.self_ref,
                    container_ref: None,
                    label: "code",
                    raw_text: code,
                    kind: Block::Code,
                    depth: 0,
                },
                child_cx,
            )?;
        }
        let mut chart_refs = BTreeSet::new();
        if let Some(chart) = &p.tabular_chart {
            if let Some(title) = chart
                .title
                .as_deref()
                .map(trim_ws)
                .filter(|t| !t.is_empty() && *t != alt && Some(*t) != p.description.as_deref().map(trim_ws))
            {
                let _ = self.emit_leaf_block(
                    LeafSpec {
                        self_ref: &p.self_ref,
                        container_ref: None,
                        label: "chart",
                        raw_text: title,
                        kind: Block::Caption,
                        depth: 0,
                    },
                    child_cx,
                )?;
            }
            if let (Some(data), Some(resolved)) = (&chart.chart_data, self.index.resolved_tables.remove(&target)) {
                chart_refs = emit_resolved_table(
                    self,
                    TableEmit {
                        self_ref: &p.self_ref,
                        label: "chart",
                        data,
                        resolved,
                        owner_prov: &p.prov,
                        cx: table_cx,
                    },
                )?;
            }
        }
        for c in &p.children {
            let ct = resolve_item_ref(self.doc, &p.self_ref, c)?;
            if chart_refs.contains(&ct)
                && !self.index.caption_targets.contains(&ct)
                && !self.index.footnote_targets.contains(&ct)
            {
                self.mark_subtree_visited(c, ct)?;
            } else {
                self.walk_target(c, ct, child_cx)?;
            }
        }
        self.walk_unparented_attachments(&p.self_ref, &p.captions, &p.footnotes, child_cx)
    }

    pub(super) fn visit_track(&mut self, tr: &TrackItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
        let furn = furniture_kind(cx.furniture, tr.content_layer, tr.label);
        let prov = normalize_prov_slice(&self.doc.pages, &tr.prov, cx.prov);
        let time = extract_media_time(&tr.track_sources, &tr.prov, cx.media_time);
        let child_cx = WalkContext { prov, media_time: time.as_ref(), furniture: furn };

        if let Some(desc) = tr.description.as_deref() {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &tr.self_ref,
                    container_ref: None,
                    label: "track",
                    raw_text: desc,
                    kind: Block::Paragraph,
                    depth: 0,
                },
                child_cx,
            )?;
        }
        for c in &tr.children {
            let ct = resolve_item_ref(self.doc, &tr.self_ref, c)?;
            self.walk_target(c, ct, child_cx)?;
        }
        self.walk_unparented_attachments(&tr.self_ref, &tr.captions, &tr.footnotes, child_cx)
    }
}

fn classify_text(variant: &TextVariant, is_caption: bool, is_footnote: bool) -> (Block, u8, &'static str) {
    let base = variant.base();
    if base.label == DocItemLabel::PageHeader {
        return (Block::PageHeader, 0, "page_header");
    }
    if base.label == DocItemLabel::PageFooter {
        return (Block::PageFooter, 0, "page_footer");
    }
    if is_caption {
        return (Block::Caption, 0, "caption");
    }
    if is_footnote {
        return (Block::Footnote, 0, "footnote");
    }
    match variant {
        TextVariant::Title(_) => (Block::Heading, 1, "title"),
        TextVariant::SectionHeader { level, .. } => {
            let eff = if *level <= 0 { 1 } else { *level };
            (Block::Heading, (eff + 1) as u8, "section_header")
        }
        TextVariant::ListItem { .. } => (Block::ListItem, 1, "list_item"),
        TextVariant::Code { .. } => (Block::Code, 0, "code"),
        TextVariant::Formula(_) => (Block::Code, 0, "formula"),
        TextVariant::FieldHeading { level, .. } => {
            let lbl = if base.label == DocItemLabel::Unspecified { "field_heading" } else { base.label.as_str() };
            if *level > 0 { (Block::Heading, (*level + 1) as u8, lbl) } else { (Block::Paragraph, 0, lbl) }
        }
        TextVariant::FieldValue { .. } => {
            let lbl = if base.label == DocItemLabel::Unspecified { "field_value" } else { base.label.as_str() };
            (Block::Paragraph, 0, lbl)
        }
        TextVariant::Text(_) => match base.label {
            DocItemLabel::Title => (Block::Heading, 1, "title"),
            DocItemLabel::SectionHeader => (Block::Heading, 2, "section_header"),
            DocItemLabel::ListItem => (Block::ListItem, 1, "list_item"),
            DocItemLabel::Code | DocItemLabel::Algorithm => (Block::Code, 0, base.label.as_str()),
            DocItemLabel::Formula => (Block::Code, 0, "formula"),
            DocItemLabel::Unspecified => (Block::Paragraph, 0, "text"),
            other => (Block::Paragraph, 0, other.as_str()),
        },
    }
}
