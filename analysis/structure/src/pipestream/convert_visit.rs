//! Per-node visitor methods on [`Builder`] for groups, text items, tables,
//! pictures, and media tracks.

use std::collections::BTreeSet;

use turbo_analysis_layers::Block;

use super::PipestreamError;
use super::convert::{Builder, Container, LeafSpec, WalkContext};
use super::convert_kv::{walk_field_children, walk_plain_children};
use super::convert_tables::{TableEmit, emit_resolved_table, trim_ws};
use super::prov::{
    ResolvedProv, effective_text_and_orig, extract_media_time, furniture_kind, resolve_own_prov, resolve_text_prov,
};
use super::types::{
    DocItemLabel, GroupItem, GroupLabel, PictureItem, TableItem, TabularChartMeta, TextVariant, TrackItem,
};
use super::validate::{RefTarget, resolve_item_ref};

impl<'a> Builder<'a> {
    pub(super) fn visit_group(&mut self, g: &GroupItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
        let furn = furniture_kind(cx.furniture, g.content_layer, DocItemLabel::Unspecified);
        let time = extract_media_time(&g.track_sources, &[], cx.media_time);
        let child_cx = WalkContext { page: cx.page, media_time: time.as_ref(), furniture: furn };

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
                    furniture: furn,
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
                    furniture: furn,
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
                walk_field_children(self, &g.self_ref, None, &g.children, &BTreeSet::new(), child_cx)
            }
            _ => {
                walk_plain_children(self, &g.self_ref, &g.children, child_cx)?;
                self.close_implicit_list();
                Ok(())
            }
        }
    }

    fn walk_children_slice(
        &mut self,
        owner_ref: &str,
        children: &[String],
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        if children.is_empty() {
            return Ok(());
        }
        for c in children {
            let ct = resolve_item_ref(self.doc, owner_ref, c)?;
            self.walk_target(c, ct, cx)?;
        }
        Ok(())
    }

    pub(super) fn walk_unparented_attachments(
        &mut self,
        owner_ref: &str,
        captions: &[String],
        footnotes: &[String],
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        if captions.is_empty() && footnotes.is_empty() {
            return Ok(());
        }
        for raw in captions.iter().chain(footnotes.iter()) {
            let t = resolve_item_ref(self.doc, owner_ref, raw)?;
            if !self.index.is_parented(t) {
                self.walk_target(raw, t, cx)?;
            }
        }
        Ok(())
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
        let (raw_txt, eff_orig) = effective_text_and_orig(&base.text, &base.orig);
        let own_prov = resolve_text_prov(&self.doc.pages, &base.prov, raw_txt, eff_orig);
        let _ = self.claim_node_box(target);
        let time = extract_media_time(&base.track_sources, &base.prov, cx.media_time);
        let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };

        let is_caption = self.index.is_caption(target) || base.label == DocItemLabel::Caption;
        let is_footnote = self.index.is_footnote(target) || base.label == DocItemLabel::Footnote;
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
                furniture: furn,
            });
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &base.self_ref,
                    container_ref: None,
                    label,
                    raw_text: raw_txt,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: &own_prov,
                },
                child_cx,
            )?;
            self.walk_children_slice(&base.self_ref, &base.children, child_cx)?;
            self.close_implicit_list();
            self.pop_container();
        } else if kind == Block::ListItem && !base.children.is_empty() {
            self.visit_list_item_container(&base.self_ref, label, raw_txt, &base.children, &own_prov, cx, child_cx)?;
        } else {
            if kind == Block::ListItem && !trim_ws(raw_txt).is_empty() {
                self.ensure_list_container(cx.furniture);
            }
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &base.self_ref,
                    container_ref: None,
                    label,
                    raw_text: raw_txt,
                    kind,
                    depth,
                    prov: &own_prov,
                },
                child_cx,
            )?;
            self.walk_children_slice(&base.self_ref, &base.children, child_cx)?;
        }
        self.walk_unparented_attachments(&base.self_ref, &base.captions, &base.footnotes, child_cx)
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_list_item_container(
        &mut self,
        self_ref: &str,
        label: &'static str,
        raw_txt: &str,
        children: &[String],
        own_prov: &ResolvedProv,
        parent_cx: WalkContext<'_>,
        child_cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let li_depth = self.ensure_list_container(parent_cx.furniture);
        let li_ix = self.emit_leaf_block(
            LeafSpec {
                self_ref,
                container_ref: None,
                label,
                raw_text: raw_txt,
                kind: Block::ListItem,
                depth: li_depth,
                prov: own_prov,
            },
            child_cx,
        )?;
        self.push_container(Container {
            kind: Block::ListItem,
            depth: li_depth,
            block_ix: li_ix,
            items_laid: usize::from(li_ix.is_some()),
            implicit: false,
            furniture: child_cx.furniture,
        });
        self.walk_children_slice(self_ref, children, child_cx)?;
        self.finish_list_item_container(li_ix);
        Ok(())
    }

    pub(super) fn visit_table(
        &mut self,
        target: RefTarget,
        t: &TableItem,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let label = if t.label == DocItemLabel::Unspecified { "table" } else { t.label.as_str() };
        let furn = furniture_kind(cx.furniture, t.content_layer, t.label);
        let own_prov = resolve_own_prov(&self.doc.pages, &t.prov);
        let time = extract_media_time(&t.track_sources, &t.prov, cx.media_time);
        let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };
        let table_cx = WalkContext { page: cx.page, media_time: time.as_ref(), furniture: furn };

        let cell_refs = match (&t.data, self.index.resolved_tables.remove(&target)) {
            (Some(data), Some(resolved)) => emit_resolved_table(
                self,
                TableEmit { self_ref: &t.self_ref, label, data, resolved, owner_prov: &t.prov, cx: table_cx },
            )?,
            _ => BTreeSet::new(),
        };
        if let Some(desc) = t.description.as_deref() {
            let mut stripped = own_prov.clone();
            stripped.strip_entries_and_charspans();
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &t.self_ref,
                    container_ref: None,
                    label,
                    raw_text: desc,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: &stripped,
                },
                child_cx,
            )?;
        }
        for c in &t.children {
            let ct = resolve_item_ref(self.doc, &t.self_ref, c)?;
            if !cell_refs.contains(&ct) {
                self.walk_target(c, ct, child_cx)?;
            }
        }
        self.walk_unparented_attachments(&t.self_ref, &t.captions, &t.footnotes, child_cx)
    }

    fn emit_picture_chart(
        &mut self,
        target: RefTarget,
        p: &PictureItem,
        chart: &TabularChartMeta,
        own_prov: &ResolvedProv,
        table_cx: WalkContext<'_>,
    ) -> Result<BTreeSet<RefTarget>, PipestreamError> {
        let alt = p.alt_text.as_deref().or(p.accessibility_title.as_deref()).map(trim_ws).unwrap_or("");
        let child_cx = WalkContext { page: own_prov.page.or(table_cx.page), ..table_cx };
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
                    prov: own_prov,
                },
                child_cx,
            )?;
        }
        if let (Some(data), Some(resolved)) = (&chart.chart_data, self.index.resolved_tables.remove(&target)) {
            return emit_resolved_table(
                self,
                TableEmit { self_ref: &p.self_ref, label: "chart", data, resolved, owner_prov: &p.prov, cx: table_cx },
            );
        }
        Ok(BTreeSet::new())
    }

    pub(super) fn visit_picture(
        &mut self,
        target: RefTarget,
        p: &PictureItem,
        cx: WalkContext<'_>,
    ) -> Result<(), PipestreamError> {
        let label = if p.label == DocItemLabel::Unspecified { "picture" } else { p.label.as_str() };
        let furn = furniture_kind(cx.furniture, p.content_layer, p.label);
        let mut own_prov = resolve_own_prov(&self.doc.pages, &p.prov);
        own_prov.strip_entries_and_charspans();
        let time = extract_media_time(&p.track_sources, &p.prov, cx.media_time);
        let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };
        let table_cx = WalkContext { page: cx.page, media_time: time.as_ref(), furniture: furn };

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
                    prov: &own_prov,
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
                    prov: &own_prov,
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
                    prov: &own_prov,
                },
                child_cx,
            )?;
        }
        let chart_refs = match &p.tabular_chart {
            Some(chart) => self.emit_picture_chart(target, p, chart, &own_prov, table_cx)?,
            None => BTreeSet::new(),
        };
        for c in &p.children {
            let ct = resolve_item_ref(self.doc, &p.self_ref, c)?;
            if !chart_refs.contains(&ct) {
                self.walk_target(c, ct, child_cx)?;
            }
        }
        self.walk_unparented_attachments(&p.self_ref, &p.captions, &p.footnotes, child_cx)
    }

    pub(super) fn visit_track(&mut self, tr: &TrackItem, cx: WalkContext<'_>) -> Result<(), PipestreamError> {
        let furn = furniture_kind(cx.furniture, tr.content_layer, tr.label);
        let mut own_prov = resolve_own_prov(&self.doc.pages, &tr.prov);
        own_prov.strip_entries_and_charspans();
        let time = extract_media_time(&tr.track_sources, &tr.prov, cx.media_time);
        let child_cx = WalkContext { page: own_prov.page.or(cx.page), media_time: time.as_ref(), furniture: furn };

        if let Some(desc) = tr.description.as_deref() {
            let _ = self.emit_leaf_block(
                LeafSpec {
                    self_ref: &tr.self_ref,
                    container_ref: None,
                    label: "track",
                    raw_text: desc,
                    kind: Block::Paragraph,
                    depth: 0,
                    prov: &own_prov,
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
