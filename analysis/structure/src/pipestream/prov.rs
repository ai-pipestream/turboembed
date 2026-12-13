//! Provenance normalization, bottom-left coordinate conversion, multi-entry
//! bounding-box unioning, `charspan` sub-span `LayoutBoxes` projection, and
//! media-cue timestamp extraction.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::Span;
use turbo_analysis_layers::{BoilerplateKind, LayoutBoxes, PageBoundingBox};

use super::convert_tables::trim_ws;
use super::locate::MediaTimeRange;
use super::types::{BoundingBox, ContentLayer, DocItemLabel, PageItem, ProvenanceItem, RawDocument, TrackSource};
use super::validate::{RefTarget, is_bottom_left, resolve_item_ref};

fn clean_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// Converts a pre-validated [`BoundingBox`] on 1-indexed `page` into top-left
/// [`PageBoundingBox`] coordinates without swapping inverted bounds.
pub(super) fn normalize_bbox(pages: &BTreeMap<i32, PageItem>, page: u32, b: &BoundingBox) -> PageBoundingBox {
    let x0 = clean_zero(b.l as f32);
    let x1 = clean_zero(b.r as f32);
    let (y0, y1) = if is_bottom_left(b) {
        let h = pages
            .get(&(page as i32))
            .and_then(|p| p.size.as_ref())
            .map(|s| s.height)
            .filter(|&h| h.is_finite() && h > 0.0)
            .expect("bottom-left bbox validated against positive page height");
        (clean_zero((h - b.t) as f32), clean_zero((h - b.b) as f32))
    } else {
        (clean_zero(b.t as f32), clean_zero(b.b as f32))
    };
    debug_assert!(x0 <= x1 && y0 <= y1, "validated bbox normalized out of order: ({x0}, {y0}, {x1}, {y1})");
    PageBoundingBox::new(page, x0, y0, x1, y1)
}

#[derive(Copy, Clone, Debug)]
pub(super) struct BoxSpanEntry {
    pub(super) bbox: PageBoundingBox,
    pub(super) charspan: Option<(u32, u32)>,
}

/// Multi-entry provenance resolved for one item or cell without inheriting
/// ancestor bounding boxes.
#[derive(Clone, Debug, Default)]
pub(super) struct ResolvedProv {
    pub(super) page: Option<u32>,
    pub(super) pages: Vec<u32>,
    pub(super) bbox: Option<PageBoundingBox>,
    pub(super) bboxes: Vec<PageBoundingBox>,
    pub(super) entries: Vec<BoxSpanEntry>,
}

impl ResolvedProv {
    pub(super) fn page_only(page: Option<u32>) -> Self {
        Self { page, pages: page.into_iter().collect(), bbox: None, bboxes: Vec::new(), entries: Vec::new() }
    }

    pub(super) fn single_box(pbox: PageBoundingBox) -> Self {
        Self {
            page: Some(pbox.page),
            pages: vec![pbox.page],
            bbox: Some(pbox),
            bboxes: vec![pbox],
            entries: vec![BoxSpanEntry { bbox: pbox, charspan: None }],
        }
    }
}

/// Resolves all [`ProvenanceItem`] entries declared on an item, preserving
/// every distinct page and normalized [`PageBoundingBox`] in order while
/// inheriting at most `inherited_page` (never an ancestor's bounding box).
pub(super) fn resolve_own_prov(
    pages: &BTreeMap<i32, PageItem>,
    prov: &[ProvenanceItem],
    inherited_page: Option<u32>,
) -> ResolvedProv {
    let mut out_pages = Vec::new();
    let mut bboxes = Vec::new();
    let mut entries = Vec::new();
    for p in prov {
        if p.has_page_no && p.page_no >= 1 {
            let pno = p.page_no as u32;
            if !out_pages.contains(&pno) {
                out_pages.push(pno);
            }
            if let Some(bb) = &p.bbox {
                let norm = normalize_bbox(pages, pno, bb);
                bboxes.push(norm);
                let cs = p.charspan.and_then(|(s, e)| (s >= 0 && e >= s).then_some((s as u32, e as u32)));
                entries.push(BoxSpanEntry { bbox: norm, charspan: cs });
            }
        }
    }
    if out_pages.is_empty()
        && let Some(inh) = inherited_page
    {
        out_pages.push(inh);
    }
    let page = out_pages.first().copied();
    let bbox = bboxes
        .first()
        .copied()
        .map(|first| bboxes[1..].iter().copied().filter(|b| b.page == first.page).fold(first, PageBoundingBox::union));
    ResolvedProv { page, pages: out_pages, bbox, bboxes, entries }
}

fn gather_subtree_provs(
    doc: &RawDocument,
    target: RefTarget,
    active: &mut BTreeSet<RefTarget>,
    out: &mut Vec<ProvenanceItem>,
) {
    if !active.insert(target) || active.len() > 128 {
        active.remove(&target);
        return;
    }
    match target {
        RefTarget::Text(i) => {
            if let Some(v) = &doc.texts[i].variant {
                let base = v.base();
                for p in &base.prov {
                    let mut stripped = p.clone();
                    stripped.charspan = None;
                    out.push(stripped);
                }
                for c in &base.children {
                    if let Ok(ct) = resolve_item_ref(doc, &base.self_ref, c) {
                        gather_subtree_provs(doc, ct, active, out);
                    }
                }
            }
        }
        RefTarget::Group(i) => {
            for c in &doc.groups[i].children {
                if let Ok(ct) = resolve_item_ref(doc, &doc.groups[i].self_ref, c) {
                    gather_subtree_provs(doc, ct, active, out);
                }
            }
        }
        _ => {}
    }
    active.remove(&target);
}

/// Resolves provenance across a rich cell target (`Text` or recursive `Group`).
pub(super) fn resolve_cell_target_prov(
    doc: &RawDocument,
    target: RefTarget,
    inherited_page: Option<u32>,
) -> ResolvedProv {
    if let RefTarget::Text(i) = target
        && let Some(v) = &doc.texts[i].variant
        && v.base().children.is_empty()
    {
        let base = v.base();
        let raw_txt = if !base.text.is_empty() { &base.text } else { &base.orig };
        let trimmed = trim_ws(raw_txt);
        let lead_bytes = trimmed.as_ptr() as usize - raw_txt.as_ptr() as usize;
        let lead_chars = raw_txt[..lead_bytes].chars().count() as u32;
        let mut resolved = resolve_own_prov(&doc.pages, &base.prov, inherited_page);
        if lead_chars > 0 {
            for e in &mut resolved.entries {
                if let Some((s, end)) = &mut e.charspan {
                    *s = s.saturating_sub(lead_chars);
                    *end = end.saturating_sub(lead_chars);
                }
            }
        }
        return resolved;
    }
    let mut active = BTreeSet::new();
    let mut flat = Vec::new();
    gather_subtree_provs(doc, target, &mut active, &mut flat);
    resolve_own_prov(&doc.pages, &flat, inherited_page)
}

fn project_charspan_boxes(
    span: Span,
    raw_text: &str,
    trimmed_text: &str,
    entries: &[BoxSpanEntry],
) -> Option<Vec<(Span, PageBoundingBox)>> {
    if entries.is_empty() || !entries.iter().all(|e| e.charspan.is_some_and(|(s, end)| s < end)) {
        return None;
    }
    let raw_start = raw_text.as_ptr() as usize;
    let trim_start = trimmed_text.as_ptr() as usize;
    let lead_chars = if trim_start >= raw_start && trim_start + trimmed_text.len() <= raw_start + raw_text.len() {
        raw_text[..trim_start - raw_start].chars().count()
    } else {
        0
    };
    let mut char_bytes: Vec<u32> = trimmed_text.char_indices().map(|(b, _)| b as u32).collect();
    char_bytes.push(trimmed_text.len() as u32);
    let trimmed_chars = char_bytes.len() - 1;

    let mut projected = Vec::with_capacity(entries.len());
    for e in entries {
        let (cs_s, cs_e) = e.charspan?;
        let a_cp = (cs_s as usize).saturating_sub(lead_chars).min(trimmed_chars);
        let b_cp = (cs_e as usize).saturating_sub(lead_chars).min(trimmed_chars);
        if a_cp >= b_cp {
            return None;
        }
        let raw_sub = &trimmed_text[char_bytes[a_cp] as usize..char_bytes[b_cp] as usize];
        let clean_sub = trim_ws(raw_sub);
        if clean_sub.is_empty() {
            return None;
        }
        let rel_start = (clean_sub.as_ptr() as usize - trim_start) as u32;
        let rel_end = rel_start + clean_sub.len() as u32;
        projected.push((Span::new(span.start + rel_start, span.start + rel_end), e.bbox));
    }
    projected.sort_by_key(|(s, _)| (s.start, s.end));
    let mut merged: Vec<(Span, PageBoundingBox)> = Vec::with_capacity(projected.len());
    for (s, bb) in projected {
        if let Some((prev_s, prev_bb)) = merged.last_mut() {
            if *prev_s == s && prev_bb.page == bb.page {
                *prev_bb = prev_bb.union(bb);
                continue;
            }
            if s.start < prev_s.end {
                return None;
            }
        }
        merged.push((s, bb));
    }
    (!merged.is_empty()).then_some(merged)
}

/// Records non-overlapping [`LayoutBoxes`] entries for `span` when `prov`
/// carries actual [`PageBoundingBox`] geometry, never fabricating `(0, 0, 0, 0)`
/// boxes for page-only provenance.
pub(super) fn record_prov_layout_boxes(
    layout_boxes: &mut LayoutBoxes,
    span: Span,
    raw_text: &str,
    trimmed_text: &str,
    prov: &ResolvedProv,
) {
    if span.is_empty() || prov.bboxes.is_empty() {
        return;
    }
    if let Some(sub_boxes) = project_charspan_boxes(span, raw_text, trimmed_text, &prov.entries) {
        for (sub_span, b) in sub_boxes {
            let _ = layout_boxes.push(sub_span, b.page, b.x0, b.y0, b.x1, b.y1);
        }
    } else if let Some(b) = prov.bbox {
        let _ = layout_boxes.push(span, b.page, b.x0, b.y0, b.x1, b.y1);
    }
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
