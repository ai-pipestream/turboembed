//! Provenance normalization, bottom-left coordinate conversion, multi-entry
//! bounding-box unioning, `charspan` sub-span `LayoutBoxes` projection, and
//! media-cue timestamp extraction.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::Span;
use turbo_analysis_layers::{BoilerplateKind, LayoutBoxes, PageBoundingBox};

use super::PipestreamError;
use super::convert_tables::trim_ws;
use super::locate::MediaTimeRange;
use super::types::{BoundingBox, ContentLayer, DocItemLabel, PageItem, ProvenanceItem, RawDocument, TrackSource};
use super::validate::{RefTarget, bad, is_bottom_left, resolve_item_ref};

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
    pub(super) charspan: Option<(i32, i32)>,
}

/// Multi-entry provenance resolved for one item or cell without inheriting
/// ancestor pages or bounding boxes.
#[derive(Clone, Debug, Default)]
pub(super) struct ResolvedProv {
    pub(super) page: Option<u32>,
    pub(super) pages: Vec<u32>,
    pub(super) bbox: Option<PageBoundingBox>,
    pub(super) bboxes: Vec<PageBoundingBox>,
    pub(super) charspans: Vec<(u32, u32)>,
    pub(super) entries: Vec<BoxSpanEntry>,
    pub(super) remap_cleared_charspan: bool,
}

impl ResolvedProv {
    pub(super) fn single_box(pbox: PageBoundingBox) -> Self {
        Self {
            page: Some(pbox.page),
            pages: vec![pbox.page],
            bbox: Some(pbox),
            bboxes: vec![pbox],
            charspans: Vec::new(),
            entries: vec![BoxSpanEntry { bbox: pbox, charspan: None }],
            remap_cleared_charspan: false,
        }
    }

    pub(super) fn without_boxes(&self) -> Self {
        Self {
            page: self.page,
            pages: self.pages.clone(),
            bbox: None,
            bboxes: Vec::new(),
            charspans: self.charspans.clone(),
            entries: Vec::new(),
            remap_cleared_charspan: false,
        }
    }

    pub(super) fn strip_charspans(&mut self) {
        self.charspans.clear();
        self.remap_cleared_charspan = false;
        for e in &mut self.entries {
            e.charspan = None;
        }
    }

    pub(super) fn strip_entries_and_charspans(&mut self) {
        self.charspans.clear();
        self.entries.clear();
        self.remap_cleared_charspan = false;
    }
}

/// Resolves all [`ProvenanceItem`] entries declared on an item, preserving
/// every distinct page, normalized [`PageBoundingBox`], and declared `charspan`
/// in order without inheriting ancestor pages or bounding boxes.
pub(super) fn resolve_own_prov(pages: &BTreeMap<i32, PageItem>, prov: &[ProvenanceItem]) -> ResolvedProv {
    let mut out_pages = Vec::new();
    let mut bboxes = Vec::new();
    let mut charspans = Vec::new();
    let mut entries = Vec::new();
    for p in prov {
        if let Some((s, e)) = p.charspan
            && s >= 0
            && e >= s
        {
            charspans.push((s as u32, e as u32));
        }
        if p.has_page_no && p.page_no >= 1 {
            let pno = p.page_no as u32;
            if !out_pages.contains(&pno) {
                out_pages.push(pno);
            }
            if let Some(bb) = &p.bbox {
                let norm = normalize_bbox(pages, pno, bb);
                bboxes.push(norm);
                entries.push(BoxSpanEntry { bbox: norm, charspan: p.charspan });
            }
        }
    }
    let page = out_pages.first().copied();
    let bbox = bboxes
        .first()
        .copied()
        .map(|first| bboxes[1..].iter().copied().filter(|b| b.page == first.page).fold(first, PageBoundingBox::union));
    ResolvedProv { page, pages: out_pages, bbox, bboxes, charspans, entries, remap_cleared_charspan: false }
}

/// Selects the effective raw display string and aligned `orig` reference for an
/// item or cell, falling back to `(orig, orig)` whenever `text` is empty or
/// whitespace-only so `orig`-indexed `charspan` offsets map without prefix drift.
pub(super) fn effective_text_and_orig<'a>(text: &'a str, orig: &'a str) -> (&'a str, &'a str) {
    if !trim_ws(text).is_empty() {
        (text, orig)
    } else if !trim_ws(orig).is_empty() {
        (orig, orig)
    } else {
        ("", "")
    }
}

/// Remaps `orig`-indexed `charspan` slots onto `display` when `orig` is
/// `display` with a prefix in front, returning `true` if any `Some` slot was
/// cleared to `None` because it fell outside `display`. Any other `orig`
/// leaves the slots as they are: they count in `display` already.
fn remap_orig_charspans(display: &str, orig: &str, mut entries: Vec<&mut Option<(i32, i32)>>) -> bool {
    let disp_clean = trim_ws(display);
    if entries.is_empty() || disp_clean.is_empty() || orig.is_empty() || orig == display {
        return false;
    }
    let disp_lead_bytes = disp_clean.as_ptr() as usize - display.as_ptr() as usize;
    let disp_lead_chars = display[..disp_lead_bytes].chars().count();
    let clean_chars = disp_clean.chars().count();
    let disp_chars = display.chars().count();
    let orig_chars = orig.chars().count();
    let orig_no_tail = orig.trim_end_matches(|c: char| turbo_unicode::whitespace::is_whitespace(c as u32));
    let mut cleared = false;
    if let Some((prefix_chars, span_chars, lead_offset)) = orig
        .strip_suffix(display)
        .or_else(|| orig_no_tail.strip_suffix(display))
        .map(|p| (p.chars().count(), disp_chars, 0usize))
        .or_else(|| orig_no_tail.strip_suffix(disp_clean).map(|p| (p.chars().count(), clean_chars, disp_lead_chars)))
    {
        if entries.len() == 1 && disp_chars < orig_chars && *entries[0] == Some((0, disp_chars as i32)) {
            return false;
        }
        for e in entries.iter_mut() {
            let Some((s, end)) = **e else { continue };
            if s < 0 || end < s {
                continue;
            }
            if s == end {
                **e = Some((0, 0));
                continue;
            }
            let ns = (s as usize).saturating_sub(prefix_chars);
            let raw_ne = (end as usize).saturating_sub(prefix_chars);
            // `orig_no_tail` ends with `display`/`disp_clean`, so any slice past
            // `prefix_chars + span_chars` is trailing whitespace on `orig`.
            let ne = raw_ne.min(span_chars);
            if ns < ne {
                **e = Some(((ns + lead_offset) as i32, (ne + lead_offset) as i32));
            } else {
                **e = None;
                cleared = true;
            }
        }
    }
    // Otherwise `display` is not `orig` with a prefix taken off: the producer
    // changed the text inside the item. gRParse joins a word hyphenated across
    // a line or page break in `text`, keeps `orig` as read, and moves each
    // `charspan` along with the text, so the slots already count in `display`
    // and stay as they are. One that reaches past `display` is refused by
    // name where the boxes are projected.
    cleared
}

/// Maps charspans counted in `raw_text` onto the item's own text, which is
/// `raw_text` with its surrounding whitespace trimmed, so that a value can go
/// straight to `item_chars_to_source`. A span that falls wholly inside the
/// trimmed whitespace is dropped.
pub(super) fn item_local_charspans(raw_text: &str, spans: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let trimmed = trim_ws(raw_text);
    let lead_bytes = trimmed.as_ptr() as usize - raw_text.as_ptr() as usize;
    let lead = raw_text[..lead_bytes].chars().count() as u32;
    let end = lead + trimmed.chars().count() as u32;
    spans
        .iter()
        .filter(|&&(s, e)| s < e && s < end && e > lead || s == e && (lead..=end).contains(&s))
        .map(|&(s, e)| (s.clamp(lead, end) - lead, e.clamp(lead, end) - lead))
        .collect()
}

/// Resolves provenance on a text-bearing item or cell while translating
/// `orig`-indexed `charspan` offsets onto the effective display string when
/// `orig` carries a stripped prefix (such as `ListItem.marker`).
pub(super) fn resolve_text_prov(
    pages: &BTreeMap<i32, PageItem>,
    prov: &[ProvenanceItem],
    text: &str,
    orig: &str,
) -> ResolvedProv {
    if prov.is_empty() {
        return ResolvedProv::default();
    }
    let (eff_text, eff_orig) = effective_text_and_orig(text, orig);
    let mut resolved = resolve_own_prov(pages, prov);
    resolved.remap_cleared_charspan =
        remap_orig_charspans(eff_text, eff_orig, resolved.entries.iter_mut().map(|e| &mut e.charspan).collect());
    let mut declared: Vec<_> = resolved.charspans.iter().map(|&(s, e)| Some((s as i32, e as i32))).collect();
    let _ = remap_orig_charspans(eff_text, eff_orig, declared.iter_mut().collect());
    resolved.charspans = declared.into_iter().flatten().map(|(s, e)| (s as u32, e as u32)).collect();
    resolved
}

/// Whether `p` carries a non-empty `charspan` on an actual boxed page entry,
/// so stripping it loses sub-span geometry rather than an empty marker.
pub(super) fn has_boxed_nonempty_charspan(p: &ProvenanceItem) -> bool {
    p.has_page_no && p.page_no >= 1 && p.bbox.is_some() && matches!(p.charspan, Some((s, e)) if s >= 0 && e > s)
}

fn gather_subtree_provs(
    doc: &RawDocument,
    target: RefTarget,
    active: &mut BTreeSet<RefTarget>,
    out: &mut Vec<ProvenanceItem>,
    stripped_boxed_charspan: &mut bool,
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
                    *stripped_boxed_charspan |= has_boxed_nonempty_charspan(p);
                    let mut stripped = p.clone();
                    stripped.charspan = None;
                    out.push(stripped);
                }
                for c in &base.children {
                    if let Ok(ct) = resolve_item_ref(doc, &base.self_ref, c) {
                        gather_subtree_provs(doc, ct, active, out, stripped_boxed_charspan);
                    }
                }
            }
        }
        RefTarget::Group(i) => {
            for c in &doc.groups[i].children {
                if let Ok(ct) = resolve_item_ref(doc, &doc.groups[i].self_ref, c) {
                    gather_subtree_provs(doc, ct, active, out, stripped_boxed_charspan);
                }
            }
        }
        _ => {}
    }
    active.remove(&target);
}

fn remap_leaf_charspans(raw_txt: &str, trimmed: &str, entries: &mut [BoxSpanEntry]) -> bool {
    let mut raw_cb: Vec<u32> = raw_txt.char_indices().map(|(b, _)| b as u32).collect();
    raw_cb.push(raw_txt.len() as u32);
    let raw_chars = raw_cb.len() - 1;
    let trim_ptr = trimmed.as_ptr() as usize;
    let mut cleared = false;
    for e in entries {
        let Some((cs_s, cs_e)) = e.charspan else { continue };
        if cs_s < 0 || cs_e < cs_s || (cs_e as usize) > raw_chars {
            continue;
        }
        let sub = &raw_txt[raw_cb[cs_s as usize] as usize..raw_cb[cs_e as usize] as usize];
        let clean = trim_ws(sub);
        if clean.is_empty() {
            e.charspan = Some((0, 0));
            continue;
        }
        let clean_ptr = clean.as_ptr() as usize;
        if clean_ptr < trim_ptr || clean_ptr + clean.len() > trim_ptr + trimmed.len() {
            e.charspan = None;
            cleared = true;
            continue;
        }
        let rel_byte = clean_ptr - trim_ptr;
        let new_s = trimmed[..rel_byte].chars().count() as i32;
        let new_e = new_s + clean.chars().count() as i32;
        e.charspan = Some((new_s, new_e));
    }
    cleared
}

/// Resolves provenance across a rich cell target (`Text` or recursive `Group`).
pub(super) fn resolve_cell_target_prov(doc: &RawDocument, target: RefTarget) -> ResolvedProv {
    if let RefTarget::Text(i) = target
        && let Some(v) = &doc.texts[i].variant
        && v.base().children.is_empty()
    {
        let base = v.base();
        let (raw_txt, eff_orig) = effective_text_and_orig(&base.text, &base.orig);
        let trimmed = trim_ws(raw_txt);
        let mut resolved = resolve_text_prov(&doc.pages, &base.prov, raw_txt, eff_orig);
        if !resolved.entries.is_empty() {
            resolved.remap_cleared_charspan |= remap_leaf_charspans(raw_txt, trimmed, &mut resolved.entries);
        }
        resolved.charspans = item_local_charspans(raw_txt, &resolved.charspans);
        return resolved;
    }
    let mut active = BTreeSet::new();
    let mut flat = Vec::new();
    let mut stripped_boxed_charspan = false;
    gather_subtree_provs(doc, target, &mut active, &mut flat, &mut stripped_boxed_charspan);
    // Subtree charspans are leaf-local, so gathering strips them. Record that
    // loss like a remap clear so multi-page boxes refuse in
    // `record_prov_layout_boxes` instead of stamping page 1 over all text,
    // while single-page subtrees still keep their whole-item union.
    let mut resolved = resolve_own_prov(&doc.pages, &flat);
    resolved.remap_cleared_charspan = stripped_boxed_charspan;
    resolved
}

fn entries_span_multiple_pages(entries: &[BoxSpanEntry]) -> bool {
    entries.first().is_some_and(|first| entries[1..].iter().any(|e| e.bbox.page != first.bbox.page))
}

fn project_charspan_boxes(
    self_ref: &str,
    span: Span,
    raw_text: &str,
    trimmed_text: &str,
    entries: &[BoxSpanEntry],
) -> Result<Option<Vec<(Span, PageBoundingBox)>>, PipestreamError> {
    if entries.is_empty() {
        return Ok(None);
    }
    let mut char_bytes: Vec<u32> = raw_text.char_indices().map(|(b, _)| b as u32).collect();
    char_bytes.push(raw_text.len() as u32);
    let raw_chars = char_bytes.len() - 1;

    for e in entries {
        if let Some((cs_s, cs_e)) = e.charspan {
            if cs_s < 0 || cs_e < cs_s {
                return Err(bad(self_ref, format!("invalid provenance charspan [{cs_s}, {cs_e})")));
            }
            if (cs_e as usize) > raw_chars {
                return Err(bad(
                    self_ref,
                    format!("provenance charspan [{cs_s}, {cs_e}) exceeds item text length {raw_chars}"),
                ));
            }
        }
    }
    if !entries.iter().all(|e| e.charspan.is_some()) {
        return Ok(None);
    }
    let raw_start = raw_text.as_ptr() as usize;
    let trim_start = trimmed_text.as_ptr() as usize;
    if trim_start < raw_start || trim_start + trimmed_text.len() > raw_start + raw_text.len() {
        return Ok(None);
    }

    let mut projected = Vec::with_capacity(entries.len());
    for e in entries {
        let Some((cs_s, cs_e)) = e.charspan else { return Ok(None) };
        if cs_s == cs_e {
            continue;
        }
        let raw_sub = &raw_text[char_bytes[cs_s as usize] as usize..char_bytes[cs_e as usize] as usize];
        let clean_sub = trim_ws(raw_sub);
        if clean_sub.is_empty() {
            continue;
        }
        let sub_ptr = clean_sub.as_ptr() as usize;
        if sub_ptr < trim_start || sub_ptr + clean_sub.len() > trim_start + trimmed_text.len() {
            return Ok(None);
        }
        let rel_start = (sub_ptr - trim_start) as u32;
        let rel_end = rel_start + clean_sub.len() as u32;
        projected.push((Span::new(span.start + rel_start, span.start + rel_end), e.bbox, (cs_s, cs_e)));
    }
    projected.sort_by_key(|(s, _, _)| (s.start, s.end));
    // `LayoutBoxes` spans never overlap, so overlapping charspans cannot each
    // keep their box; a whole-item box would drop one and claim text for the
    // other. Only a charspan repeated on one page unions into one box.
    let mut merged: Vec<(Span, PageBoundingBox)> = Vec::with_capacity(projected.len());
    let mut prev_cs = (0, 0);
    for (s, bb, cs) in projected {
        if let Some((prev_s, prev_bb)) = merged.last_mut() {
            if *prev_s == s && prev_bb.page == bb.page {
                *prev_bb = prev_bb.union(bb);
                continue;
            }
            if s.start < prev_s.end {
                let ((a, b), (c, d)) = (prev_cs, cs);
                return Err(bad(self_ref, format!("provenance charspans [{a}, {b}) and [{c}, {d}) overlap")));
            }
        }
        merged.push((s, bb));
        prev_cs = cs;
    }
    if merged.is_empty() && entries_span_multiple_pages(entries) {
        return Err(bad(self_ref, "multi-page provenance charspans do not cover any non-whitespace item text"));
    }
    Ok((!merged.is_empty()).then_some(merged))
}

/// Records non-overlapping [`LayoutBoxes`] entries for `span` when `prov`
/// carries actual [`PageBoundingBox`] geometry, never fabricating `(0, 0, 0, 0)`
/// boxes for page-only provenance and refusing any out-of-range, overlapping,
/// or unprojectable multi-page `charspan`.
pub(super) fn record_prov_layout_boxes(
    layout_boxes: &mut LayoutBoxes,
    self_ref: &str,
    span: Span,
    raw_text: &str,
    trimmed_text: &str,
    prov: &ResolvedProv,
) -> Result<(), PipestreamError> {
    if span.is_empty() || prov.bboxes.is_empty() {
        return Ok(());
    }
    if prov.remap_cleared_charspan && entries_span_multiple_pages(&prov.entries) {
        return Err(bad(
            self_ref,
            "multi-page provenance charspan cleared by orig remapping cannot project onto item text",
        ));
    }
    if let Some(sub_boxes) = project_charspan_boxes(self_ref, span, raw_text, trimmed_text, &prov.entries)? {
        for (sub_span, b) in sub_boxes {
            let _ = layout_boxes.push(sub_span, b.page, b.x0, b.y0, b.x1, b.y1);
        }
    } else if let Some(b) = prov.bbox {
        let _ = layout_boxes.push(span, b.page, b.x0, b.y0, b.x1, b.y1);
    }
    Ok(())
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
