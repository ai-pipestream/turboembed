//! Upfront pointer, coordinate, graph, media, and provenance validators for
//! `ai.pipestream.document.v1.Document`.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::PipestreamError;
use super::types::{BoundingBox, CoordOrigin, PageItem, ProvenanceItem, RawDocument};
pub(super) use super::validate_cells::{claim_table_cell_target, collect_cell_target_text, validate_graph};
use super::validate_tables::ResolvedTable;

/// Maximum grid slots (`num_rows * num_cols`) allowed in a single table.
pub(super) const MAX_TABLE_CELLS: usize = 1_000_000;

/// Maximum total grid slots (`sum(num_rows * num_cols)`) across every declared
/// table and picture tabular chart in a single document.
pub(super) const MAX_DOCUMENT_TABLE_CELLS: usize = 2_000_000;

/// Maximum total synthesized uncovered `1x1` sparse cells across all tables in
/// a single document.
pub(super) const MAX_SYNTHETIC_TABLE_CELLS: usize = 250_000;

/// Resolved target of a local JSON-pointer `$ref` inside a [`RawDocument`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum RefTarget {
    Body,
    Furniture,
    Group(usize),
    Text(usize),
    Picture(usize),
    Table(usize),
    KeyValue(usize),
    Form(usize),
    FieldRegion(usize),
    FieldItem(usize),
    Track(usize),
}

const FLAG_CAPTION: u8 = 1;
const FLAG_FOOTNOTE: u8 = 2;

/// Pre-validated reference classification sets, `O(1)` parent-child symmetry
/// index, and single-pass resolved tables computed before layout conversion.
#[derive(Default)]
pub(super) struct ValidationIndex {
    arena_base: [usize; 11],
    total_slots: usize,
    node_flags: Vec<u8>,
    child_owner: Vec<Option<RefTarget>>,
    pub(super) graph_owner: HashMap<RefTarget, RefTarget>,
    pub(super) extra_owned_edges: HashSet<(RefTarget, RefTarget)>,
    pub(super) claimed_table_targets: HashSet<RefTarget>,
    pub(super) duplicate_parents: Vec<(String, String)>,
    pub(super) resolved_tables: BTreeMap<RefTarget, ResolvedTable>,
    pub(super) has_field_keys: bool,
}

impl ValidationIndex {
    pub(super) fn for_doc(doc: &RawDocument) -> Self {
        let lens = [
            1,
            1,
            doc.groups.len(),
            doc.texts.len(),
            doc.pictures.len(),
            doc.tables.len(),
            doc.key_value_items.len(),
            doc.form_items.len(),
            doc.field_regions.len(),
            doc.field_items.len(),
            doc.tracks.len(),
        ];
        let mut arena_base = [0usize; 11];
        let mut cur = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            arena_base[i] = cur;
            cur += len;
        }
        Self { arena_base, total_slots: cur, node_flags: vec![0; cur], child_owner: vec![None; cur], ..Self::default() }
    }

    pub(super) fn total_slots(&self) -> usize {
        self.total_slots
    }

    pub(super) fn slot(&self, t: RefTarget) -> usize {
        match t {
            RefTarget::Body => self.arena_base[0],
            RefTarget::Furniture => self.arena_base[1],
            RefTarget::Group(i) => self.arena_base[2] + i,
            RefTarget::Text(i) => self.arena_base[3] + i,
            RefTarget::Picture(i) => self.arena_base[4] + i,
            RefTarget::Table(i) => self.arena_base[5] + i,
            RefTarget::KeyValue(i) => self.arena_base[6] + i,
            RefTarget::Form(i) => self.arena_base[7] + i,
            RefTarget::FieldRegion(i) => self.arena_base[8] + i,
            RefTarget::FieldItem(i) => self.arena_base[9] + i,
            RefTarget::Track(i) => self.arena_base[10] + i,
        }
    }

    pub(super) fn record_child(&mut self, parent: RefTarget, child: RefTarget) -> bool {
        let idx = self.slot(child);
        let slot = &mut self.child_owner[idx];
        if slot.is_none() {
            *slot = Some(parent);
            true
        } else {
            self.extra_owned_edges.insert((parent, child));
            false
        }
    }

    pub(super) fn mark_caption(&mut self, parent: RefTarget, child: RefTarget) {
        let s = self.slot(child);
        self.node_flags[s] |= FLAG_CAPTION;
        self.extra_owned_edges.insert((parent, child));
    }

    pub(super) fn mark_footnote(&mut self, parent: RefTarget, child: RefTarget) {
        let s = self.slot(child);
        self.node_flags[s] |= FLAG_FOOTNOTE;
        self.extra_owned_edges.insert((parent, child));
    }

    pub(super) fn is_caption(&self, t: RefTarget) -> bool {
        self.node_flags[self.slot(t)] & FLAG_CAPTION != 0
    }

    pub(super) fn is_footnote(&self, t: RefTarget) -> bool {
        self.node_flags[self.slot(t)] & FLAG_FOOTNOTE != 0
    }

    pub(super) fn child_owner_of(&self, t: RefTarget) -> Option<RefTarget> {
        self.child_owner[self.slot(t)]
    }

    pub(super) fn is_parented(&self, t: RefTarget) -> bool {
        self.child_owner[self.slot(t)].is_some()
    }

    pub(super) fn owns_edge(&self, parent: RefTarget, child: RefTarget) -> bool {
        self.child_owner[self.slot(child)] == Some(parent) || self.extra_owned_edges.contains(&(parent, child))
    }

    pub(super) fn is_graph_cell_owner(&self, owner: RefTarget, target: RefTarget) -> bool {
        self.child_owner[self.slot(target)] == Some(owner) || self.graph_owner.get(&target) == Some(&owner)
    }
}

pub(super) fn bad(self_ref: &str, detail: impl Into<String>) -> PipestreamError {
    PipestreamError::Invalid { self_ref: self_ref.to_owned(), detail: detail.into() }
}

pub(super) fn parse_canonical_index(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || (bytes.len() > 1 && bytes[0] == b'0') {
        return None;
    }
    let mut val = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(usize::from(b - b'0'))?;
    }
    Some(val)
}

/// Resolves a `$ref` string against `doc`, refusing malformed or out-of-bounds pointers.
pub(super) fn resolve_ref(doc: &RawDocument, owner_ref: &str, raw: &str) -> Result<RefTarget, PipestreamError> {
    if raw == "#/body" {
        return doc.body.as_ref().map(|_| RefTarget::Body).ok_or_else(|| bad(owner_ref, "#/body: body root is absent"));
    }
    if raw == "#/furniture" {
        return doc
            .furniture
            .as_ref()
            .map(|_| RefTarget::Furniture)
            .ok_or_else(|| bad(owner_ref, "#/furniture: furniture root is absent"));
    }
    let Some(rest) = raw.strip_prefix("#/") else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': expected '#/...' JSON pointer")));
    };
    let Some((arena, idx_str)) = rest.split_once('/') else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': missing arena index")));
    };
    let Some(idx) = parse_canonical_index(idx_str) else {
        return Err(bad(owner_ref, format!("malformed $ref '{raw}': invalid index '{idx_str}'")));
    };
    let (len, target) = match arena {
        "groups" => (doc.groups.len(), RefTarget::Group(idx)),
        "texts" => (doc.texts.len(), RefTarget::Text(idx)),
        "pictures" => (doc.pictures.len(), RefTarget::Picture(idx)),
        "tables" => (doc.tables.len(), RefTarget::Table(idx)),
        "key_value_items" => (doc.key_value_items.len(), RefTarget::KeyValue(idx)),
        "form_items" => (doc.form_items.len(), RefTarget::Form(idx)),
        "field_regions" => (doc.field_regions.len(), RefTarget::FieldRegion(idx)),
        "field_items" => (doc.field_items.len(), RefTarget::FieldItem(idx)),
        "tracks" => (doc.tracks.len(), RefTarget::Track(idx)),
        _ => return Err(bad(owner_ref, format!("unknown $ref arena '{arena}' in '{raw}'"))),
    };
    if idx >= len {
        return Err(bad(owner_ref, format!("$ref '{raw}' index {idx} out of range (len {len})")));
    }
    Ok(target)
}

pub(super) fn resolve_item_ref(doc: &RawDocument, owner_ref: &str, raw: &str) -> Result<RefTarget, PipestreamError> {
    let target = resolve_ref(doc, owner_ref, raw)?;
    if matches!(target, RefTarget::Body | RefTarget::Furniture) {
        return Err(bad(owner_ref, format!("$ref '{raw}' cannot point to a root container")));
    }
    Ok(target)
}

fn node_links(doc: &RawDocument, t: RefTarget) -> (&str, Option<&str>, &[String]) {
    match t {
        RefTarget::Body => (
            "#/body",
            doc.body.as_ref().and_then(|g| g.parent.as_deref()),
            doc.body.as_ref().map_or(&[], |g| &g.children),
        ),
        RefTarget::Furniture => (
            "#/furniture",
            doc.furniture.as_ref().and_then(|g| g.parent.as_deref()),
            doc.furniture.as_ref().map_or(&[], |g| &g.children),
        ),
        RefTarget::Group(i) => (&doc.groups[i].self_ref, doc.groups[i].parent.as_deref(), &doc.groups[i].children),
        RefTarget::Text(i) => doc.texts[i].variant.as_ref().map_or(("#/texts/?", None, &[][..]), |v| {
            let b = v.base();
            (b.self_ref.as_str(), b.parent.as_deref(), b.children.as_slice())
        }),
        RefTarget::Picture(i) => {
            (&doc.pictures[i].self_ref, doc.pictures[i].parent.as_deref(), &doc.pictures[i].children)
        }
        RefTarget::Table(i) => (&doc.tables[i].self_ref, doc.tables[i].parent.as_deref(), &doc.tables[i].children),
        RefTarget::KeyValue(i) => (
            &doc.key_value_items[i].self_ref,
            doc.key_value_items[i].parent.as_deref(),
            &doc.key_value_items[i].children,
        ),
        RefTarget::Form(i) => {
            (&doc.form_items[i].self_ref, doc.form_items[i].parent.as_deref(), &doc.form_items[i].children)
        }
        RefTarget::FieldRegion(i) => {
            (&doc.field_regions[i].self_ref, doc.field_regions[i].parent.as_deref(), &doc.field_regions[i].children)
        }
        RefTarget::FieldItem(i) => {
            (&doc.field_items[i].self_ref, doc.field_items[i].parent.as_deref(), &doc.field_items[i].children)
        }
        RefTarget::Track(i) => (&doc.tracks[i].self_ref, doc.tracks[i].parent.as_deref(), &doc.tracks[i].children),
    }
}

pub(super) fn children_of(doc: &RawDocument, t: RefTarget) -> &[String] {
    node_links(doc, t).2
}

pub(super) fn parent_of(doc: &RawDocument, t: RefTarget) -> Option<&str> {
    node_links(doc, t).1
}

pub(super) fn ref_name(doc: &RawDocument, t: RefTarget) -> &str {
    node_links(doc, t).0
}

pub(super) fn all_arena_targets(doc: &RawDocument) -> impl Iterator<Item = RefTarget> {
    (0..doc.groups.len())
        .map(RefTarget::Group)
        .chain((0..doc.texts.len()).map(RefTarget::Text))
        .chain((0..doc.pictures.len()).map(RefTarget::Picture))
        .chain((0..doc.tables.len()).map(RefTarget::Table))
        .chain((0..doc.key_value_items.len()).map(RefTarget::KeyValue))
        .chain((0..doc.form_items.len()).map(RefTarget::Form))
        .chain((0..doc.field_regions.len()).map(RefTarget::FieldRegion))
        .chain((0..doc.field_items.len()).map(RefTarget::FieldItem))
        .chain((0..doc.tracks.len()).map(RefTarget::Track))
}

pub(super) fn is_bottom_left(bbox: &BoundingBox) -> bool {
    bbox.coord_origin == CoordOrigin::BottomLeft
        || (bbox.coord_origin != CoordOrigin::TopLeft
            && bbox.coord_origin_raw.as_deref().is_some_and(|s| {
                s.eq_ignore_ascii_case("BOTTOMLEFT") || s.eq_ignore_ascii_case("COORD_ORIGIN_BOTTOMLEFT")
            }))
}

pub(super) fn check_f32_finite(self_ref: &str, what: &str, v: f64) -> Result<(), PipestreamError> {
    if !v.is_finite() || !(v as f32).is_finite() {
        return Err(bad(self_ref, format!("{what} coordinate {v} is not finite")));
    }
    Ok(())
}

pub(super) fn validate_bbox(
    pages: &BTreeMap<i32, PageItem>,
    self_ref: &str,
    page_no: Option<i32>,
    bbox: &BoundingBox,
) -> Result<(), PipestreamError> {
    for (name, v) in [("bbox.l", bbox.l), ("bbox.t", bbox.t), ("bbox.r", bbox.r), ("bbox.b", bbox.b)] {
        check_f32_finite(self_ref, name, v)?;
    }
    if bbox.l > bbox.r {
        return Err(bad(self_ref, format!("inverted bbox horizontal bounds: l ({}) > r ({})", bbox.l, bbox.r)));
    }
    if is_bottom_left(bbox) {
        if bbox.b > bbox.t {
            return Err(bad(
                self_ref,
                format!("inverted bottom-left bbox vertical bounds: b ({}) > t ({})", bbox.b, bbox.t),
            ));
        }
        let Some(pno) = page_no.filter(|&p| p >= 1) else {
            return Err(bad(
                self_ref,
                "bottom-left bbox requires page_no >= 1 with positive pages[page_no].size.height",
            ));
        };
        let Some(h) =
            pages.get(&pno).and_then(|p| p.size.as_ref()).map(|s| s.height).filter(|&h| h.is_finite() && h > 0.0)
        else {
            return Err(bad(
                self_ref,
                format!("bottom-left bbox on page_no {pno} requires pages[{pno}].size.height > 0"),
            ));
        };
        check_f32_finite(self_ref, "page-adjusted bbox.t", h - bbox.t)?;
        check_f32_finite(self_ref, "page-adjusted bbox.b", h - bbox.b)?;
    } else if bbox.t > bbox.b {
        return Err(bad(self_ref, format!("inverted top-left bbox vertical bounds: t ({}) > b ({})", bbox.t, bbox.b)));
    }
    Ok(())
}

pub(super) fn validate_prov(
    pages: &BTreeMap<i32, PageItem>,
    self_ref: &str,
    prov: &[ProvenanceItem],
    text_char_len: Option<usize>,
) -> Result<(), PipestreamError> {
    for p in prov {
        if let Some(kind) = p.unsupported_locator {
            return Err(bad(self_ref, format!("unsupported provenance locator '{kind}'")));
        }
        if p.page_no < 0 {
            return Err(bad(self_ref, format!("provenance page_no {} must be >= 1", p.page_no)));
        }
        let has_valid_page = p.has_page_no && p.page_no >= 1;
        if p.bbox.is_some() && !has_valid_page {
            return Err(bad(self_ref, format!("provenance bbox requires page_no >= 1 (got {})", p.page_no)));
        }
        if let Some((start, end)) = p.charspan {
            if start < 0 || end < start {
                return Err(bad(self_ref, format!("invalid provenance charspan [{start}, {end})")));
            }
            if let Some(max_chars) = text_char_len
                && (end as usize) > max_chars
            {
                return Err(bad(
                    self_ref,
                    format!("provenance charspan [{start}, {end}) exceeds item text length {max_chars}"),
                ));
            }
        }
        if !has_valid_page && p.charspan.is_none() && p.time.is_none() {
            return Err(bad(self_ref, "provenance entry has page_no <= 0 and no non-page locator"));
        }
        if let Some(b) = &p.bbox {
            validate_bbox(pages, self_ref, Some(p.page_no), b)?;
        }
        if let Some(t) = &p.time {
            if !t.start_ms.is_finite() || !t.end_ms.is_finite() {
                return Err(bad(self_ref, "provenance time span has non-finite start_ms or end_ms"));
            }
            if t.end_ms < t.start_ms {
                return Err(bad(
                    self_ref,
                    format!("provenance time span is inverted: end_ms {} < start_ms {}", t.end_ms, t.start_ms),
                ));
            }
        }
    }
    // With some boxes tied to a charspan, a box without one has no text of
    // its own; spreading it over the whole item would claim text it never
    // declared.
    let mut boxed = prov.iter().filter(|p| p.bbox.is_some());
    if boxed.clone().any(|p| p.charspan.is_some()) && boxed.any(|p| p.charspan.is_none()) {
        return Err(bad(self_ref, "provenance mixes bbox entries with and without charspan"));
    }
    Ok(())
}
