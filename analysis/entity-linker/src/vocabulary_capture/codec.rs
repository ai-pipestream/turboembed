//! Deterministic binary snapshot encoder (`TEVS0002`) for [`super::VocabularyEvidenceStore`].

use turbo_analysis::Span;

use super::pii_filter::PiiTag;
use super::store::VocabularyEvidenceStore;
use super::types::{EvidencePointer, TermEvidenceEntry, TermEvidenceKey};

pub(super) const MAGIC: [u8; 8] = *b"TEVS0002";

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn new() -> Self {
        Self { buf: Vec::with_capacity(4096) }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }

    fn str(&mut self, s: &str) {
        self.len(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn opt_str(&mut self, s: Option<&str>) {
        match s {
            None => self.u8(0),
            Some(v) => {
                self.u8(1);
                self.str(v);
            }
        }
    }

    fn opt_i64(&mut self, v: Option<i64>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.i64(x);
            }
        }
    }

    fn opt_f64(&mut self, v: Option<f64>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.f64(x);
            }
        }
    }

    fn span(&mut self, sp: Span) {
        self.u32(sp.start);
        self.u32(sp.end);
    }

    fn pointer(&mut self, p: &EvidencePointer) {
        self.str(&p.doc_id);
        self.span(p.span);
    }

    fn pii_tags(&mut self, tags: &[PiiTag]) {
        self.len(tags.len());
        for t in tags {
            self.str(&t.kind);
            self.str(&t.permission_ref);
        }
    }
}

pub(super) fn encode_store_bytes(store: &VocabularyEvidenceStore) -> Vec<u8> {
    let mut w = BinWriter::new();
    w.buf.extend_from_slice(&MAGIC);
    w.u64(store.snapshot_version());
    w.u64(store.documents_ingested());
    w.u64(store.next_doc_seq());
    w.str(store.default_language());

    let pii = store.pii_filter();
    w.bool(pii.enabled);
    w.opt_str(pii.global_permission_ref.as_deref());
    w.len(pii.allowed_kinds.len());
    for rule in &pii.allowed_kinds {
        w.str(&rule.kind);
        w.str(&rule.permission_ref);
    }

    let documents = store.documents();
    w.len(documents.len());
    for (id, &seq) in documents {
        w.str(id);
        w.u64(seq);
    }
    w.len(store.len());
    for (key, entry) in store.entries() {
        encode_entry(&mut w, key, entry);
    }
    w.buf
}

fn encode_entry(w: &mut BinWriter, key: &TermEvidenceKey, entry: &TermEvidenceEntry) {
    w.str(&key.folded_surface);
    w.str(&key.language);
    w.len(entry.surface_counts.len());
    for (surf, &cnt) in &entry.surface_counts {
        w.str(surf);
        w.u64(cnt);
    }
    w.u64(entry.term_count);
    w.u64(entry.doc_frequency);
    w.len(entry.docs.len());
    for &(seq, counted) in &entry.docs {
        w.u64(seq);
        w.bool(counted);
    }
    w.len(entry.pointers.len());
    for ptr in &entry.pointers {
        w.pointer(ptr);
    }
    match &entry.best_context {
        None => w.u8(0),
        Some(ctx) => {
            w.u8(1);
            w.str(&ctx.sentence);
            w.str(&ctx.doc_id);
            w.span(ctx.span);
            w.f64(ctx.score);
            w.pii_tags(&ctx.pii_tags);
        }
    }
    w.len(entry.entity_kinds.len());
    for (k, &(score, cnt)) in &entry.entity_kinds {
        w.str(k);
        w.f64(score);
        w.u64(cnt);
    }
    w.len(entry.lemma_pos.len());
    for ((lemma, pos), &cnt) in &entry.lemma_pos {
        w.str(lemma);
        w.str(pos);
        w.u64(cnt);
    }
    w.len(entry.broader_cues.len());
    for cue in &entry.broader_cues {
        w.str(&cue.target_folded);
        w.str(&cue.target_surface);
        w.u8(cue.cue_kind.to_byte());
        w.u64(cue.count);
        w.pointer(&cue.pointer);
    }
    w.len(entry.variant_cues.len());
    for cue in &entry.variant_cues {
        w.str(&cue.variant_folded);
        w.str(&cue.variant_surface);
        w.u8(cue.cue_kind.to_byte());
        w.u64(cue.count);
        w.pointer(&cue.pointer);
    }
    w.len(entry.relations.len());
    for rel in &entry.relations {
        w.str(&rel.relation_kind);
        w.str(&rel.target_folded);
        w.str(&rel.target_surface);
        w.str(&rel.subject_kind);
        w.str(&rel.object_kind);
        w.f64(rel.max_score);
        w.u64(rel.count);
        w.pointer(&rel.pointer);
    }
    w.len(entry.existing_links.len());
    for link in &entry.existing_links {
        w.str(&link.scheme_id);
        w.str(&link.concept_iri);
        w.f64(link.max_score);
        w.u64(link.count);
        w.pointer(&link.pointer);
    }
    w.len(entry.categories.len());
    for (cat, &(score, cnt)) in &entry.categories {
        w.str(cat);
        w.f64(score);
        w.u64(cnt);
    }
    w.opt_i64(entry.first_seen_epoch_day);
    w.opt_i64(entry.last_seen_epoch_day);
    w.opt_f64(entry.yake_score);
    w.opt_f64(entry.textrank_score);
    w.u64(entry.noun_chunk_count);
    w.u64(entry.entity_mention_count);
    w.u64(entry.glossary_miss_count);
    w.pii_tags(&entry.pii_tags);
}
