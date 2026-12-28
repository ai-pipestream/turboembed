//! Deterministic binary snapshot decoder (`TEVS0002`) for [`super::VocabularyEvidenceStore`].

use std::collections::BTreeMap;

use turbo_analysis::Span;

use super::codec::MAGIC;
use super::error::TrainerError;
use super::pii_filter::{PiiFilterConfig, PiiKindPolicy, PiiTag};
use super::store::VocabularyEvidenceStore;
use super::types::{
    BroaderCueKind, ConceptLinkEvidence, ContextSentenceSample, EvidencePointer, RelationEvidence, SyntacticBroaderCue,
    TermEvidenceEntry, TermEvidenceKey, VariantCueKind, VariantSurfaceCue,
};

struct BinReader<'a> {
    data: &'a [u8],
    at: usize,
}

struct DecodedEntryCues {
    broader_cues: Vec<SyntacticBroaderCue>,
    variant_cues: Vec<VariantSurfaceCue>,
    relations: Vec<RelationEvidence>,
    existing_links: Vec<ConceptLinkEvidence>,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], TrainerError> {
        let end = self.at.checked_add(n).ok_or_else(|| bad_snap("byte offset overflow"))?;
        let slice = self.data.get(self.at..end).ok_or_else(|| bad_snap("unexpected end of snapshot bytes"))?;
        self.at = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, TrainerError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, TrainerError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(bad_snap(format!("invalid boolean byte {b}"))),
        }
    }

    fn u32(&mut self) -> Result<u32, TrainerError> {
        let b: [u8; 4] = self.take(4)?.try_into().expect("4 bytes");
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, TrainerError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        Ok(u64::from_le_bytes(b))
    }

    fn i64(&mut self) -> Result<i64, TrainerError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        Ok(i64::from_le_bytes(b))
    }

    fn f64(&mut self) -> Result<f64, TrainerError> {
        let b: [u8; 8] = self.take(8)?.try_into().expect("8 bytes");
        let val = f64::from_le_bytes(b);
        if !val.is_finite() {
            return Err(bad_snap("non-finite f64 score in snapshot"));
        }
        Ok(val)
    }

    /// A count of bytes or of items still to read. Every item takes at least one
    /// byte, so a count past the bytes that are left cannot be met. That is the
    /// only bound: the store has no limit on its terms or on the length of a
    /// document id, and what it writes it must be able to read back.
    fn len(&mut self) -> Result<usize, TrainerError> {
        let raw = self.u64()?;
        let n = usize::try_from(raw).map_err(|_| bad_snap("length exceeds usize"))?;
        if n > self.data.len().saturating_sub(self.at) {
            return Err(bad_snap(format!("collection length {n} exceeds remaining snapshot bounds")));
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, TrainerError> {
        let n = self.len()?;
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).map(str::to_owned).map_err(|e| bad_snap(format!("invalid UTF-8 string: {e}")))
    }

    fn opt_string(&mut self) -> Result<Option<String>, TrainerError> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.string().map(Some),
            b => Err(bad_snap(format!("invalid option tag {b}"))),
        }
    }

    fn opt_i64(&mut self) -> Result<Option<i64>, TrainerError> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.i64().map(Some),
            b => Err(bad_snap(format!("invalid option tag {b}"))),
        }
    }

    fn opt_f64(&mut self) -> Result<Option<f64>, TrainerError> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.f64().map(Some),
            b => Err(bad_snap(format!("invalid option tag {b}"))),
        }
    }

    fn span(&mut self) -> Result<Span, TrainerError> {
        let start = self.u32()?;
        let end = self.u32()?;
        if start > end {
            return Err(bad_snap(format!("inverted span {start}..{end}")));
        }
        Ok(Span::new(start, end))
    }

    fn pointer(&mut self) -> Result<EvidencePointer, TrainerError> {
        Ok(EvidencePointer { doc_id: self.string()?, span: self.span()? })
    }

    fn pii_tags(&mut self) -> Result<Vec<PiiTag>, TrainerError> {
        let n = self.len()?;
        let mut out = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            out.push(PiiTag { kind: self.string()?, permission_ref: self.string()? });
        }
        Ok(out)
    }

    fn ranked_score_map(&mut self) -> Result<BTreeMap<String, (f64, u64)>, TrainerError> {
        let len = self.len()?;
        let mut out = BTreeMap::new();
        for _ in 0..len {
            out.insert(self.string()?, (self.f64()?, self.u64()?));
        }
        Ok(out)
    }
}

fn bad_snap(detail: impl Into<String>) -> TrainerError {
    TrainerError::SnapshotFormat { detail: detail.into() }
}

pub(super) fn decode_store_bytes(bytes: &[u8]) -> Result<VocabularyEvidenceStore, TrainerError> {
    let mut r = BinReader::new(bytes);
    let magic = r.take(8)?;
    if magic != MAGIC {
        return Err(bad_snap("unrecognized snapshot header magic (expected TEVS0002)"));
    }
    let snapshot_version = r.u64()?;
    let documents_ingested = r.u64()?;
    let next_doc_seq = r.u64()?;
    let default_language = r.string()?;

    let enabled = r.bool()?;
    let global_permission_ref = r.opt_string()?;
    let allowed_count = r.len()?;
    let mut allowed_kinds = Vec::with_capacity(allowed_count.min(32));
    for _ in 0..allowed_count {
        allowed_kinds.push(PiiKindPolicy { kind: r.string()?, permission_ref: r.string()? });
    }
    let pii_filter = PiiFilterConfig { enabled, global_permission_ref, allowed_kinds };

    let mut documents = BTreeMap::new();
    for _ in 0..r.len()? {
        let (id, seq) = (r.string()?, r.u64()?);
        if seq == 0 || seq > next_doc_seq || documents.insert(id, seq).is_some() {
            return Err(bad_snap("invalid or repeated document in snapshot"));
        }
    }

    let entry_count = r.len()?;
    let mut entries = BTreeMap::new();
    for _ in 0..entry_count {
        let entry = decode_entry(&mut r)?;
        if entries.insert(entry.key.clone(), entry).is_some() {
            return Err(bad_snap("duplicate TermEvidenceKey in snapshot"));
        }
    }
    if r.at != bytes.len() {
        return Err(bad_snap("trailing bytes after vocabulary evidence snapshot"));
    }
    VocabularyEvidenceStore::from_decoded_parts(
        snapshot_version,
        documents_ingested,
        next_doc_seq,
        default_language,
        pii_filter,
        documents,
        entries,
    )
}

fn decode_entry(r: &mut BinReader<'_>) -> Result<TermEvidenceEntry, TrainerError> {
    let key = TermEvidenceKey { folded_surface: r.string()?, language: r.string()? };
    if key.folded_surface.trim().is_empty() || key.language.trim().is_empty() {
        return Err(bad_snap("blank folded_surface or language in snapshot key"));
    }
    let surf_len = r.len()?;
    let mut surface_counts = BTreeMap::new();
    for _ in 0..surf_len {
        surface_counts.insert(r.string()?, r.u64()?);
    }
    let (term_count, doc_frequency) = (r.u64()?, r.u64()?);
    let docs_len = r.len()?;
    let mut docs: Vec<(u64, bool)> = Vec::with_capacity(docs_len.min(16));
    for _ in 0..docs_len {
        let row = (r.u64()?, r.bool()?);
        if docs.last().is_some_and(|last| last.0 >= row.0) {
            return Err(bad_snap("documents of a term out of order in snapshot"));
        }
        docs.push(row);
    }
    let ptr_len = r.len()?;
    let mut pointers = Vec::with_capacity(ptr_len.min(16));
    for _ in 0..ptr_len {
        pointers.push(r.pointer()?);
    }
    let best_context = decode_best_context(r)?;
    let entity_kinds = r.ranked_score_map()?;
    let lp_len = r.len()?;
    let mut lemma_pos = BTreeMap::new();
    for _ in 0..lp_len {
        lemma_pos.insert((r.string()?, r.string()?), r.u64()?);
    }
    let cues = decode_entry_cues(r)?;
    let categories = r.ranked_score_map()?;

    Ok(TermEvidenceEntry {
        key,
        surface_counts,
        term_count,
        doc_frequency,
        docs,
        sent_again: false,
        pointers,
        best_context,
        entity_kinds,
        lemma_pos,
        broader_cues: cues.broader_cues,
        variant_cues: cues.variant_cues,
        relations: cues.relations,
        existing_links: cues.existing_links,
        categories,
        first_seen_epoch_day: r.opt_i64()?,
        last_seen_epoch_day: r.opt_i64()?,
        yake_score: r.opt_f64()?,
        textrank_score: r.opt_f64()?,
        noun_chunk_count: r.u64()?,
        entity_mention_count: r.u64()?,
        glossary_miss_count: r.u64()?,
        pii_tags: r.pii_tags()?,
    })
}

fn decode_best_context(r: &mut BinReader<'_>) -> Result<Option<ContextSentenceSample>, TrainerError> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(ContextSentenceSample {
            sentence: r.string()?,
            doc_id: r.string()?,
            span: r.span()?,
            score: r.f64()?,
            pii_tags: r.pii_tags()?,
        })),
        b => Err(bad_snap(format!("invalid best_context tag {b}"))),
    }
}

fn decode_entry_cues(r: &mut BinReader<'_>) -> Result<DecodedEntryCues, TrainerError> {
    let bc_len = r.len()?;
    let mut broader_cues = Vec::with_capacity(bc_len.min(16));
    for _ in 0..bc_len {
        let (target_folded, target_surface) = (r.string()?, r.string()?);
        let cue_kind = BroaderCueKind::from_byte(r.u8()?).ok_or_else(|| bad_snap("invalid BroaderCueKind byte"))?;
        broader_cues.push(SyntacticBroaderCue {
            target_folded,
            target_surface,
            cue_kind,
            count: r.u64()?,
            pointer: r.pointer()?,
        });
    }
    let vc_len = r.len()?;
    let mut variant_cues = Vec::with_capacity(vc_len.min(16));
    for _ in 0..vc_len {
        let (variant_folded, variant_surface) = (r.string()?, r.string()?);
        let cue_kind = VariantCueKind::from_byte(r.u8()?).ok_or_else(|| bad_snap("invalid VariantCueKind byte"))?;
        variant_cues.push(VariantSurfaceCue {
            variant_folded,
            variant_surface,
            cue_kind,
            count: r.u64()?,
            pointer: r.pointer()?,
        });
    }
    let rel_len = r.len()?;
    let mut relations = Vec::with_capacity(rel_len.min(16));
    for _ in 0..rel_len {
        relations.push(RelationEvidence {
            relation_kind: r.string()?,
            target_folded: r.string()?,
            target_surface: r.string()?,
            subject_kind: r.string()?,
            object_kind: r.string()?,
            max_score: r.f64()?,
            count: r.u64()?,
            pointer: r.pointer()?,
        });
    }
    let link_len = r.len()?;
    let mut existing_links = Vec::with_capacity(link_len.min(16));
    for _ in 0..link_len {
        existing_links.push(ConceptLinkEvidence {
            scheme_id: r.string()?,
            concept_iri: r.string()?,
            max_score: r.f64()?,
            count: r.u64()?,
            pointer: r.pointer()?,
        });
    }
    Ok(DecodedEntryCues { broader_cues, variant_cues, relations, existing_links })
}
