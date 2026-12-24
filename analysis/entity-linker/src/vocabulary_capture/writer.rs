//! Encapsulated per-document evidence transaction writer ([`DocumentEvidenceWriter`])
//! used by wire projections (`TypedDocumentResult`) and external analysis hooks.

use turbo_analysis::Span;

use crate::similarity::fold_alias;

use super::extract_doc::{select_context_sentence, split_fallback_sentences};
use super::extract_relations::{clean_coref_alias, record_relation_pair, record_symmetric_variant};
use super::pii_filter::{DocumentPiiGuard, PiiFilterConfig, SpanPiiVerdict};
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_concept_link, push_variant_cue,
    record_entity_on_entry,
};
use super::types::{BroaderCueKind, EvidencePointer, VariantCueKind, normalize_lang_tag};

/// Scoped writer recording multi-layer analysis evidence for a single document
/// into [`VocabularyEvidenceStore`] with automatic PII filtering and sentence context scoring.
pub struct DocumentEvidenceWriter<'a> {
    store: &'a mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: String,
    raw_text: &'a str,
    language: String,
    sentences: Vec<Span>,
    pii_guard: DocumentPiiGuard,
    filter: PiiFilterConfig,
    categories: Vec<(String, f64)>,
    epoch_day: Option<i64>,
    recorded: usize,
}

impl<'a> DocumentEvidenceWriter<'a> {
    pub(super) fn new(
        store: &'a mut VocabularyEvidenceStore,
        doc_id: impl Into<String>,
        raw_text: &'a str,
        language: Option<&str>,
        sentences: Vec<Span>,
        pii_guard: DocumentPiiGuard,
    ) -> Self {
        let filter = store.pii_filter().clone();
        let lang = language.map_or_else(|| store.default_language().to_owned(), normalize_lang_tag);
        let sents = if sentences.is_empty() { split_fallback_sentences(raw_text) } else { sentences };
        let doc_seq = store.begin_document_batch();
        Self {
            store,
            doc_seq,
            doc_id: doc_id.into(),
            raw_text,
            language: lang,
            sentences: sents,
            pii_guard,
            filter,
            categories: Vec::new(),
            epoch_day: None,
            recorded: 0,
        }
    }

    /// Sets document-level domain categories `(category, score)` applied to recorded terms.
    pub fn set_categories(&mut self, categories: Vec<(String, f64)>) {
        self.categories = categories;
    }

    /// Sets the document date (`Date::epoch_day`) applied to recorded terms.
    pub fn set_epoch_day(&mut self, epoch_day: Option<i64>) {
        self.epoch_day = epoch_day;
    }

    /// Number of candidate term occurrences accepted so far in this document.
    pub fn recorded_count(&self) -> usize {
        self.recorded
    }

    /// Records a candidate term occurrence at UTF-8 `span`, honoring the active PII filter.
    #[allow(clippy::too_many_arguments)]
    pub fn record_candidate(
        &mut self,
        span: Span,
        surface: &str,
        entity_kind: Option<(&str, f64)>,
        is_noun_chunk: bool,
        yake_score: Option<f64>,
        textrank_score: Option<f64>,
        is_glossary_miss: bool,
        lemma_pos: Option<(&str, &str)>,
        compound_heads: &[String],
    ) {
        let SpanPiiVerdict::Permitted(pii_tags) = self.pii_guard.evaluate(span, &self.filter) else {
            return;
        };
        let folded = fold_alias(surface);
        if !is_worthy_folded_term(&folded) {
            return;
        }
        let ptr = EvidencePointer { doc_id: self.doc_id.clone(), span };
        let ctx = (!self.raw_text.is_empty())
            .then(|| {
                select_context_sentence(
                    &self.doc_id,
                    self.raw_text,
                    span,
                    surface,
                    &self.sentences,
                    &self.pii_guard,
                    &self.filter,
                )
            })
            .flatten();

        if let Some(entry) =
            self.store.touch_term(self.doc_seq, surface, &self.language, Some(ptr.clone()), &pii_tags, true)
        {
            self.recorded += 1;
            if let Some((ek, sc)) = entity_kind {
                entry.entity_mention_count = entry.entity_mention_count.saturating_add(1);
                record_entity_on_entry(entry, ek, sc);
            }
            if is_noun_chunk {
                entry.noun_chunk_count = entry.noun_chunk_count.saturating_add(1);
            }
            if let Some(y) = yake_score {
                entry.yake_score = Some(entry.yake_score.map_or(y, |p| p.max(y)));
            }
            if let Some(tr) = textrank_score {
                entry.textrank_score = Some(entry.textrank_score.map_or(tr, |p| p.max(tr)));
            }
            if is_glossary_miss {
                entry.glossary_miss_count = entry.glossary_miss_count.saturating_add(1);
            }
            for (cat, sc) in &self.categories {
                let slot = entry.categories.entry(cat.clone()).or_insert((*sc, 0));
                slot.0 = slot.0.max(*sc);
                slot.1 = slot.1.saturating_add(1);
            }
            if let Some(day) = self.epoch_day {
                entry.observe_date(day);
            }
            if let Some(sample) = ctx {
                entry.update_context(sample);
            }
            if let Some((lem, pos)) = lemma_pos {
                let slot = entry.lemma_pos.entry((lem.to_owned(), pos.to_owned())).or_insert(0);
                *slot = slot.saturating_add(1);
                push_variant_cue(entry, lem, VariantCueKind::InflectedLemma, ptr.clone());
            }
            for head in compound_heads {
                push_broader_cue(entry, head, BroaderCueKind::CompoundHead, ptr.clone());
            }
        }

        if let Some((lem, _)) = lemma_pos
            && fold_alias(lem) != folded
            && is_worthy_folded_term(&fold_alias(lem))
            && let Some(le) =
                self.store.touch_term(self.doc_seq, lem, &self.language, Some(ptr.clone()), &pii_tags, false)
        {
            push_variant_cue(le, surface, VariantCueKind::InflectedLemma, ptr);
        }
    }

    /// Records a syntactic broader cue (`CopulaPredicate` or `CompoundHead`) on `(subj_span, subj_surface)`.
    pub fn record_broader_cue(
        &mut self,
        subj_span: Span,
        subj_surface: &str,
        pred_span: Span,
        pred_surface: &str,
        kind: BroaderCueKind,
    ) {
        let (SpanPiiVerdict::Permitted(s_pii), SpanPiiVerdict::Permitted(_)) =
            (self.pii_guard.evaluate(subj_span, &self.filter), self.pii_guard.evaluate(pred_span, &self.filter))
        else {
            return;
        };
        let ptr = EvidencePointer { doc_id: self.doc_id.clone(), span: subj_span };
        if let Some(entry) =
            self.store.touch_term(self.doc_seq, subj_surface, &self.language, Some(ptr.clone()), &s_pii, false)
        {
            push_broader_cue(entry, pred_surface, kind, ptr);
        }
    }

    /// Records a symmetric variant cue (`Apposition`, `Abbreviation`, or `CorefChain`) between two spans.
    pub fn record_variant_pair(&mut self, a: (Span, &str), b: (Span, &str), kind: VariantCueKind) {
        let (a_clean, b_clean) = if kind == VariantCueKind::CorefChain {
            let (Some(ac), Some(bc)) = (clean_coref_alias(a.1), clean_coref_alias(b.1)) else { return };
            ((a.0, ac), (b.0, bc))
        } else {
            (a, b)
        };
        record_symmetric_variant(
            self.store,
            self.doc_seq,
            &self.doc_id,
            &self.language,
            a_clean,
            b_clean,
            kind,
            &self.pii_guard,
            &self.filter,
        );
    }

    /// Records a typed relation edge between `(subj_span, subj_surface, subj_kind)` and `(obj_span, obj_surface, obj_kind)`.
    pub fn record_relation(&mut self, subj: (Span, &str, &str), obj: (Span, &str, &str), rel_kind: &str, score: f64) {
        record_relation_pair(
            self.store,
            self.doc_seq,
            &self.doc_id,
            &self.language,
            subj,
            obj,
            rel_kind,
            score,
            &self.pii_guard,
            &self.filter,
        );
    }

    /// Records an existing concept or entity-linker link on `(span, surface)`.
    pub fn record_concept_link(&mut self, span: Span, surface: &str, scheme_id: &str, concept_iri: &str, score: f64) {
        let SpanPiiVerdict::Permitted(pii) = self.pii_guard.evaluate(span, &self.filter) else {
            return;
        };
        let ptr = EvidencePointer { doc_id: self.doc_id.clone(), span };
        if let Some(entry) =
            self.store.touch_term(self.doc_seq, surface, &self.language, Some(ptr.clone()), &pii, false)
        {
            push_concept_link(entry, scheme_id, concept_iri, score, ptr);
        }
    }
}
