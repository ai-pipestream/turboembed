//! Encapsulated per-document evidence transaction writer ([`DocumentEvidenceWriter`])
//! used by wire projections (`TypedDocumentResult`) and external analysis hooks.

use turbo_analysis::Span;

use crate::similarity::fold_alias;

use super::extract_doc::DocIngestContext;
use super::extract_relations::{
    RelationObservation, clean_coref_alias, record_relation_pair, record_symmetric_variant,
};
use super::pii_filter::{DocumentPiiGuard, PiiFilterConfig, SpanPiiVerdict};
use super::span_index::SentenceWindows;
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_concept_link, push_variant_cue,
    record_entity_on_entry,
};
use super::types::{
    BroaderCueKind, ContextSentenceSample, EvidencePointer, MAX_CONTEXT_SENTENCE_BYTES, VariantCueKind,
    normalize_lang_tag, trim_whitespace_span, truncate_utf8_clean,
};

/// Candidate term observation passed to [`DocumentEvidenceWriter::record_candidate`].
#[derive(Clone, Debug)]
pub struct CandidateObservation<'a> {
    /// UTF-8 byte span of the candidate occurrence.
    pub span: Span,
    /// Trimmed candidate surface text.
    pub surface: &'a str,
    /// Optional NER entity kind and confidence score.
    pub entity_kind: Option<(&'a str, f64)>,
    /// Whether this occurrence came from an `NP` phrase chunk.
    pub is_noun_chunk: bool,
    /// Optional YAKE keyword score.
    pub yake_score: Option<f64>,
    /// Optional TextRank keyword score.
    pub textrank_score: Option<f64>,
    /// Whether a glossary layer ran on the document without matching this span.
    pub is_glossary_miss: bool,
    /// Optional `(lemma, pos_pattern)` derived from token or word syntax.
    pub lemma_pos: Option<(&'a str, &'a str)>,
    /// Trailing nominal compound head surfaces derived from syntax.
    pub compound_heads: &'a [String],
}

/// Scoped writer recording multi-layer analysis evidence for a single document
/// into [`VocabularyEvidenceStore`] with automatic PII filtering and sentence context scoring.
pub struct DocumentEvidenceWriter<'a> {
    store: &'a mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: String,
    raw_text: &'a str,
    language: String,
    sentences: SentenceWindows,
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
            sentences: SentenceWindows::new(sents),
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

    /// Records a candidate term occurrence at UTF-8 `obs.span`, honoring the active PII filter.
    pub fn record_candidate(&mut self, obs: &CandidateObservation<'_>) {
        let SpanPiiVerdict::Permitted(pii_tags) = self.pii_guard.evaluate(obs.span, &self.filter) else {
            return;
        };
        let folded = fold_alias(obs.surface);
        if !is_worthy_folded_term(&folded) {
            return;
        }
        let ptr = EvidencePointer { doc_id: self.doc_id.clone(), span: obs.span };
        let ctx = (!self.raw_text.is_empty())
            .then(|| {
                select_context_sentence(
                    &self.doc_id,
                    self.raw_text,
                    obs.span,
                    obs.surface,
                    &self.sentences,
                    &self.pii_guard,
                    &self.filter,
                )
            })
            .flatten();

        if let Some(entry) =
            self.store.touch_term(self.doc_seq, obs.surface, &self.language, Some(ptr.clone()), &pii_tags, true)
        {
            self.recorded += 1;
            if let Some((ek, sc)) = obs.entity_kind {
                entry.entity_mention_count = entry.entity_mention_count.saturating_add(1);
                record_entity_on_entry(entry, ek, sc);
            }
            if obs.is_noun_chunk {
                entry.noun_chunk_count = entry.noun_chunk_count.saturating_add(1);
            }
            if let Some(y) = obs.yake_score {
                entry.yake_score = Some(entry.yake_score.map_or(y, |p| p.max(y)));
            }
            if let Some(tr) = obs.textrank_score {
                entry.textrank_score = Some(entry.textrank_score.map_or(tr, |p| p.max(tr)));
            }
            if obs.is_glossary_miss {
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
            if let Some((lem, pos)) = obs.lemma_pos {
                let slot = entry.lemma_pos.entry((lem.to_owned(), pos.to_owned())).or_insert(0);
                *slot = slot.saturating_add(1);
                push_variant_cue(entry, lem, VariantCueKind::InflectedLemma, ptr.clone());
            }
            for head in obs.compound_heads {
                push_broader_cue(entry, head, BroaderCueKind::CompoundHead, ptr.clone());
            }
        }

        if let Some((lem, _)) = obs.lemma_pos
            && fold_alias(lem) != folded
            && is_worthy_folded_term(&fold_alias(lem))
            && let Some(le) =
                self.store.touch_term(self.doc_seq, lem, &self.language, Some(ptr.clone()), &pii_tags, false)
        {
            push_variant_cue(le, obs.surface, VariantCueKind::InflectedLemma, ptr);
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
        let ctx = DocIngestContext {
            doc_seq: self.doc_seq,
            doc_id: &self.doc_id,
            text: self.raw_text,
            lang: &self.language,
            pii_guard: &self.pii_guard,
            filter: &self.filter,
        };
        record_symmetric_variant(self.store, &ctx, a_clean, b_clean, kind);
    }

    /// Records a typed relation edge between `(subj_span, subj_surface, subj_kind)` and `(obj_span, obj_surface, obj_kind)`.
    pub fn record_relation(&mut self, subj: (Span, &str, &str), obj: (Span, &str, &str), rel_kind: &str, score: f64) {
        let ctx = DocIngestContext {
            doc_seq: self.doc_seq,
            doc_id: &self.doc_id,
            text: self.raw_text,
            lang: &self.language,
            pii_guard: &self.pii_guard,
            filter: &self.filter,
        };
        let obs = RelationObservation { subj, obj, rel_kind, score };
        record_relation_pair(self.store, &ctx, &obs);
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

pub(super) fn split_fallback_sentences(text: &str) -> Vec<Span> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '.' | '!' | '?' | '\n') {
            let end = idx + ch.len_utf8();
            if !text[start..end].trim().is_empty() {
                out.push(Span::new(start as u32, end as u32));
            }
            start = end;
        }
    }
    if start < text.len() && !text[start..].trim().is_empty() {
        out.push(Span::new(start as u32, text.len() as u32));
    }
    out
}

/// The sentence around `term_span`, cut to the length an entry keeps, unless PII rules withhold it.
pub(super) fn select_context_sentence(
    doc_id: &str,
    text: &str,
    term_span: Span,
    surface: &str,
    sentences: &SentenceWindows,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) -> Option<ContextSentenceSample> {
    let sent_span = sentences.around(term_span).unwrap_or(Span::new(0, text.len() as u32));
    let SpanPiiVerdict::Permitted(sent_pii) = pii_guard.evaluate(sent_span, filter) else {
        return None;
    };
    let (trimmed_span, slice) = trim_whitespace_span(text, sent_span)?;
    let sentence = truncate_utf8_clean(slice, MAX_CONTEXT_SENTENCE_BYTES);
    Some(ContextSentenceSample {
        score: score_definitional_sentence(&sentence, surface),
        sentence,
        doc_id: doc_id.to_owned(),
        span: trimmed_span,
        pii_tags: sent_pii,
    })
}

fn score_definitional_sentence(sentence: &str, surface: &str) -> f64 {
    let low = sentence.to_ascii_lowercase();
    let surf_low = surface.trim().to_ascii_lowercase();
    let mut score: f64 = 0.35;
    if low.contains(&format!("{surf_low} is a "))
        || low.contains(&format!("{surf_low} is an "))
        || low.contains(&format!("{surf_low} refers to "))
        || low.contains(&format!("{surf_low} converts "))
        || low.contains(&format!("{surf_low} measures "))
    {
        score += 0.50;
    } else if low.contains(" is a ") || low.contains(" is an ") || low.contains(" are ") {
        score += 0.20;
    }
    if (8..=36).contains(&sentence.split_whitespace().count()) {
        score += 0.15;
    }
    score.clamp(0.0, 1.0)
}
