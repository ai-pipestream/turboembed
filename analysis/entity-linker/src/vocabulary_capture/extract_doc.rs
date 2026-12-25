//! Multi-layer vocabulary evidence extraction from an in-memory [`Document`].

use std::collections::HashMap;

use turbo_analysis::{Document, Ix, Key, Layer, Span, View};
use turbo_analysis_layers::{
    Categories, ConceptInputSource, Concepts, DocumentDate, Entities, Language, Sentences, TemporalValue, Temporals,
};
use turbo_glossary_layers::GlossaryTerms;
use turbo_keywords::{Keywords, TEXTRANK, YAKE};

use crate::layer::LinkedEntities;
use crate::ontology::ConceptInputSelection;
use crate::ontology::occurrences::{ExtractedOccurrence, aligned_to_default, collect_occurrences};
use crate::similarity::fold_alias;

use super::error::TrainerError;
use super::extract_syntax::{SyntaxTable, extract_structural_cues};
use super::pii_filter::{DocumentPiiGuard, PiiFilterConfig, SpanPiiVerdict};
use super::span_index::{RowsBySpan, SentenceWindows, SpanCover};
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_concept_link, push_variant_cue,
    record_entity_on_entry,
};
use super::types::{
    BroaderCueKind, ContextSentenceSample, EvidencePointer, TermEvidenceEntry, VariantCueKind, count_up,
    normalize_lang_tag, trim_whitespace_span,
};
use super::writer::{select_context_sentence, split_fallback_sentences};

const ANNOTATOR_ID: &str = "turbo-entity-linker:vocabulary-evidence";

/// Per-document extraction scope shared across occurrence, syntax, coreference, and relation extractors.
pub(super) struct DocIngestContext<'a> {
    pub(super) doc_seq: u64,
    pub(super) doc_id: &'a str,
    pub(super) text: &'a str,
    pub(super) lang: &'a str,
    pub(super) pii_guard: &'a DocumentPiiGuard,
    pub(super) filter: &'a PiiFilterConfig,
}

struct DocMetaLayers<'a> {
    sentences: SentenceWindows,
    syntax: SyntaxTable<'a>,
    /// Text the glossary layer matched, `None` when no glossary ran.
    glossary_cover: Option<SpanCover>,
    concept_links: Vec<(Span, String, String, f64)>,
    concept_links_by_span: RowsBySpan,
    doc_categories: Vec<(String, f64)>,
    doc_epoch_day: Option<i64>,
    keywords: KeywordScores,
    entities: Option<&'a Entities>,
}

struct OccurrenceMeta<'a> {
    source: ConceptInputSource,
    ner_kind: &'a str,
    ent_score: f64,
    kw_scores: AlgorithmScores,
    is_glossary_miss: bool,
    doc_categories: &'a [(String, f64)],
    doc_epoch_day: Option<i64>,
    ctx: Option<ContextSentenceSample>,
}

/// Best score each keyword algorithm gave a phrase.
#[derive(Clone, Copy, Default)]
struct AlgorithmScores {
    yake: Option<f64>,
    textrank: Option<f64>,
}

impl AlgorithmScores {
    fn raise(&mut self, other: Self) {
        self.yake = higher(self.yake, other.yake);
        self.textrank = higher(self.textrank, other.textrank);
    }
}

fn higher(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => a.or(b),
    }
}

/// Keyword scores of one document, found by span or by folded phrase.
#[derive(Default)]
struct KeywordScores {
    by_span: HashMap<Span, AlgorithmScores>,
    by_phrase: HashMap<String, AlgorithmScores>,
}

impl KeywordScores {
    fn new(doc: &Document, view: &View) -> Self {
        let mut index = Self::default();
        let Some(keywords) = doc.get_key(&Key::<Keywords>::DEFAULT) else { return index };
        for i in 0..keywords.len() {
            let item = keywords.get(i);
            let scores = if item.algorithm.eq_ignore_ascii_case(YAKE) {
                AlgorithmScores { yake: Some(item.score), textrank: None }
            } else if item.algorithm.eq_ignore_ascii_case(TEXTRANK) {
                AlgorithmScores { yake: None, textrank: Some(item.score) }
            } else {
                continue;
            };
            let span = keywords.span(i);
            let mapped = if keywords.spans.view() == view.id() {
                Some(span)
            } else {
                doc.map_span(keywords.spans.view(), view.id(), span).ok()
            };
            if let Some(mapped) = mapped {
                index.by_span.entry(mapped).or_default().raise(scores);
            }
            index.by_phrase.entry(fold_alias(item.phrase)).or_default().raise(scores);
        }
        index
    }

    fn lookup(&self, span: Span, folded: &str) -> AlgorithmScores {
        let mut scores = self.by_span.get(&span).copied().unwrap_or_default();
        scores.raise(self.by_phrase.get(folded).copied().unwrap_or_default());
        scores
    }
}

/// Extracts candidate vocabulary and all supporting analysis layer evidence from `doc` into `store`.
pub(super) fn ingest_analysis_document(
    store: &mut VocabularyEvidenceStore,
    doc_id: &str,
    doc: &Document,
) -> Result<usize, TrainerError> {
    let view = doc
        .require(&Key::<View>::DEFAULT)
        .map_err(|e| TrainerError::Analysis { detail: format!("missing source view: {e}") })?;
    let view_id = view.id();
    let text = view.text();
    if text.trim().is_empty() {
        return Ok(0);
    }

    let filter = store.pii_filter().clone();
    let pii_guard = DocumentPiiGuard::from_document(doc, view_id)?;
    let lang = detect_doc_language(doc, store.default_language());
    let (occurrences, _) = collect_occurrences(ANNOTATOR_ID, doc, view, ConceptInputSelection::all())
        .map_err(|e| TrainerError::Analysis { detail: e.to_string() })?;

    let glossary_spans = collect_glossary_spans(doc, view);
    let concept_links = collect_doc_concept_links(doc, view);
    let meta = DocMetaLayers {
        sentences: SentenceWindows::new(collect_sentence_windows(doc, view_id, text)),
        syntax: SyntaxTable::from_document(doc, view_id, text),
        glossary_cover: glossary_spans.as_ref().map(|spans| SpanCover::new(spans.iter().map(|&(sp, _)| sp))),
        concept_links_by_span: RowsBySpan::new(concept_links.iter().map(|&(sp, ..)| sp)),
        concept_links,
        doc_categories: extract_doc_categories(doc),
        doc_epoch_day: extract_doc_epoch_day(doc),
        keywords: KeywordScores::new(doc, view),
        entities: doc.get_key(&Key::<Entities>::DEFAULT),
    };
    let doc_seq = store.begin_document_batch(doc_id);
    let ctx = DocIngestContext { doc_seq, doc_id, text, lang: &lang, pii_guard: &pii_guard, filter: &filter };

    let recorded = if occurrences.is_empty() {
        ingest_raw_text_fallback(store, &ctx, &meta.sentences, &meta.doc_categories, meta.doc_epoch_day)
    } else {
        occurrences.iter().map(|occ| usize::from(ingest_one_occurrence(store, &ctx, &meta, occ))).sum()
    };

    if let Some(gspans) = &glossary_spans {
        ingest_glossary_links(store, &ctx, gspans);
    }
    extract_structural_cues(store, &ctx, doc, view_id, &meta.syntax);
    Ok(recorded)
}

fn ingest_one_occurrence(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    meta: &DocMetaLayers<'_>,
    occ: &ExtractedOccurrence<'_>,
) -> bool {
    if occ.source != ConceptInputSource::Entity && !meta.syntax.is_clean_nominal_span(occ.envelope) {
        return false;
    }
    let (trimmed_span, surface_str) =
        trim_occurrence_determiner(ctx.text, &occ.fragments, occ.envelope, &occ.surface, &meta.syntax);
    let SpanPiiVerdict::Permitted(term_pii) = ctx.pii_guard.evaluate(trimmed_span, ctx.filter) else {
        return false;
    };
    let folded = fold_alias(&surface_str);
    if !is_worthy_folded_term(&folded) {
        return false;
    }

    let ptr = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: trimmed_span };
    let (lemma_pos, broader_heads) = meta.syntax.analyze_candidate_span(ctx.text, trimmed_span);
    let sample = select_context_sentence(
        ctx.doc_id,
        ctx.text,
        trimmed_span,
        &surface_str,
        &meta.sentences,
        ctx.pii_guard,
        ctx.filter,
    );
    let kw_scores = meta.keywords.lookup(occ.envelope, &folded);
    let ent_score =
        occ.entity_index.and_then(|idx| meta.entities.and_then(|e| e.score.get(idx).copied())).unwrap_or(0.85);
    let is_glossary_miss = meta.glossary_cover.as_ref().is_some_and(|cover| !cover.contains(trimmed_span));

    let mut recorded = false;
    if let Some(entry) = store.touch_term(ctx.doc_seq, &surface_str, ctx.lang, Some(ptr.clone()), &term_pii, true) {
        recorded = true;
        apply_occurrence_metadata(
            entry,
            OccurrenceMeta {
                source: occ.source,
                ner_kind: occ.ner_kind,
                ent_score,
                kw_scores,
                is_glossary_miss,
                doc_categories: &meta.doc_categories,
                doc_epoch_day: meta.doc_epoch_day,
                ctx: sample,
            },
        );
        if let Some((ref lem, ref pos_pat)) = lemma_pos {
            let step = entry.step();
            count_up(entry.lemma_pos.entry((lem.clone(), pos_pat.clone())).or_insert(0), step);
            push_variant_cue(entry, lem, VariantCueKind::InflectedLemma, ptr.clone());
        }
        for head_surf in &broader_heads {
            push_broader_cue(entry, head_surf, BroaderCueKind::CompoundHead, ptr.clone());
        }
        for row in meta.concept_links_by_span.at_either(occ.envelope, trimmed_span) {
            let (_, scheme_id, iri, score) = &meta.concept_links[row];
            push_concept_link(entry, scheme_id, iri, *score, ptr.clone());
        }
    }

    if let Some((lem, _)) = lemma_pos
        && fold_alias(&lem) != folded
        && is_worthy_folded_term(&fold_alias(&lem))
        && let Some(lem_entry) = store.touch_term(ctx.doc_seq, &lem, ctx.lang, Some(ptr.clone()), &term_pii, false)
    {
        push_variant_cue(lem_entry, &surface_str, VariantCueKind::InflectedLemma, ptr);
    }
    recorded
}

fn ingest_glossary_links(store: &mut VocabularyEvidenceStore, ctx: &DocIngestContext<'_>, gspans: &[(Span, String)]) {
    for (gsp, id) in gspans {
        if turbo_analysis::iri::check_absolute_iri(id).is_ok()
            && let Some((g_trimmed, surf)) = trim_whitespace_span(ctx.text, *gsp)
            && let SpanPiiVerdict::Permitted(g_pii) = ctx.pii_guard.evaluate(g_trimmed, ctx.filter)
        {
            let ptr = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: g_trimmed };
            if let Some(entry) = store.touch_term(ctx.doc_seq, surf, ctx.lang, Some(ptr.clone()), &g_pii, true) {
                push_concept_link(entry, "glossary", id, 1.0, ptr);
            }
        }
    }
}

fn apply_occurrence_metadata(entry: &mut TermEvidenceEntry, meta: OccurrenceMeta<'_>) {
    let step = entry.step();
    match meta.source {
        ConceptInputSource::Entity => {
            count_up(&mut entry.entity_mention_count, step);
            record_entity_on_entry(entry, meta.ner_kind, meta.ent_score);
        }
        ConceptInputSource::NounChunk => {
            count_up(&mut entry.noun_chunk_count, step);
        }
        ConceptInputSource::Keyword => {}
    }
    if let Some(y) = meta.kw_scores.yake {
        entry.yake_score = Some(entry.yake_score.map_or(y, |prev| prev.max(y)));
    }
    if let Some(tr) = meta.kw_scores.textrank {
        entry.textrank_score = Some(entry.textrank_score.map_or(tr, |prev| prev.max(tr)));
    }
    if meta.is_glossary_miss {
        count_up(&mut entry.glossary_miss_count, step);
    }
    for (cat, score) in meta.doc_categories {
        let slot = entry.categories.entry(cat.clone()).or_insert((*score, 0));
        slot.0 = slot.0.max(*score);
        count_up(&mut slot.1, step);
    }
    if let Some(day) = meta.doc_epoch_day {
        entry.observe_date(day);
    }
    if let Some(sample) = meta.ctx {
        entry.update_context(sample);
    }
}

fn trim_occurrence_determiner(
    text: &str,
    fragments: &[Span],
    span: Span,
    surface: &str,
    syntax: &SyntaxTable<'_>,
) -> (Span, String) {
    if fragments.len() != 1 {
        return (span, surface.trim().to_owned());
    }
    if let Some((trimmed, s)) = syntax.trim_span_determiners(text, span) {
        return (trimmed, s.to_owned());
    }
    (span, surface.trim().to_owned())
}

fn detect_doc_language(doc: &Document, fallback: &str) -> String {
    if let Some(lang) = doc.get_key(&Key::<Language>::DEFAULT)
        && let Some((code, _)) = lang.best()
    {
        return normalize_lang_tag(code);
    }
    normalize_lang_tag(fallback)
}

fn extract_doc_categories(doc: &Document) -> Vec<(String, f64)> {
    let Some(cats) = doc.get_key(&Key::<Categories>::DEFAULT) else { return Vec::new() };
    let Some(row) = cats.get(0) else { return Vec::new() };
    row.selected
        .iter()
        .map(|&tag| {
            let label = row.categories.label(tag).to_owned();
            let score = row.scores.get(tag.0 as usize).copied().unwrap_or(1.0).clamp(0.0, 1.0);
            (label, score)
        })
        .collect()
}

fn extract_doc_epoch_day(doc: &Document) -> Option<i64> {
    if let Some(dd) = doc.get_key(&Key::<DocumentDate>::DEFAULT)
        && let Some(date) = dd.date
    {
        return Some(date.epoch_day());
    }
    if let Some(temps) = doc.get_key(&Key::<Temporals>::DEFAULT) {
        for i in 0..temps.len() {
            if let TemporalValue::Day(d) = temps.value(Ix::new(i as u32)) {
                return Some(d.epoch_day());
            }
        }
    }
    None
}

fn collect_sentence_windows(doc: &Document, view_id: turbo_analysis::ViewId, text: &str) -> Vec<Span> {
    if let Some(sents) = doc.get_key(&Key::<Sentences>::DEFAULT).filter(|s| s.spans.view() == view_id && !s.is_empty())
    {
        return sents.spans.iter().map(|(_, sp)| sp).collect();
    }
    split_fallback_sentences(text)
}

fn collect_glossary_spans(doc: &Document, view: &View) -> Option<Vec<(Span, String)>> {
    let gl = doc.get_key(&Key::<GlossaryTerms>::DEFAULT)?;
    let mut out = Vec::with_capacity(gl.len());
    for i in 0..gl.len() {
        let sp = gl.spans.get(Ix::new(i as u32));
        let mapped = if gl.spans.view() == view.id() {
            sp
        } else {
            match doc.map_span(gl.spans.view(), view.id(), sp) {
                Ok(m) if !m.is_empty() => m,
                _ => continue,
            }
        };
        if let Some(ent) = gl.try_entry_of(i) {
            out.push((mapped, ent.id.to_owned()));
        }
    }
    Some(out)
}

fn collect_doc_concept_links(doc: &Document, view: &View) -> Vec<(Span, String, String, f64)> {
    let mut out = Vec::new();
    if let Some(concepts) = doc.get_key(&Key::<Concepts>::DEFAULT) {
        for (_, occ) in concepts.iter() {
            let mapped = if concepts.spans.view() == view.id() {
                occ.span
            } else {
                match doc.map_span(concepts.spans.view(), view.id(), occ.span) {
                    Ok(m) if !m.is_empty() => m,
                    _ => continue,
                }
            };
            out.push((mapped, occ.scheme_id.to_owned(), occ.concept_iri.to_owned(), occ.score));
        }
    }
    if let Some(ents) = doc.get_key(&Key::<Entities>::DEFAULT)
        && let Some(linked) = aligned_to_default::<Entities, LinkedEntities>(doc, ents.len())
    {
        for (ix, row) in linked.iter() {
            if let Some(kb_id) = row.kb_id {
                let sp = ents.spans.get(ix);
                let mapped = if ents.spans.view() == view.id() {
                    sp
                } else {
                    match doc.map_span(ents.spans.view(), view.id(), sp) {
                        Ok(m) if !m.is_empty() => m,
                        _ => continue,
                    }
                };
                out.push((mapped, row.provider_id.to_owned(), kb_id.to_owned(), row.score));
            }
        }
    }
    out
}

fn ingest_raw_text_fallback(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    sentences: &SentenceWindows,
    doc_categories: &[(String, f64)],
    doc_epoch_day: Option<i64>,
) -> usize {
    let toks = scan_raw_word_spans(ctx.text);
    let mut recorded = 0usize;
    for win in 1..=3usize {
        if toks.len() < win {
            break;
        }
        for slice in toks.windows(win) {
            let sp = Span::new(slice[0].start, slice[win - 1].end);
            let between = &ctx.text[sp.range()];
            if between.contains(['.', ',', ';', ':', '(', ')', '\n', '?', '!']) {
                continue;
            }
            let SpanPiiVerdict::Permitted(pii_tags) = ctx.pii_guard.evaluate(sp, ctx.filter) else { continue };
            if !is_worthy_folded_term(&fold_alias(&ctx.text[slice[0].range()]))
                || !is_worthy_folded_term(&fold_alias(&ctx.text[slice[win - 1].range()]))
            {
                continue;
            }
            let ptr = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: sp };
            let sample =
                select_context_sentence(ctx.doc_id, ctx.text, sp, between, sentences, ctx.pii_guard, ctx.filter);
            if let Some(entry) = store.touch_term(ctx.doc_seq, between, ctx.lang, Some(ptr), &pii_tags, true) {
                recorded += 1;
                let step = entry.step();
                for (cat, sc) in doc_categories {
                    let slot = entry.categories.entry(cat.clone()).or_insert((*sc, 0));
                    slot.0 = slot.0.max(*sc);
                    count_up(&mut slot.1, step);
                }
                if let Some(day) = doc_epoch_day {
                    entry.observe_date(day);
                }
                if let Some(sample) = sample {
                    entry.update_context(sample);
                }
            }
        }
    }
    recorded
}

fn scan_raw_word_spans(text: &str) -> Vec<Span> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, ch) in text.char_indices() {
        if ch.is_alphanumeric() || (ch == '-' && start.is_some()) {
            start.get_or_insert(i);
        } else if let Some(s) = start.take() {
            let trimmed = text[s..i].trim_end_matches('-');
            if !trimmed.is_empty() {
                out.push(Span::new(s as u32, (s + trimmed.len()) as u32));
            }
        }
    }
    if let Some(s) = start {
        let trimmed = text[s..].trim_end_matches('-');
        if !trimmed.is_empty() {
            out.push(Span::new(s as u32, (s + trimmed.len()) as u32));
        }
    }
    out
}
