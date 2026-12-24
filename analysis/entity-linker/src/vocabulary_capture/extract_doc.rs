//! Multi-layer vocabulary evidence extraction from an in-memory [`Document`].

use turbo_analysis::{Document, Ix, Key, Layer, Span, View};
use turbo_analysis_layers::{
    Categories, ConceptInputSource, Concepts, DocumentDate, Entities, Language, Sentences, TemporalValue, Temporals,
};
use turbo_glossary_layers::GlossaryTerms;
use turbo_keywords::{Keywords, TEXTRANK, YAKE};

use crate::layer::LinkedEntities;
use crate::ontology::ConceptInputSelection;
use crate::ontology::occurrences::collect_occurrences;
use crate::similarity::fold_alias;

use super::error::TrainerError;
use super::extract_syntax::{SyntaxTable, extract_structural_cues};
use super::pii_filter::{DocumentPiiGuard, SpanPiiVerdict};
use super::store::{
    VocabularyEvidenceStore, is_worthy_folded_term, push_broader_cue, push_concept_link, push_variant_cue,
    record_entity_on_entry,
};
use super::types::{
    BroaderCueKind, ContextSentenceSample, EvidencePointer, TermEvidenceEntry, VariantCueKind, normalize_lang_tag,
    trim_determiner_span, trim_whitespace_span,
};

const ANNOTATOR_ID: &str = "turbo-entity-linker:vocabulary-evidence";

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
    let doc_categories = extract_doc_categories(doc);
    let doc_epoch_day = extract_doc_epoch_day(doc);
    let sentences = collect_sentence_windows(doc, view_id, text);
    let syntax = SyntaxTable::from_document(doc, view_id, text);
    let glossary_spans = collect_glossary_spans(doc, view);
    let concept_links = collect_doc_concept_links(doc, view);

    let (occurrences, _) = collect_occurrences(ANNOTATOR_ID, doc, view, ConceptInputSelection::all())
        .map_err(|e| TrainerError::Analysis { detail: e.to_string() })?;

    let keywords_layer = doc.get_key(&Key::<Keywords>::DEFAULT);
    let entities_layer = doc.get_key(&Key::<Entities>::DEFAULT);
    let doc_seq = store.begin_document_batch();
    let mut recorded = 0usize;

    if occurrences.is_empty() {
        recorded += ingest_raw_text_fallback(
            store,
            doc_seq,
            doc_id,
            text,
            &lang,
            &sentences,
            &pii_guard,
            &filter,
            &doc_categories,
            doc_epoch_day,
        );
    } else {
        for occ in &occurrences {
            if occ.source != ConceptInputSource::Entity && !syntax.is_clean_nominal_span(occ.envelope) {
                continue;
            }
            let (trimmed_span, surface_str) =
                trim_occurrence_determiner(text, &occ.fragments, occ.envelope, &occ.surface, &syntax);
            let SpanPiiVerdict::Permitted(term_pii) = pii_guard.evaluate(trimmed_span, &filter) else {
                continue;
            };
            let folded = fold_alias(&surface_str);
            if !is_worthy_folded_term(&folded) {
                continue;
            }

            let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span: trimmed_span };
            let (lemma_pos, broader_heads) = syntax.analyze_candidate_span(text, trimmed_span);
            let ctx =
                select_context_sentence(doc_id, text, trimmed_span, &surface_str, &sentences, &pii_guard, &filter);
            let kw_scores = lookup_keyword_scores(doc, view, keywords_layer, occ.envelope, &folded);
            let ent_score =
                occ.entity_index.and_then(|idx| entities_layer.and_then(|e| e.score.get(idx).copied())).unwrap_or(0.85);
            let is_glossary_miss = glossary_spans.as_ref().is_some_and(|gspans| {
                !gspans.iter().any(|&(gsp, _)| gsp.start <= trimmed_span.start && trimmed_span.end <= gsp.end)
            });

            if let Some(entry) = store.touch_term(doc_seq, &surface_str, &lang, Some(ptr.clone()), &term_pii, true) {
                recorded += 1;
                apply_occurrence_metadata(
                    entry,
                    occ.source,
                    occ.ner_kind,
                    ent_score,
                    kw_scores,
                    is_glossary_miss,
                    &doc_categories,
                    doc_epoch_day,
                    ctx,
                );
                if let Some((ref lem, ref pos_pat)) = lemma_pos {
                    let slot = entry.lemma_pos.entry((lem.clone(), pos_pat.clone())).or_insert(0);
                    *slot = slot.saturating_add(1);
                    push_variant_cue(entry, lem, VariantCueKind::InflectedLemma, ptr.clone());
                }
                for head_surf in &broader_heads {
                    push_broader_cue(entry, head_surf, BroaderCueKind::CompoundHead, ptr.clone());
                }
                for (l_sp, scheme_id, iri, score) in &concept_links {
                    if *l_sp == occ.envelope || *l_sp == trimmed_span {
                        push_concept_link(entry, scheme_id, iri, *score, ptr.clone());
                    }
                }
            }

            if let Some((lem, _)) = lemma_pos
                && fold_alias(&lem) != folded
                && is_worthy_folded_term(&fold_alias(&lem))
                && let Some(lem_entry) = store.touch_term(doc_seq, &lem, &lang, Some(ptr.clone()), &term_pii, false)
            {
                push_variant_cue(lem_entry, &surface_str, VariantCueKind::InflectedLemma, ptr);
            }
        }
    }

    if let Some(gspans) = &glossary_spans {
        for (gsp, id) in gspans {
            if turbo_analysis::iri::check_absolute_iri(id).is_ok()
                && let Some((g_trimmed, surf)) = trim_whitespace_span(text, *gsp)
                && let SpanPiiVerdict::Permitted(g_pii) = pii_guard.evaluate(g_trimmed, &filter)
            {
                let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span: g_trimmed };
                if let Some(entry) = store.touch_term(doc_seq, surf, &lang, Some(ptr.clone()), &g_pii, true) {
                    push_concept_link(entry, "glossary", id, 1.0, ptr);
                }
            }
        }
    }

    extract_structural_cues(store, doc_seq, doc_id, doc, view_id, text, &lang, &syntax, &pii_guard, &filter);
    Ok(recorded)
}

#[allow(clippy::too_many_arguments)]
fn apply_occurrence_metadata(
    entry: &mut TermEvidenceEntry,
    source: ConceptInputSource,
    ner_kind: &str,
    ent_score: f64,
    kw_scores: (Option<f64>, Option<f64>),
    is_glossary_miss: bool,
    doc_categories: &[(String, f64)],
    doc_epoch_day: Option<i64>,
    ctx: Option<ContextSentenceSample>,
) {
    match source {
        ConceptInputSource::Entity => {
            entry.entity_mention_count = entry.entity_mention_count.saturating_add(1);
            record_entity_on_entry(entry, ner_kind, ent_score);
        }
        ConceptInputSource::NounChunk => {
            entry.noun_chunk_count = entry.noun_chunk_count.saturating_add(1);
        }
        ConceptInputSource::Keyword => {}
    }
    if let Some(y) = kw_scores.0 {
        entry.yake_score = Some(entry.yake_score.map_or(y, |prev| prev.max(y)));
    }
    if let Some(tr) = kw_scores.1 {
        entry.textrank_score = Some(entry.textrank_score.map_or(tr, |prev| prev.max(tr)));
    }
    if is_glossary_miss {
        entry.glossary_miss_count = entry.glossary_miss_count.saturating_add(1);
    }
    for (cat, score) in doc_categories {
        let slot = entry.categories.entry(cat.clone()).or_insert((*score, 0));
        slot.0 = slot.0.max(*score);
        slot.1 = slot.1.saturating_add(1);
    }
    if let Some(day) = doc_epoch_day {
        entry.observe_date(day);
    }
    if let Some(sample) = ctx {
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
    if let Some((raw_lo, hi)) = syntax.range_for_span(span) {
        let (lo, hi) = syntax.trim_determiners(raw_lo, hi);
        if lo < hi && lo > raw_lo {
            let tok_span = Span::new(syntax.spans[lo].start, syntax.spans[hi - 1].end);
            if let Some((trimmed, s)) = trim_whitespace_span(text, tok_span) {
                return (trimmed, s.to_owned());
            }
        }
    }
    if let Some((trimmed, s)) = trim_determiner_span(text, span) {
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

pub fn split_fallback_sentences(text: &str) -> Vec<Span> {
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

pub fn select_context_sentence(
    doc_id: &str,
    text: &str,
    term_span: Span,
    surface: &str,
    sentences: &[Span],
    pii_guard: &DocumentPiiGuard,
    filter: &super::pii_filter::PiiFilterConfig,
) -> Option<ContextSentenceSample> {
    let sent_span = sentences
        .iter()
        .copied()
        .find(|s| s.start <= term_span.start && term_span.end <= s.end)
        .or_else(|| sentences.iter().copied().find(|s| s.start < term_span.end && term_span.start < s.end))
        .unwrap_or(Span::new(0, text.len() as u32));
    let SpanPiiVerdict::Permitted(sent_pii) = pii_guard.evaluate(sent_span, filter) else {
        return None;
    };
    let (trimmed_span, slice) = trim_whitespace_span(text, sent_span)?;
    Some(ContextSentenceSample {
        sentence: slice.to_owned(),
        doc_id: doc_id.to_owned(),
        span: trimmed_span,
        score: score_definitional_sentence(slice, surface),
        pii_tags: sent_pii,
    })
}

pub fn score_definitional_sentence(sentence: &str, surface: &str) -> f64 {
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

fn lookup_keyword_scores(
    doc: &Document,
    view: &View,
    keywords: Option<&Keywords>,
    span: Span,
    folded: &str,
) -> (Option<f64>, Option<f64>) {
    let Some(kw) = keywords else { return (None, None) };
    let (mut yake, mut textrank) = (None::<f64>, None::<f64>);
    for i in 0..kw.len() {
        let item = kw.get(i);
        let ksp = kw.span(i);
        let mapped =
            if kw.spans.view() == view.id() { Some(ksp) } else { doc.map_span(kw.spans.view(), view.id(), ksp).ok() };
        if mapped == Some(span) || fold_alias(item.phrase) == folded {
            if item.algorithm.eq_ignore_ascii_case(YAKE) {
                yake = Some(yake.map_or(item.score, |p| p.max(item.score)));
            } else if item.algorithm.eq_ignore_ascii_case(TEXTRANK) {
                textrank = Some(textrank.map_or(item.score, |p| p.max(item.score)));
            }
        }
    }
    (yake, textrank)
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
    if let (Some(ents), Some(linked)) =
        (doc.get_key(&Key::<Entities>::DEFAULT), doc.get_key(&Key::<LinkedEntities>::DEFAULT))
        && ents.len() == linked.len()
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

#[allow(clippy::too_many_arguments)]
fn ingest_raw_text_fallback(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    text: &str,
    lang: &str,
    sentences: &[Span],
    pii_guard: &DocumentPiiGuard,
    filter: &super::pii_filter::PiiFilterConfig,
    doc_categories: &[(String, f64)],
    doc_epoch_day: Option<i64>,
) -> usize {
    let toks = scan_raw_word_spans(text);
    let mut recorded = 0usize;
    for win in 1..=3usize {
        if toks.len() < win {
            break;
        }
        for slice in toks.windows(win) {
            let sp = Span::new(slice[0].start, slice[win - 1].end);
            let between = &text[sp.range()];
            if between.contains(['.', ',', ';', ':', '(', ')', '\n', '?', '!']) {
                continue;
            }
            let SpanPiiVerdict::Permitted(pii_tags) = pii_guard.evaluate(sp, filter) else { continue };
            if !is_worthy_folded_term(&fold_alias(&text[slice[0].range()]))
                || !is_worthy_folded_term(&fold_alias(&text[slice[win - 1].range()]))
            {
                continue;
            }
            let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span: sp };
            let ctx = select_context_sentence(doc_id, text, sp, between, sentences, pii_guard, filter);
            if let Some(entry) = store.touch_term(doc_seq, between, lang, Some(ptr), &pii_tags, true) {
                recorded += 1;
                for (cat, sc) in doc_categories {
                    let slot = entry.categories.entry(cat.clone()).or_insert((*sc, 0));
                    slot.0 = slot.0.max(*sc);
                    slot.1 = slot.1.saturating_add(1);
                }
                if let Some(day) = doc_epoch_day {
                    entry.observe_date(day);
                }
                if let Some(sample) = ctx {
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
