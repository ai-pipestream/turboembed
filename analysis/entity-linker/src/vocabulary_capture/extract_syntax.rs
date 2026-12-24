//! Extraction of POS/lemma morphology, dependency compound heads, copula
//! patterns (`X is a Y`), and syntactic appositions from [`Document`].

use turbo_analysis::{Document, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{
    Dependencies, Lemmas, PosTags, Terms, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};

use super::extract_relations::{
    extract_abbreviations, extract_coreference_variants, extract_relation_edges, record_symmetric_variant,
};
use super::pii_filter::{DocumentPiiGuard, PiiFilterConfig, SpanPiiVerdict};
use super::store::{VocabularyEvidenceStore, push_broader_cue};
use super::types::{BroaderCueKind, EvidencePointer, VariantCueKind};

/// Flattened token/word view over one document for fast span-to-syntax queries.
pub(super) struct SyntaxTable<'a> {
    pub(super) spans: Vec<Span>,
    pub(super) forms: Vec<&'a str>,
    pub(super) pos: Vec<&'a str>,
    pub(super) lemmas: Vec<String>,
    pub(super) heads: Vec<Option<usize>>,
    pub(super) rels: Vec<&'a str>,
    pub(super) has_pos: bool,
    pub(super) has_lemmas: bool,
    pub(super) has_deps: bool,
}

impl<'a> SyntaxTable<'a> {
    pub(super) fn from_document(doc: &'a Document, view_id: ViewId, text: &'a str) -> Self {
        let Some(tokens) = doc.get_key(&Key::<Tokens>::DEFAULT).filter(|t| t.spans.view() == view_id) else {
            return Self::empty();
        };
        if let Some(words) = doc.get_key(&Key::<Words>::DEFAULT)
            && let Some(wpos) = doc.get_key(&Key::<WordPosTags>::DEFAULT).filter(|p| p.len() == words.len())
        {
            let n = words.len();
            let spans: Vec<Span> = (0..n).map(|i| words.token_span(Ix::new(i as u32), tokens)).collect();
            let forms: Vec<&str> = (0..n).map(|i| words.form(Ix::new(i as u32), text, tokens)).collect();
            let pos: Vec<&str> = wpos.tags.iter().map(|&t| wpos.tagset.label(t)).collect();
            let wlemmas = doc.get_key(&Key::<WordLemmas>::DEFAULT).filter(|l| l.len() == n);
            let lemmas: Vec<String> = (0..n)
                .map(|i| {
                    wlemmas.map(|l| l.lemma.get(i).to_owned()).unwrap_or_else(|| simple_nominal_lemma(forms[i], pos[i]))
                })
                .collect();
            let wdeps = doc.get_key(&Key::<WordDependencies>::DEFAULT).filter(|d| d.len() == n);
            let heads = wdeps.map_or_else(|| vec![None; n], |d| d.head.iter().map(|h| h.map(Ix::get)).collect());
            let rels =
                wdeps.map_or_else(|| vec![""; n], |d| d.relation.iter().map(|&r| d.relations.label(r)).collect());
            return Self {
                spans,
                forms,
                pos,
                lemmas,
                heads,
                rels,
                has_pos: true,
                has_lemmas: wlemmas.is_some(),
                has_deps: wdeps.is_some(),
            };
        }

        let n = tokens.len();
        let spans: Vec<Span> = (0..n).map(|i| tokens.spans.get(Ix::new(i as u32))).collect();
        let forms: Vec<&str> = spans.iter().map(|sp| text.get(sp.range()).unwrap_or("")).collect();
        let pos_layer = doc.get_key(&Key::<PosTags>::DEFAULT).filter(|p| p.len() == n);
        let pos: Vec<&str> = match pos_layer {
            Some(p) => p.tags.iter().map(|&t| p.tagset.label(t)).collect(),
            None => vec![""; n],
        };
        let lemmas_layer = doc.get_key(&Key::<Lemmas>::DEFAULT).filter(|l| l.len() == n);
        let terms_layer = doc.get_key(&Key::<Terms>::DEFAULT).filter(|t| t.len() == n);
        let has_lemmas = lemmas_layer.is_some() || terms_layer.is_some_and(|t| t.lemma.is_some());
        let lemmas: Vec<String> = (0..n)
            .map(|i| {
                if let Some(l) = lemmas_layer {
                    l.lemma.get(i).to_owned()
                } else if let Some(l) = terms_layer.and_then(|t| t.get(Ix::new(i as u32)).lemma) {
                    l.to_owned()
                } else {
                    forms[i].to_owned()
                }
            })
            .collect();
        let deps = doc.get_key(&Key::<Dependencies<Tokens>>::DEFAULT).filter(|d| d.len() == n);
        let heads = deps.map_or_else(|| vec![None; n], |d| d.head.iter().map(|h| h.map(Ix::get)).collect());
        let rels = deps.map_or_else(|| vec![""; n], |d| d.relation.iter().map(|&r| d.relations.label(r)).collect());
        Self {
            spans,
            forms,
            pos,
            lemmas,
            heads,
            rels,
            has_pos: pos_layer.is_some(),
            has_lemmas,
            has_deps: deps.is_some(),
        }
    }

    fn empty() -> Self {
        Self {
            spans: Vec::new(),
            forms: Vec::new(),
            pos: Vec::new(),
            lemmas: Vec::new(),
            heads: Vec::new(),
            rels: Vec::new(),
            has_pos: false,
            has_lemmas: false,
            has_deps: false,
        }
    }

    pub(super) fn range_for_span(&self, span: Span) -> Option<(usize, usize)> {
        if self.spans.is_empty() || span.is_empty() {
            return None;
        }
        let first = self.spans.partition_point(|s| s.end <= span.start);
        let last = self.spans.partition_point(|s| s.start < span.end);
        (first < last && last <= self.spans.len()).then_some((first, last))
    }

    pub(super) fn is_clean_nominal_span(&self, span: Span) -> bool {
        if !self.has_pos {
            return true;
        }
        let Some((lo, hi)) = self.range_for_span(span) else {
            return true;
        };
        is_nominal_tag(self.pos[hi - 1])
            && !is_function_or_verb_tag(self.pos[lo])
            && !(lo..hi).any(|i| is_clause_verb_tag(self.pos[i]))
    }

    pub(super) fn trim_determiners(&self, mut lo: usize, hi: usize) -> (usize, usize) {
        while lo < hi && (is_det_tag(self.pos[lo]) || is_article_word(self.forms[lo])) {
            lo += 1;
        }
        (lo, hi)
    }

    pub(super) fn analyze_candidate_span(&self, text: &str, span: Span) -> (Option<(String, String)>, Vec<String>) {
        let Some((raw_lo, hi)) = self.range_for_span(span) else {
            return (None, Vec::new());
        };
        let (lo, hi) = self.trim_determiners(raw_lo, hi);
        if lo >= hi {
            return (None, Vec::new());
        }
        let lemma_pos = if self.has_pos || self.has_lemmas {
            let mut lem_parts = Vec::with_capacity(hi - lo);
            let mut pos_parts = Vec::with_capacity(hi - lo);
            for i in lo..hi {
                let raw_lem = self.lemmas[i].trim();
                let clean_lem = if raw_lem.is_empty() || raw_lem == "_" { self.forms[i] } else { raw_lem };
                lem_parts.push(if i + 1 == hi || self.has_lemmas { clean_lem } else { self.forms[i] });
                if self.has_pos {
                    pos_parts.push(self.pos[i]);
                }
            }
            Some((lem_parts.join(" "), pos_parts.join(" ")))
        } else {
            None
        };

        let mut broader_surfaces = Vec::new();
        if hi - lo >= 2 && (self.has_deps || self.has_pos) {
            let head_idx = self.find_span_head(lo, hi);
            if head_idx > lo && is_nominal_tag_or_unknown(self.pos[head_idx], self.has_pos) {
                if head_idx >= lo + 2 {
                    let sub_span = Span::new(self.spans[head_idx - 1].start, self.spans[head_idx].end);
                    if let Some(s) = text.get(sub_span.range()).map(str::trim).filter(|s| !s.is_empty()) {
                        broader_surfaces.push(s.to_owned());
                    }
                }
                let head_lem = if self.has_lemmas && !self.lemmas[head_idx].trim().is_empty() {
                    self.lemmas[head_idx].trim().to_owned()
                } else {
                    self.forms[head_idx].trim().to_owned()
                };
                if !head_lem.is_empty() && !broader_surfaces.contains(&head_lem) {
                    broader_surfaces.push(head_lem);
                }
            }
        }
        (lemma_pos, broader_surfaces)
    }

    fn find_span_head(&self, lo: usize, hi: usize) -> usize {
        if self.has_deps {
            for i in (lo..hi).rev() {
                let outside = self.heads[i].is_none_or(|h| h < lo || h >= hi);
                if outside && is_nominal_tag_or_unknown(self.pos[i], self.has_pos) {
                    return i;
                }
            }
        }
        for i in (lo..hi).rev() {
            if is_nominal_tag_or_unknown(self.pos[i], self.has_pos) {
                return i;
            }
        }
        hi - 1
    }

    fn expand_np_around(&self, text: &'a str, center: usize) -> Option<(Span, &'a str)> {
        if center >= self.spans.len() {
            return None;
        }
        let mut lo = center;
        let mut hi = center + 1;
        if self.has_deps {
            for i in 0..self.spans.len() {
                if self.heads[i] == Some(center) && is_np_modifier_rel(self.rels[i]) {
                    lo = lo.min(i);
                    hi = hi.max(i + 1);
                }
            }
        } else if self.has_pos {
            while lo > 0 && is_prenominal_modifier_tag(self.pos[lo - 1]) {
                lo -= 1;
            }
        }
        let (lo, hi) = self.trim_determiners(lo, hi);
        if lo >= hi || hi - lo > 6 {
            return None;
        }
        let sp = Span::new(self.spans[lo].start, self.spans[hi - 1].end);
        let surf = text.get(sp.range())?.trim();
        (!surf.is_empty()).then_some((sp, surf))
    }
}

/// Extracts dependency copulas (`X is a Y`), appositions, abbreviations, coreference
/// chains, and relation edges from `doc` into `store`.
#[allow(clippy::too_many_arguments)]
pub(super) fn extract_structural_cues(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    doc: &Document,
    view_id: ViewId,
    text: &str,
    lang: &str,
    syntax: &SyntaxTable<'_>,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    extract_dependency_copulas_and_appos(store, doc_seq, doc_id, text, lang, syntax, pii_guard, filter);
    extract_abbreviations(store, doc_seq, doc_id, doc, view_id, text, lang, pii_guard, filter);
    extract_coreference_variants(store, doc_seq, doc_id, doc, view_id, text, lang, pii_guard, filter);
    extract_relation_edges(store, doc_seq, doc_id, doc, view_id, text, lang, pii_guard, filter);
}

#[allow(clippy::too_many_arguments)]
fn extract_dependency_copulas_and_appos(
    store: &mut VocabularyEvidenceStore,
    doc_seq: u64,
    doc_id: &str,
    text: &str,
    lang: &str,
    syntax: &SyntaxTable<'_>,
    pii_guard: &DocumentPiiGuard,
    filter: &PiiFilterConfig,
) {
    if !syntax.has_deps {
        return;
    }
    let n = syntax.spans.len();
    for pred in 0..n {
        let has_cop = (0..n).any(|c| syntax.heads[c] == Some(pred) && base_rel(syntax.rels[c]) == "cop");
        if has_cop
            && is_nominal_tag_or_unknown(syntax.pos[pred], syntax.has_pos)
            && let Some((pred_sp, pred_surf)) = syntax.expand_np_around(text, pred)
            && let SpanPiiVerdict::Permitted(_) = pii_guard.evaluate(pred_sp, filter)
        {
            for subj in 0..n {
                if syntax.heads[subj] == Some(pred)
                    && matches!(base_rel(syntax.rels[subj]), "nsubj" | "nsubjpass")
                    && let Some((subj_sp, subj_surf)) = syntax.expand_np_around(text, subj)
                    && let SpanPiiVerdict::Permitted(subj_pii) = pii_guard.evaluate(subj_sp, filter)
                {
                    let ptr = EvidencePointer { doc_id: doc_id.to_owned(), span: subj_sp };
                    if let Some(entry) = store.touch_term(doc_seq, subj_surf, lang, Some(ptr.clone()), &subj_pii, false)
                    {
                        push_broader_cue(entry, pred_surf, BroaderCueKind::CopulaPredicate, ptr);
                    }
                }
            }
        }

        if base_rel(syntax.rels[pred]) == "appos"
            && let Some(head) = syntax.heads[pred]
            && let Some((a_sp, a_surf)) = syntax.expand_np_around(text, head)
            && let Some((b_sp, b_surf)) = syntax.expand_np_around(text, pred)
        {
            record_symmetric_variant(
                store,
                doc_seq,
                doc_id,
                lang,
                (a_sp, a_surf),
                (b_sp, b_surf),
                VariantCueKind::Apposition,
                pii_guard,
                filter,
            );
        }
    }
}

fn base_rel(rel: &str) -> &str {
    rel.split(':').next().unwrap_or(rel)
}

fn is_np_modifier_rel(rel: &str) -> bool {
    matches!(base_rel(rel), "compound" | "amod" | "flat" | "nummod")
}

fn is_nominal_tag(tag: &str) -> bool {
    matches!(tag, "NOUN" | "PROPN" | "NN" | "NNS" | "NNP" | "NNPS")
}

fn is_nominal_tag_or_unknown(tag: &str, has_pos: bool) -> bool {
    !has_pos || tag.is_empty() || is_nominal_tag(tag)
}

fn is_prenominal_modifier_tag(tag: &str) -> bool {
    is_nominal_tag(tag) || matches!(tag, "ADJ" | "JJ" | "JJR" | "JJS" | "NUM" | "CD")
}

fn is_det_tag(tag: &str) -> bool {
    matches!(tag, "DET" | "DT" | "PDT" | "WDT")
}

fn is_article_word(w: &str) -> bool {
    matches!(w.to_ascii_lowercase().as_str(), "a" | "an" | "the")
}

fn is_function_or_verb_tag(tag: &str) -> bool {
    matches!(
        tag,
        "DET"
            | "DT"
            | "ADP"
            | "IN"
            | "TO"
            | "AUX"
            | "MD"
            | "PRON"
            | "PRP"
            | "PRP$"
            | "CCONJ"
            | "CC"
            | "SCONJ"
            | "PUNCT"
            | "PART"
    ) || is_clause_verb_tag(tag)
}

fn is_clause_verb_tag(tag: &str) -> bool {
    matches!(tag, "VERB" | "VB" | "VBD" | "VBP" | "VBZ")
}

fn simple_nominal_lemma(form: &str, pos: &str) -> String {
    if matches!(pos, "NOUN" | "NNS") && form.len() > 4 {
        if let Some(stem) = form.strip_suffix("ies") {
            return format!("{stem}y");
        }
        if !form.ends_with("ss")
            && !form.ends_with("us")
            && !form.ends_with("is")
            && let Some(stem) = form.strip_suffix('s')
        {
            return stem.to_owned();
        }
    }
    form.to_owned()
}
