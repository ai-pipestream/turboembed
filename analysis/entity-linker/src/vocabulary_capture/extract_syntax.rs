//! Shared token/word syntax view (`SyntaxTable`) for POS/lemma morphology,
//! interior finite-verb filtering, determiner trimming, dependency compound
//! heads, copula patterns (`X is a Y`), and syntactic appositions across both
//! in-memory [`Document`]s and wire `TypedDocumentResult` projections.

use std::borrow::Cow;

use turbo_analysis::{Document, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{
    Dependencies, Lemmas, PosTags, Terms, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};

use crate::ontology::occurrences::words_of_default_tokens;

use super::extract_doc::DocIngestContext;
use super::extract_relations::{
    extract_abbreviations, extract_coreference_variants, extract_relation_edges, record_symmetric_variant,
};
use super::pii_filter::SpanPiiVerdict;
use super::span_index::{DependencyIndex, base_rel};
use super::store::{VocabularyEvidenceStore, push_broader_cue};
use super::types::{BroaderCueKind, EvidencePointer, VariantCueKind, trim_determiner_span, trim_whitespace_span};
use super::writer::DocumentEvidenceWriter;

/// Raw token or word syntax columns used to build a [`SyntaxTable`] from wire projections.
#[derive(Clone, Debug)]
pub struct RawSyntaxColumns<'a> {
    /// Non-empty token or word byte spans in document order. A table whose spans
    /// run out of order carries no usable syntax and is read as an empty one.
    pub spans: Vec<Span>,
    /// Token or word surface slices aligned 1-to-1 with `spans`.
    pub forms: Vec<&'a str>,
    /// POS tags aligned 1-to-1 with `spans` (empty strings when unavailable).
    pub pos: Vec<&'a str>,
    /// Lemmas aligned 1-to-1 with `spans` (empty strings when unavailable).
    pub lemmas: Vec<Cow<'a, str>>,
    /// Dependency head token index in `0..spans.len()` aligned 1-to-1 with `spans`.
    pub heads: Vec<Option<usize>>,
    /// Universal Dependencies relation labels aligned 1-to-1 with `spans`.
    pub rels: Vec<&'a str>,
    /// Whether a POS layer populated `pos`.
    pub has_pos: bool,
    /// Whether an explicit lemma or stemmed-term layer populated `lemmas`.
    pub has_lemmas: bool,
    /// Whether a dependency layer populated `heads` and `rels`.
    pub has_deps: bool,
    /// Whether to synthesize simple plural nominal lemmas when `!has_lemmas && has_pos`.
    pub synthesize_word_lemmas: bool,
}

/// Flattened token/word view over one document for fast span-to-syntax queries.
#[derive(Clone, Debug, Default)]
pub struct SyntaxTable<'a> {
    spans: Vec<Span>,
    forms: Vec<&'a str>,
    pos: Vec<&'a str>,
    lemmas: Vec<Cow<'a, str>>,
    heads: Vec<Option<usize>>,
    rels: Vec<&'a str>,
    has_pos: bool,
    has_lemmas: bool,
    has_deps: bool,
    /// For each token, the first token at or after it that is no determiner.
    content_from: Vec<usize>,
    /// Copulas, subjects and noun phrase bounds, empty without a dependency layer.
    dependencies: DependencyIndex,
}

impl<'a> SyntaxTable<'a> {
    /// Extracts token or word syntax columns from an in-memory [`Document`].
    pub fn from_document(doc: &'a Document, view_id: ViewId, text: &'a str) -> Self {
        let Some(tokens) = doc.get_key(&Key::<Tokens>::DEFAULT).filter(|t| t.spans.view() == view_id) else {
            return Self::default();
        };
        if let Some(words) =
            doc.get_key(&Key::<Words>::DEFAULT).filter(|words| words_of_default_tokens(doc, words, tokens, text))
            && let Some(wpos) = doc.get_key(&Key::<WordPosTags>::DEFAULT).filter(|p| p.len() == words.len())
        {
            return Self::from_word_layers(doc, tokens, words, wpos, text);
        }
        Self::from_token_layers(doc, tokens, text)
    }

    fn from_word_layers(
        doc: &'a Document,
        tokens: &'a Tokens,
        words: &'a Words,
        wpos: &'a WordPosTags,
        text: &'a str,
    ) -> Self {
        let n = words.len();
        let spans: Vec<Span> = (0..n).map(|i| words.token_span(Ix::new(i as u32), tokens)).collect();
        let forms: Vec<&str> = (0..n).map(|i| words.form(Ix::new(i as u32), text, tokens)).collect();
        let pos: Vec<&str> = wpos.tags.iter().map(|&t| wpos.tagset.label(t)).collect();
        let wlemmas = doc.get_key(&Key::<WordLemmas>::DEFAULT).filter(|l| l.len() == n);
        let lemmas: Vec<Cow<'a, str>> = (0..n)
            .map(|i| {
                wlemmas
                    .map(|l| Cow::Borrowed(l.lemma.get(i)))
                    .unwrap_or_else(|| Cow::Owned(simple_nominal_lemma(forms[i], pos[i])))
            })
            .collect();
        let wdeps = doc.get_key(&Key::<WordDependencies>::DEFAULT).filter(|d| d.len() == n);
        let heads = wdeps.map_or_else(|| vec![None; n], |d| d.head.iter().map(|h| h.map(Ix::get)).collect());
        let rels = wdeps.map_or_else(|| vec![""; n], |d| d.relation.iter().map(|&r| d.relations.label(r)).collect());
        Self {
            spans,
            forms,
            pos,
            lemmas,
            heads,
            rels,
            has_pos: true,
            has_lemmas: wlemmas.is_some(),
            has_deps: wdeps.is_some(),
            ..Self::default()
        }
        .indexed()
    }

    fn from_token_layers(doc: &'a Document, tokens: &'a Tokens, text: &'a str) -> Self {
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
        let lemmas: Vec<Cow<'a, str>> = (0..n)
            .map(|i| {
                if let Some(l) = lemmas_layer {
                    Cow::Borrowed(l.lemma.get(i))
                } else if let Some(l) = terms_layer.and_then(|t| t.get(Ix::new(i as u32)).lemma) {
                    Cow::Borrowed(l)
                } else {
                    Cow::Borrowed(forms[i])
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
            ..Self::default()
        }
        .indexed()
    }

    /// Builds a [`SyntaxTable`] from pre-projected wire token or word columns.
    pub fn from_raw_columns(mut cols: RawSyntaxColumns<'a>) -> Self {
        if cols.spans.windows(2).any(|w| w[1].start < w[0].start || w[1].end < w[0].end) {
            return Self::default();
        }
        if cols.synthesize_word_lemmas && !cols.has_lemmas && cols.has_pos {
            for i in 0..cols.spans.len() {
                cols.lemmas[i] = Cow::Owned(simple_nominal_lemma(cols.forms[i], cols.pos[i]));
            }
        } else if !cols.has_lemmas {
            for i in 0..cols.spans.len() {
                if cols.lemmas[i].is_empty() {
                    cols.lemmas[i] = Cow::Borrowed(cols.forms[i]);
                }
            }
        }
        Self {
            spans: cols.spans,
            forms: cols.forms,
            pos: cols.pos,
            lemmas: cols.lemmas,
            heads: cols.heads,
            rels: cols.rels,
            has_pos: cols.has_pos,
            has_lemmas: cols.has_lemmas,
            has_deps: cols.has_deps,
            ..Self::default()
        }
        .indexed()
    }

    /// Fills the per-token lookups once the columns are in place.
    fn indexed(mut self) -> Self {
        let mut next = self.spans.len();
        self.content_from = vec![next; next];
        for i in (0..self.spans.len()).rev() {
            if !is_det_tag(self.pos[i]) && !is_article_word(self.forms[i]) {
                next = i;
            }
            self.content_from[i] = next;
        }
        if self.has_deps {
            self.dependencies = DependencyIndex::new(&self.heads, &self.rels);
        }
        self
    }

    /// Maps a byte `span` to its overlapping `[lo, hi)` token index range.
    pub fn range_for_span(&self, span: Span) -> Option<(usize, usize)> {
        if self.spans.is_empty() || span.is_empty() {
            return None;
        }
        let first = self.spans.partition_point(|s| s.end <= span.start);
        let last = self.spans.partition_point(|s| s.start < span.end);
        (first < last && last <= self.spans.len()).then_some((first, last))
    }

    /// Returns `true` when `span` ends on a nominal token, does not begin with a
    /// function word or verb, and contains no interior finite clause verb.
    pub fn is_clean_nominal_span(&self, span: Span) -> bool {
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

    fn trim_determiners(&self, lo: usize, hi: usize) -> (usize, usize) {
        (self.content_from.get(lo).map_or(hi, |&content| content.min(hi)), hi)
    }

    /// Trims leading determiners and surrounding Unicode whitespace from a contiguous `span`
    /// in `text`, returning the exact UTF-8 byte [`Span`] and `&str` slice.
    pub fn trim_span_determiners<'b>(&self, text: &'b str, span: Span) -> Option<(Span, &'b str)> {
        if let Some((raw_lo, hi)) = self.range_for_span(span) {
            let (lo, hi) = self.trim_determiners(raw_lo, hi);
            if lo < hi && lo > raw_lo {
                let tok_span = Span::new(self.spans[lo].start, self.spans[hi - 1].end);
                if let Some(trimmed) = trim_whitespace_span(text, tok_span) {
                    return Some(trimmed);
                }
            }
        }
        trim_determiner_span(text, span)
    }

    /// Computes `(Option<(lemma, pos_pattern)>, compound_head_surfaces)` for `span`.
    pub fn analyze_candidate_span(&self, text: &str, span: Span) -> (Option<(String, String)>, Vec<String>) {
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
                    if let Some((_, s)) = trim_whitespace_span(text, sub_span) {
                        broader_surfaces.push(s.to_owned());
                    }
                }
                let raw_h_lem = self.lemmas[head_idx].trim();
                let head_lem = if self.has_lemmas && !raw_h_lem.is_empty() && raw_h_lem != "_" {
                    raw_h_lem.to_owned()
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

    /// The noun phrase headed by token `center`, without its determiners, up to six tokens long.
    fn expand_np_around<'b>(&self, text: &'b str, center: usize) -> Option<(Span, &'b str)> {
        let (lo, hi) = self.dependencies.noun_phrase(center)?;
        let (lo, hi) = self.trim_determiners(lo, hi);
        if lo >= hi || hi - lo > 6 {
            return None;
        }
        let sp = Span::new(self.spans[lo].start, self.spans[hi - 1].end);
        self.trim_span_determiners(text, sp)
    }

    fn walk_copulas_and_appositions<'b>(&self, text: &'b str, mut on_cue: impl FnMut(SyntaxCue<'b>)) {
        if !self.has_deps {
            return;
        }
        for pred in 0..self.spans.len() {
            if self.dependencies.has_copula(pred)
                && is_nominal_tag_or_unknown(self.pos[pred], self.has_pos)
                && let Some(pred_np) = self.expand_np_around(text, pred)
            {
                for subj in self.dependencies.subjects(pred) {
                    if let Some(subj_np) = self.expand_np_around(text, subj) {
                        on_cue(SyntaxCue::Copula { subj: subj_np, pred: pred_np });
                    }
                }
            }
            if base_rel(self.rels[pred]) == "appos"
                && let Some(head) = self.heads[pred]
                && let (Some(a), Some(b)) = (self.expand_np_around(text, head), self.expand_np_around(text, pred))
            {
                on_cue(SyntaxCue::Apposition { head: a, appos: b });
            }
        }
    }

    /// Emits nominal copula broader cues and syntactic appositions into `writer`.
    pub fn emit_copulas_and_appositions(&self, writer: &mut DocumentEvidenceWriter<'_>, text: &str) {
        self.walk_copulas_and_appositions(text, |cue| match cue {
            SyntaxCue::Copula { subj: (s_sp, s_surf), pred: (p_sp, p_surf) } => {
                writer.record_broader_cue(s_sp, s_surf, p_sp, p_surf, BroaderCueKind::CopulaPredicate);
            }
            SyntaxCue::Apposition { head, appos } => {
                writer.record_variant_pair(head, appos, VariantCueKind::Apposition);
            }
        });
    }
}

enum SyntaxCue<'a> {
    Copula { subj: (Span, &'a str), pred: (Span, &'a str) },
    Apposition { head: (Span, &'a str), appos: (Span, &'a str) },
}

/// Extracts dependency copulas (`X is a Y`), appositions, abbreviations, coreference
/// chains, and relation edges from `doc` into `store`.
pub(super) fn extract_structural_cues(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    doc: &Document,
    view_id: ViewId,
    syntax: &SyntaxTable<'_>,
) {
    extract_dependency_copulas_and_appos(store, ctx, syntax);
    extract_abbreviations(store, ctx, doc, view_id);
    extract_coreference_variants(store, ctx, doc, view_id);
    extract_relation_edges(store, ctx, doc, view_id);
}

fn extract_dependency_copulas_and_appos(
    store: &mut VocabularyEvidenceStore,
    ctx: &DocIngestContext<'_>,
    syntax: &SyntaxTable<'_>,
) {
    syntax.walk_copulas_and_appositions(ctx.text, |cue| match cue {
        SyntaxCue::Copula { subj: (subj_sp, subj_surf), pred: (pred_sp, pred_surf) } => {
            if let (SpanPiiVerdict::Permitted(subj_pii), SpanPiiVerdict::Permitted(_)) =
                (ctx.pii_guard.evaluate(subj_sp, ctx.filter), ctx.pii_guard.evaluate(pred_sp, ctx.filter))
            {
                let ptr = EvidencePointer { doc_id: ctx.doc_id.to_owned(), span: subj_sp };
                if let Some(entry) =
                    store.touch_term(ctx.doc_seq, subj_surf, ctx.lang, Some(ptr.clone()), &subj_pii, false)
                {
                    push_broader_cue(entry, pred_surf, BroaderCueKind::CopulaPredicate, ptr);
                }
            }
        }
        SyntaxCue::Apposition { head, appos } => {
            record_symmetric_variant(store, ctx, head, appos, VariantCueKind::Apposition);
        }
    });
}

fn is_nominal_tag(tag: &str) -> bool {
    matches!(tag, "NOUN" | "PROPN" | "NN" | "NNS" | "NNP" | "NNPS")
}

fn is_nominal_tag_or_unknown(tag: &str, has_pos: bool) -> bool {
    !has_pos || tag.is_empty() || is_nominal_tag(tag)
}

fn is_det_tag(tag: &str) -> bool {
    matches!(tag, "DET" | "DT" | "PDT" | "WDT")
}

fn is_article_word(w: &str) -> bool {
    ["a", "an", "the"].iter().any(|article| w.eq_ignore_ascii_case(article))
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
