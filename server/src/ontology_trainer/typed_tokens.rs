//! Token, POS, lemma, and dependency table reconstruction from wire [`TypedLayer`]s
//! for `TypedDocumentResult` vocabulary evidence ingestion.

use std::borrow::Cow;

use turbo_analysis::Span;
use turbo_entity_linker::vocabulary_capture::{
    BroaderCueKind, DocumentEvidenceWriter, VariantCueKind, trim_determiner_span, trim_whitespace_span,
};

use crate::offsets::Offsetter;
use crate::proto::result::typed_annotation::Value as AnnValue;
use crate::proto::result::{SpanFragment, TypedLayer};

pub(super) struct WireTokens {
    spans: Vec<Span>,
    pos: Vec<String>,
    lemmas: Vec<String>,
    heads: Vec<Option<usize>>,
    rels: Vec<String>,
    has_pos: bool,
    has_lemmas: bool,
    has_deps: bool,
}

impl WireTokens {
    pub(super) fn from_layers(layers: &[TypedLayer], text: &str, offsetter: &Offsetter) -> Self {
        let use_words = layers.iter().any(|l| l.id == "turbo:pos<turbo:words>" && l.instance.is_empty())
            && layers.iter().any(|l| l.id == "turbo:words" && l.instance.is_empty());
        let anchor_id = if use_words { "turbo:words" } else { "turbo:tokens" };
        let pos_id = if use_words { "turbo:pos<turbo:words>" } else { "turbo:pos" };
        let lemma_id = if use_words { "turbo:lemmas<turbo:words>" } else { "turbo:lemmas" };
        let dep_id = if use_words { "turbo:dependencies<turbo:words>" } else { "turbo:dependencies" };

        let mut spans = Vec::new();
        let mut orig_to_compact: Vec<Option<usize>> = Vec::new();
        if let Some(tl) = layers.iter().find(|l| l.id == anchor_id && l.instance.is_empty()) {
            orig_to_compact.reserve(tl.annotations.len());
            for ann in &tl.annotations {
                if let Some(sp) = envelope_span(&ann.spans, text, offsetter) {
                    let c_idx = spans.len();
                    spans.push(sp);
                    orig_to_compact.push(Some(c_idx));
                } else {
                    orig_to_compact.push(None);
                }
            }
        }

        let n = spans.len();
        let mut pos = vec![String::new(); n];
        let mut lemmas = vec![String::new(); n];
        let mut heads = vec![None; n];
        let mut rels = vec![String::new(); n];
        let (mut has_pos, mut has_lemmas, mut has_deps) = (false, false, false);
        let explicit_lemmas_present = layers.iter().any(|l| l.id == lemma_id && l.instance.is_empty());
        let map_idx = |orig: u32| -> Option<usize> { orig_to_compact.get(orig as usize).copied().flatten() };

        for layer in layers {
            if !layer.instance.is_empty() {
                continue;
            }
            match layer.id.as_str() {
                id if id == pos_id => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::PosTag(pt)) = &ann.value
                            && let Some(c_idx) = map_idx(pt.target_index)
                        {
                            pos[c_idx].clone_from(&pt.tag);
                            has_pos = true;
                        }
                    }
                }
                id if id == lemma_id => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Lemma(lm)) = &ann.value
                            && let Some(c_idx) = map_idx(lm.target_index)
                        {
                            lemmas[c_idx].clone_from(&lm.lemma);
                            has_lemmas = true;
                        }
                    }
                }
                "turbo:terms" if !use_words && !explicit_lemmas_present => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Term(tm)) = &ann.value
                            && let Some(l) = &tm.lemma
                            && let Some(c_idx) = map_idx(tm.token_index)
                        {
                            lemmas[c_idx].clone_from(l);
                            has_lemmas = true;
                        }
                    }
                }
                id if id == dep_id => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Dependency(dp)) = &ann.value
                            && let Some(c_idx) = map_idx(dp.target_index)
                        {
                            heads[c_idx] = dp.head_index.and_then(map_idx);
                            rels[c_idx].clone_from(&dp.relation);
                            has_deps = true;
                        }
                    }
                }
                _ => {}
            }
        }
        Self { spans, pos, lemmas, heads, rels, has_pos, has_lemmas, has_deps }
    }

    pub(super) fn is_clean_nominal(&self, sp: Span) -> bool {
        if !self.has_pos {
            return true;
        }
        let Some((lo, hi)) = self.range_of(sp) else { return true };
        let last = self.pos[hi - 1].as_str();
        let first = self.pos[lo].as_str();
        is_nominal_pos(last)
            && !matches!(
                first,
                "DET"
                    | "DT"
                    | "ADP"
                    | "IN"
                    | "TO"
                    | "AUX"
                    | "MD"
                    | "PRON"
                    | "PRP"
                    | "CCONJ"
                    | "SCONJ"
                    | "VERB"
                    | "VB"
                    | "VBD"
                    | "VBP"
                    | "VBZ"
            )
    }

    pub(super) fn range_of(&self, sp: Span) -> Option<(usize, usize)> {
        if self.spans.is_empty() || sp.is_empty() {
            return None;
        }
        let lo = self.spans.partition_point(|s| s.end <= sp.start);
        let hi = self.spans.partition_point(|s| s.start < sp.end);
        (lo < hi && hi <= self.spans.len()).then_some((lo, hi))
    }

    pub(super) fn trim_det_span<'a>(&self, text: &'a str, sp: Span) -> (Span, &'a str) {
        if let Some((trimmed_sp, slice)) = trim_determiner_span(text, sp) {
            return (trimmed_sp, slice);
        }
        (sp, text.get(sp.range()).map_or("", str::trim))
    }

    pub(super) fn lemma_and_heads(&self, text: &str, sp: Span) -> (Option<(String, String)>, Vec<String>) {
        let Some((lo, hi)) = self.range_of(sp) else { return (None, Vec::new()) };
        let lp = (self.has_pos || self.has_lemmas).then(|| {
            let lems: Vec<&str> = (lo..hi)
                .map(|i| {
                    let l = self.lemmas[i].trim();
                    if !l.is_empty() && l != "_" && (i + 1 == hi || self.has_lemmas) {
                        l
                    } else {
                        text.get(self.spans[i].range()).unwrap_or("")
                    }
                })
                .collect();
            let ps: Vec<&str> = (lo..hi).map(|i| self.pos[i].as_str()).collect();
            (lems.join(" "), ps.join(" "))
        });
        let mut heads = Vec::new();
        if hi - lo >= 2 && (self.has_pos || self.has_deps) {
            let h = self.find_span_head(lo, hi);
            if h > lo {
                if h >= lo + 2 {
                    let sub = Span::new(self.spans[h - 1].start, self.spans[h].end);
                    if let Some(s) = text.get(sub.range()).map(str::trim).filter(|s| !s.is_empty()) {
                        heads.push(s.to_owned());
                    }
                }
                let h_lem = if self.has_lemmas && !self.lemmas[h].trim().is_empty() && self.lemmas[h].trim() != "_" {
                    self.lemmas[h].trim().to_owned()
                } else {
                    text.get(self.spans[h].range()).unwrap_or("").trim().to_owned()
                };
                if !h_lem.is_empty() && !heads.contains(&h_lem) {
                    heads.push(h_lem);
                }
            }
        }
        (lp, heads)
    }

    fn find_span_head(&self, lo: usize, hi: usize) -> usize {
        if self.has_deps {
            for i in (lo..hi).rev() {
                let outside = self.heads[i].is_none_or(|h| h < lo || h >= hi);
                if outside && (!self.has_pos || self.pos[i].is_empty() || is_nominal_pos(&self.pos[i])) {
                    return i;
                }
            }
        }
        for i in (lo..hi).rev() {
            if !self.has_pos || self.pos[i].is_empty() || is_nominal_pos(&self.pos[i]) {
                return i;
            }
        }
        hi - 1
    }

    fn expand_np<'a>(&self, text: &'a str, center: usize) -> Option<(Span, &'a str)> {
        if center >= self.spans.len() {
            return None;
        }
        let (mut lo, mut hi) = (center, center + 1);
        for i in 0..self.spans.len() {
            let r = self.rels[i].split(':').next().unwrap_or("");
            if self.heads[i] == Some(center) && matches!(r, "compound" | "amod" | "flat" | "nummod") {
                lo = lo.min(i);
                hi = hi.max(i + 1);
            }
        }
        let sp = Span::new(self.spans[lo].start, self.spans[hi - 1].end);
        let (sp, surf) = self.trim_det_span(text, sp);
        (!surf.is_empty() && hi - lo <= 6).then_some((sp, surf))
    }

    pub(super) fn emit_copulas_and_appos(&self, writer: &mut DocumentEvidenceWriter<'_>, text: &str) {
        if !self.has_deps {
            return;
        }
        let n = self.spans.len();
        for pred in 0..n {
            let has_cop = (0..n).any(|c| self.heads[c] == Some(pred) && self.rels[c].starts_with("cop"));
            if has_cop && let Some((p_sp, p_surf)) = self.expand_np(text, pred) {
                for subj in 0..n {
                    if self.heads[subj] == Some(pred)
                        && self.rels[subj].starts_with("nsubj")
                        && let Some((s_sp, s_surf)) = self.expand_np(text, subj)
                    {
                        writer.record_broader_cue(s_sp, s_surf, p_sp, p_surf, BroaderCueKind::CopulaPredicate);
                    }
                }
            }
            if self.rels[pred].starts_with("appos")
                && let Some(h) = self.heads[pred]
                && let (Some(a), Some(b)) = (self.expand_np(text, h), self.expand_np(text, pred))
            {
                writer.record_variant_pair(a, b, VariantCueKind::Apposition);
            }
        }
    }
}

fn is_nominal_pos(tag: &str) -> bool {
    matches!(tag, "NOUN" | "PROPN" | "NN" | "NNS" | "NNP" | "NNPS")
}

pub(super) fn non_empty_fragments(frags: &[SpanFragment], text: &str, offsetter: &Offsetter) -> Option<Vec<Span>> {
    let mut out: Vec<Span> = Vec::new();
    for f in frags {
        let sp = offsetter.from_wire(text, "span", f.start, f.end).ok()?;
        if sp.is_empty() {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.end >= sp.start
        {
            last.end = last.end.max(sp.end);
        } else {
            out.push(sp);
        }
    }
    (!out.is_empty()).then_some(out)
}

pub(super) fn envelope_span(frags: &[SpanFragment], text: &str, offsetter: &Offsetter) -> Option<Span> {
    let non_empty = non_empty_fragments(frags, text, offsetter)?;
    let first = non_empty.first()?;
    let last = non_empty.last()?;
    Some(Span::new(first.start, last.end))
}

pub(super) fn wire_span_and_surface<'a>(
    frags: &[SpanFragment],
    text: &'a str,
    offsetter: &Offsetter,
    toks: &WireTokens,
) -> Option<(Span, Cow<'a, str>)> {
    let non_empty = non_empty_fragments(frags, text, offsetter)?;
    if let [single] = non_empty.as_slice() {
        let (sp, surf) = toks.trim_det_span(text, *single);
        return (!surf.is_empty()).then_some((sp, Cow::Borrowed(surf)));
    }
    let env = Span::new(non_empty.first()?.start, non_empty.last()?.end);
    let mut joined = String::new();
    for f in non_empty {
        if let Some((_, part)) = trim_whitespace_span(text, f) {
            if !joined.is_empty() {
                joined.push(' ');
            }
            joined.push_str(part);
        }
    }
    (!joined.is_empty()).then_some((env, Cow::Owned(joined)))
}
