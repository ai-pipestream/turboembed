//! Token, POS, lemma, and dependency table reconstruction from wire [`TypedLayer`]s
//! for `TypedDocumentResult` vocabulary evidence ingestion.

use turbo_analysis::Span;
use turbo_entity_linker::vocabulary_capture::{BroaderCueKind, DocumentEvidenceWriter, VariantCueKind};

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
        let mut spans = Vec::new();
        if let Some(tl) = layers.iter().find(|l| l.id == "turbo:tokens" && l.instance.is_empty()) {
            for ann in &tl.annotations {
                if let Some(sp) = envelope_span(&ann.spans, text, offsetter) {
                    spans.push(sp);
                }
            }
        }
        let n = spans.len();
        let mut pos = vec![String::new(); n];
        let mut lemmas = vec![String::new(); n];
        let mut heads = vec![None; n];
        let mut rels = vec![String::new(); n];
        let (mut has_pos, mut has_lemmas, mut has_deps) = (false, false, false);

        for layer in layers {
            match layer.id.as_str() {
                "turbo:pos" if layer.instance.is_empty() => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::PosTag(pt)) = &ann.value
                            && (pt.target_index as usize) < n
                        {
                            pos[pt.target_index as usize].clone_from(&pt.tag);
                            has_pos = true;
                        }
                    }
                }
                "turbo:lemmas" if layer.instance.is_empty() => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Lemma(lm)) = &ann.value
                            && (lm.target_index as usize) < n
                        {
                            lemmas[lm.target_index as usize].clone_from(&lm.lemma);
                            has_lemmas = true;
                        }
                    }
                }
                "turbo:terms" if layer.instance.is_empty() && !has_lemmas => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Term(tm)) = &ann.value
                            && let Some(l) = &tm.lemma
                            && (tm.token_index as usize) < n
                        {
                            lemmas[tm.token_index as usize].clone_from(l);
                            has_lemmas = true;
                        }
                    }
                }
                "turbo:dependencies" if layer.instance.is_empty() => {
                    for ann in &layer.annotations {
                        if let Some(AnnValue::Dependency(dp)) = &ann.value
                            && (dp.target_index as usize) < n
                        {
                            heads[dp.target_index as usize] = dp.head_index.map(|h| h as usize);
                            rels[dp.target_index as usize].clone_from(&dp.relation);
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
        matches!(last, "NOUN" | "PROPN" | "NN" | "NNS" | "NNP" | "NNPS")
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
        let raw = text.get(sp.range()).unwrap_or("").trim();
        for p in ["the ", "The ", "a ", "A ", "an ", "An "] {
            if let Some(rest) = raw.strip_prefix(p) {
                let shifted = Span::new(sp.start.saturating_add(p.len() as u32), sp.end);
                if text.get(shifted.range()).is_some() {
                    return (shifted, rest.trim());
                }
            }
        }
        (sp, raw)
    }

    pub(super) fn lemma_and_heads(&self, text: &str, sp: Span) -> (Option<(String, String)>, Vec<String>) {
        let Some((lo, hi)) = self.range_of(sp) else { return (None, Vec::new()) };
        let lp = (self.has_pos || self.has_lemmas).then(|| {
            let lems: Vec<&str> = (lo..hi)
                .map(|i| {
                    let l = self.lemmas[i].trim();
                    if !l.is_empty() && (i + 1 == hi || self.has_lemmas) {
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
            let h = hi - 1;
            if h >= lo + 2 {
                let sub = Span::new(self.spans[h - 1].start, self.spans[h].end);
                if let Some(s) = text.get(sub.range()).map(str::trim).filter(|s| !s.is_empty()) {
                    heads.push(s.to_owned());
                }
            }
            let h_lem = if self.has_lemmas && !self.lemmas[h].trim().is_empty() {
                self.lemmas[h].trim().to_owned()
            } else {
                text.get(self.spans[h].range()).unwrap_or("").trim().to_owned()
            };
            if !h_lem.is_empty() && !heads.contains(&h_lem) {
                heads.push(h_lem);
            }
        }
        (lp, heads)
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

pub(super) fn envelope_span(frags: &[SpanFragment], text: &str, offsetter: &Offsetter) -> Option<Span> {
    let first = frags.first()?;
    let last = frags.last()?;
    let s = offsetter.from_wire(text, "span", first.start, last.end).ok()?;
    (!s.is_empty()).then_some(s)
}
