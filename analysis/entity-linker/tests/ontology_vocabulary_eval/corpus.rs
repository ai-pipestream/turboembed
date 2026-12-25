//! Deterministic builders for text-only `Document`s (`Sentences`, `Tokens`,
//! `Terms`, `YakeAnnotator` `Keywords`) vs. full analysis `Document`s (adding
//! `PosTags`, `Lemmas`, `Dependencies`, `PhraseChunks`, `Entities`,
//! `Abbreviations`, `Mentions` + `Groups<Mentions>`, `Edges<Entities, Entities>`,
//! `LinkedEntities`, `Categories`, `Language`, and `DocumentDate`).

#[path = "corpus_meta.rs"]
mod corpus_meta;

use std::collections::BTreeMap;

use corpus_meta::{add_abbreviations_and_coref, add_doc_metadata, find_ci, find_token_range, tokenize_words_and_punct};
use turbo_analysis::{
    Annotator, Document, Edge, Edges, Ix, IxRange, Key, Provenance, Span, Spans, Tag, TagSet, View, ViewId,
};
use turbo_analysis_layers::{Dependencies, Entities, Lemmas, PhraseChunks, PosTags, Sentences, Terms, Tokens};
use turbo_entity_linker::{CandidateLink, LinkedEntities, NilReason};
use turbo_keywords::{Stopwords, TextRankAnnotator, YakeAnnotator};

use super::fixture::CorpusDocSpec;

/// Builds the **text-only** pipeline document: only sentence segmentation,
/// tokenization, folded `Terms`, and statistical `YakeAnnotator` (`turbo:keywords`).
pub fn build_text_only_doc(spec: &CorpusDocSpec) -> Document {
    let mut doc = Document::new(spec.text);
    let _tok_spans = add_sentences_tokens_and_terms(&mut doc, spec.text, &[]);
    let view = doc.require(&Key::<View>::DEFAULT).unwrap();
    let sents = doc.require(&Key::<Sentences>::DEFAULT).unwrap();
    let toks = doc.require(&Key::<Tokens>::DEFAULT).unwrap();
    let terms = doc.require(&Key::<Terms>::DEFAULT).unwrap();
    let stopwords = Stopwords::custom([
        "a", "an", "the", "is", "are", "into", "to", "in", "on", "of", "for", "with", "and", "or", "by", "when",
        "across", "beside", "behind", "around", "inside", "under", "without", "before", "each", "every", "its",
    ])
    .unwrap();
    let yake = YakeAnnotator::new(stopwords);
    let (kw,) = yake.annotate((view, sents, toks, terms)).unwrap();
    doc.add(&Key::DEFAULT, kw, Provenance::by("turbo-keywords:yake")).unwrap();
    doc
}

/// Builds the **full analysis** pipeline document containing all linguistic,
/// syntactic, coreference, entity-linking, relation, category, language, and date layers.
pub fn build_full_analysis_doc(spec: &CorpusDocSpec) -> Document {
    let mut doc = Document::new(spec.text);
    let tok_spans = add_sentences_tokens_and_terms(&mut doc, spec.text, spec.plural_nouns);
    add_pos_lemmas_and_chunks(&mut doc, spec, &tok_spans);
    add_dependencies(&mut doc, spec, &tok_spans);

    // Run TextRank keywords (TextRank reads PosTags).
    {
        let view = doc.require(&Key::<View>::DEFAULT).unwrap();
        let sents = doc.require(&Key::<Sentences>::DEFAULT).unwrap();
        let toks = doc.require(&Key::<Tokens>::DEFAULT).unwrap();
        let terms = doc.require(&Key::<Terms>::DEFAULT).unwrap();
        let pos = doc.require(&Key::<PosTags>::DEFAULT).unwrap();
        let (kw_tr,) = TextRankAnnotator::new().annotate((view, sents, toks, pos, terms)).unwrap();
        doc.add(&Key::DEFAULT, kw_tr, Provenance::by("turbo-keywords:textrank")).unwrap();
    }

    add_entities_links_and_relations(&mut doc, spec, &tok_spans);
    add_abbreviations_and_coref(&mut doc, spec, &tok_spans);
    add_doc_metadata(&mut doc, spec);
    doc
}

fn add_sentences_tokens_and_terms(doc: &mut Document, text: &str, plural_nouns: &[(&str, &str)]) -> Vec<Span> {
    let mut sent_spans = Spans::<Sentences>::new(ViewId::SOURCE);
    sent_spans.push(Span::new(0, text.len() as u32));
    doc.add(&Key::DEFAULT, Sentences { spans: sent_spans }, Provenance::by("test:sentences")).unwrap();

    let raw_toks = tokenize_words_and_punct(text);
    let mut tok_spans = Spans::<Tokens>::new(ViewId::SOURCE);
    let mut sent_ixs = Vec::with_capacity(raw_toks.len());
    let mut terms = Terms::default();
    let mut lemma_col = turbo_analysis_layers::Strs::default();

    let mut head_lemma_overrides: BTreeMap<usize, String> = BTreeMap::new();
    for &(plural_surf, singular_surf) in plural_nouns {
        if let Some(byte_pos) = find_ci(text, plural_surf) {
            let p_end = (byte_pos + plural_surf.len()) as u32;
            if let Some(tok_idx) = raw_toks.iter().position(|sp| sp.end == p_end) {
                let sing_head = singular_surf.split_whitespace().next_back().unwrap_or(singular_surf);
                head_lemma_overrides.insert(tok_idx, sing_head.to_owned());
            }
        }
    }

    for (idx, &sp) in raw_toks.iter().enumerate() {
        tok_spans.push(sp);
        sent_ixs.push(Ix::new(0));
        let surf = &text[sp.range()];
        let folded = surf.to_ascii_lowercase();
        terms.surface.push(surf);
        terms.folded.push(&folded);
        if let Some(ov) = head_lemma_overrides.get(&idx) {
            lemma_col.push(ov);
        } else {
            lemma_col.push(surf);
        }
    }
    if !plural_nouns.is_empty() {
        terms.lemma = Some(lemma_col);
    }

    doc.add(&Key::DEFAULT, Tokens { spans: tok_spans, sentence: Some(sent_ixs) }, Provenance::by("test:tokens"))
        .unwrap();
    doc.add(&Key::DEFAULT, terms, Provenance::by("test:terms")).unwrap();
    raw_toks
}

fn add_pos_lemmas_and_chunks(doc: &mut Document, spec: &CorpusDocSpec, tok_spans: &[Span]) {
    let upos = TagSet::new("upos", &["DET", "ADJ", "NOUN", "PROPN", "VERB", "AUX", "ADP", "CCONJ", "PUNCT"]);
    let mut np_ranges: Vec<(usize, usize)> = Vec::new();
    for &(surf, _, _) in spec.entities {
        if let Some((lo, hi)) = find_token_range(spec.text, tok_spans, surf) {
            np_ranges.push((lo, hi));
        }
    }
    for &(a, b) in spec.copulas.iter().chain(spec.appositions).chain(spec.abbreviations) {
        if let Some(r) = find_token_range(spec.text, tok_spans, a) {
            np_ranges.push(r);
        }
        if let Some(r) = find_token_range(spec.text, tok_spans, b) {
            np_ranges.push(r);
        }
    }
    np_ranges.sort_unstable();
    np_ranges.dedup();

    let mut head_lemmas: BTreeMap<usize, &str> = BTreeMap::new();
    for &(plural_surf, singular_surf) in spec.plural_nouns {
        if let Some((_, hi)) = find_token_range(spec.text, tok_spans, plural_surf) {
            let sing_head = singular_surf.split_whitespace().next_back().unwrap_or(singular_surf);
            head_lemmas.insert(hi - 1, sing_head);
        }
    }

    let mut tags = Vec::with_capacity(tok_spans.len());
    let mut lemmas = Lemmas { lemma: turbo_analysis_layers::Strs::default() };
    for (i, &sp) in tok_spans.iter().enumerate() {
        let surf = &spec.text[sp.range()];
        let low = surf.to_ascii_lowercase();
        let in_np = np_ranges.iter().find(|&&(lo, hi)| i >= lo && i < hi);
        let tag_str = if surf.chars().all(|c| !c.is_alphanumeric()) {
            "PUNCT"
        } else if matches!(low.as_str(), "a" | "an" | "the" | "each" | "every") {
            "DET"
        } else if matches!(low.as_str(), "is" | "are") {
            "AUX"
        } else if matches!(low.as_str(), "and" | "or") {
            "CCONJ"
        } else if matches!(
            low.as_str(),
            "in" | "into"
                | "on"
                | "of"
                | "for"
                | "with"
                | "by"
                | "to"
                | "across"
                | "beside"
                | "behind"
                | "around"
                | "inside"
                | "under"
                | "without"
                | "before"
                | "when"
        ) {
            "ADP"
        } else if let Some(&(_, hi)) = in_np {
            if i + 1 == hi {
                if surf.chars().all(|c| !c.is_ascii_lowercase()) && surf.len() >= 2 { "PROPN" } else { "NOUN" }
            } else {
                "ADJ"
            }
        } else if matches!(
            low.as_str(),
            "converting"
                | "deploy"
                | "simplify"
                | "regulates"
                | "mounted"
                | "install"
                | "isolate"
                | "captures"
                | "pair"
                | "monitors"
                | "integrates"
                | "isolates"
                | "starts"
                | "storing"
                | "interrupts"
                | "triggered"
                | "coordinate"
                | "sampling"
                | "streams"
                | "measures"
                | "sweeps"
                | "allow"
                | "validate"
        ) {
            "VERB"
        } else {
            "NOUN"
        };
        tags.push(upos.tag(tag_str).unwrap());
        lemmas.lemma.push(head_lemmas.get(&i).copied().unwrap_or(surf));
    }

    doc.add(&Key::DEFAULT, PosTags { tagset: upos, tags, prob: None }, Provenance::by("test:pos")).unwrap();
    doc.add(&Key::DEFAULT, lemmas, Provenance::by("test:lemmas")).unwrap();

    let chunk_kinds = TagSet::new("chunks", &["NP"]);
    let np_tag = chunk_kinds.tag("NP").unwrap();
    let mut pc_spans = Spans::<PhraseChunks>::new(ViewId::SOURCE);
    let mut pc_toks = Vec::new();
    let mut pc_kind = Vec::new();
    for &(lo, hi) in &np_ranges {
        pc_spans.push(Span::new(tok_spans[lo].start, tok_spans[hi - 1].end));
        pc_toks.push(IxRange::new(lo as u32, hi as u32));
        pc_kind.push(np_tag);
    }
    doc.add(
        &Key::DEFAULT,
        PhraseChunks { spans: pc_spans, tokens: pc_toks, kind: pc_kind, kinds: chunk_kinds },
        Provenance::by("test:phrase-chunks"),
    )
    .unwrap();
}

fn add_dependencies(doc: &mut Document, spec: &CorpusDocSpec, tok_spans: &[Span]) {
    let n = tok_spans.len();
    let rel_set = TagSet::new("ud-rel", &["root", "compound", "nsubj", "cop", "appos", "dep"]);
    let t_root = rel_set.tag("root").unwrap();
    let t_comp = rel_set.tag("compound").unwrap();
    let t_nsubj = rel_set.tag("nsubj").unwrap();
    let t_cop = rel_set.tag("cop").unwrap();
    let t_appos = rel_set.tag("appos").unwrap();
    let t_dep = rel_set.tag("dep").unwrap();

    let mut head: Vec<Option<Ix<Tokens>>> = vec![None; n];
    let mut relation: Vec<Tag> = vec![t_root; n];

    for &(surf, _, _) in spec.entities {
        if let Some((lo, hi)) = find_token_range(spec.text, tok_spans, surf) {
            let h = hi - 1;
            for m in lo..h {
                head[m] = Some(Ix::new(h as u32));
                relation[m] = t_comp;
            }
        }
    }

    for &(subj_np, pred_np) in spec.copulas {
        if let (Some((s_lo, s_hi)), Some((p_lo, p_hi))) =
            (find_token_range(spec.text, tok_spans, subj_np), find_token_range(spec.text, tok_spans, pred_np))
        {
            let s_head = s_hi - 1;
            let p_head = p_hi - 1;
            for m in s_lo..s_head {
                head[m] = Some(Ix::new(s_head as u32));
                relation[m] = t_comp;
            }
            for m in p_lo..p_head {
                head[m] = Some(Ix::new(p_head as u32));
                relation[m] = t_comp;
            }
            if s_head != p_head {
                head[s_head] = Some(Ix::new(p_head as u32));
                relation[s_head] = t_nsubj;
                if let Some(cop_idx) = (s_hi..p_lo)
                    .find(|&i| matches!(spec.text[tok_spans[i].range()].to_ascii_lowercase().as_str(), "is" | "are"))
                {
                    head[cop_idx] = Some(Ix::new(p_head as u32));
                    relation[cop_idx] = t_cop;
                }
            }
        }
    }

    for &(head_np, appos_np) in spec.appositions {
        if let (Some((h_lo, h_hi)), Some((a_lo, a_hi))) =
            (find_token_range(spec.text, tok_spans, head_np), find_token_range(spec.text, tok_spans, appos_np))
        {
            let h_head = h_hi - 1;
            let a_head = a_hi - 1;
            for m in h_lo..h_head {
                head[m] = Some(Ix::new(h_head as u32));
                relation[m] = t_comp;
            }
            for m in a_lo..a_head {
                head[m] = Some(Ix::new(a_head as u32));
                relation[m] = t_comp;
            }
            if h_head != a_head {
                head[a_head] = Some(Ix::new(h_head as u32));
                relation[a_head] = t_appos;
            }
        }
    }

    for i in 0..n {
        if head[i] == Some(Ix::new(i as u32)) {
            head[i] = None;
            relation[i] = t_dep;
        }
    }
    let deps = Dependencies::<Tokens> { head, relation, relations: rel_set };
    deps.check_forest().unwrap();
    doc.add(&Key::DEFAULT, deps, Provenance::by("test:dependencies")).unwrap();
}

fn add_entities_links_and_relations(doc: &mut Document, spec: &CorpusDocSpec, tok_spans: &[Span]) {
    if spec.entities.is_empty() {
        return;
    }
    let mut kind_names: Vec<&str> = spec.entities.iter().map(|&(_, k, _)| k).collect();
    kind_names.sort_unstable();
    kind_names.dedup();
    let kinds = TagSet::new("ner", &kind_names);

    type EntityRow<'a> = (Span, IxRange<Tokens>, Tag, &'a str, Option<(&'a str, f64)>);
    let mut rows: Vec<EntityRow<'_>> = Vec::new();
    for &(surf, k, link) in spec.entities {
        if let Some((lo, hi)) = find_token_range(spec.text, tok_spans, surf) {
            rows.push((
                Span::new(tok_spans[lo].start, tok_spans[hi - 1].end),
                IxRange::new(lo as u32, hi as u32),
                kinds.tag(k).unwrap(),
                surf,
                link,
            ));
        }
    }
    rows.sort_by_key(|r| (r.0.start, r.0.end));

    let mut ent_spans = Spans::<Entities>::new(ViewId::SOURCE);
    let mut ent_toks = Vec::with_capacity(rows.len());
    let mut ent_kind = Vec::with_capacity(rows.len());
    let mut ent_score = Vec::with_capacity(rows.len());
    let mut linked = LinkedEntities::with_capacity(rows.len());

    for (idx, &(sp, tr, ktag, surf, link)) in rows.iter().enumerate() {
        ent_spans.push(sp);
        ent_toks.push(tr);
        ent_kind.push(ktag);
        ent_score.push(0.93);
        match link {
            Some((iri, sc)) => {
                linked.kb_id.push(Some(iri.to_owned()));
                linked.provider_id.push("seed-energy".to_owned());
                linked.canonical_name.push(surf.to_owned());
                linked.matched_alias.push(surf.to_owned());
                linked.score.push(sc);
                linked.nil_reason.push(None);
                linked.nil_cluster.push(None);
                linked.candidates.push(vec![CandidateLink {
                    kb_id: iri.to_owned(),
                    provider_id: "seed-energy".to_owned(),
                    canonical_name: surf.to_owned(),
                    matched_alias: surf.to_owned(),
                    score: sc,
                    prior_score: sc,
                    type_score: 1.0,
                    context_score: sc,
                    coherence_score: sc,
                }]);
            }
            None => {
                linked.kb_id.push(None);
                linked.provider_id.push(String::new());
                linked.canonical_name.push(String::new());
                linked.matched_alias.push(String::new());
                linked.score.push(0.0);
                linked.nil_reason.push(Some(NilReason::NoCandidates));
                linked.nil_cluster.push(Some(idx as u32));
                linked.candidates.push(Vec::new());
            }
        }
    }

    doc.add(
        &Key::DEFAULT,
        Entities { spans: ent_spans, tokens: ent_toks, kind: ent_kind, kinds, score: ent_score },
        Provenance::by("test:entities"),
    )
    .unwrap();
    doc.add(
        &Key::DEFAULT,
        linked,
        Provenance {
            annotator: "test:entity-linker",
            version: "1",
            config: 0,
            model: None,
            execution: None,
            reads: vec![Key::<Entities>::DEFAULT.id()],
            on: vec![Key::<Entities>::DEFAULT.id()],
        },
    )
    .unwrap();

    if !spec.relations.is_empty() {
        let mut rnames: Vec<&str> = spec.relations.iter().map(|&(_, r, _)| r).collect();
        rnames.sort_unstable();
        rnames.dedup();
        let rset = TagSet::new("relations", &rnames);
        let mut edge_list = Vec::new();
        for &(s_surf, rel_k, o_surf) in spec.relations {
            let s_ix = rows.iter().position(|r| r.3.eq_ignore_ascii_case(s_surf));
            let o_ix = rows.iter().position(|r| r.3.eq_ignore_ascii_case(o_surf));
            if let (Some(si), Some(oi)) = (s_ix, o_ix) {
                edge_list.push(Edge::new(Ix::new(si as u32), Ix::new(oi as u32), rset.tag(rel_k).unwrap(), 0.91));
            }
        }
        if !edge_list.is_empty() {
            doc.add(
                &Key::<Edges<Entities, Entities>>::DEFAULT,
                Edges::new(rset, edge_list),
                Provenance {
                    annotator: "test:relations",
                    version: "1",
                    config: 0,
                    model: None,
                    execution: None,
                    reads: vec![Key::<Entities>::DEFAULT.id()],
                    on: vec![Key::<Entities>::DEFAULT.id(), Key::<Entities>::DEFAULT.id()],
                },
            )
            .unwrap();
        }
    }
}
