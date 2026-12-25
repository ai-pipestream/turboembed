//! Coreference, abbreviation, document metadata, and span lookup helpers for
//! the hold-out evaluation corpus builder.

use std::collections::BTreeMap;

use turbo_analysis::{Document, Edge, Edges, Groups, Ix, IxRange, Key, Provenance, Span, Tag, TagSet, ViewId};
use turbo_analysis_layers::{
    AbbreviationForm, Abbreviations, Categories, Date, DocumentDate, Language, Sentences, Strs, Tokens,
    abbreviation_links,
};
use turbo_coref::{MentionKind, Mentions};

use crate::fixture::CorpusDocSpec;

pub(super) fn add_abbreviations_and_coref(doc: &mut Document, spec: &CorpusDocSpec, tok_spans: &[Span]) {
    if !spec.abbreviations.is_empty() {
        let mut abbr = Abbreviations::new(ViewId::SOURCE);
        let mut raw_items: Vec<(Span, AbbreviationForm, usize)> = Vec::new();
        for (pair_idx, &(long_s, short_s)) in spec.abbreviations.iter().enumerate() {
            if let (Some(l_pos), Some(s_pos)) = (find_ci(spec.text, long_s), find_ci(spec.text, short_s)) {
                raw_items.push((
                    Span::new(l_pos as u32, (l_pos + long_s.len()) as u32),
                    AbbreviationForm::Long,
                    pair_idx,
                ));
                raw_items.push((
                    Span::new(s_pos as u32, (s_pos + short_s.len()) as u32),
                    AbbreviationForm::Short,
                    pair_idx,
                ));
            }
        }
        raw_items.sort_by_key(|x| (x.0.start, x.0.end));
        type AbbrPair = (Option<Ix<Abbreviations>>, Option<Ix<Abbreviations>>);
        let mut ixs_by_pair: BTreeMap<usize, AbbrPair> = BTreeMap::new();
        for (sp, form, p_idx) in raw_items {
            let ix = abbr.push(sp, form);
            let entry = ixs_by_pair.entry(p_idx).or_insert((None, None));
            if form == AbbreviationForm::Long {
                entry.0 = Some(ix);
            } else {
                entry.1 = Some(ix);
            }
        }
        let kinds = abbreviation_links();
        let mut edges = Vec::new();
        for (_, (long_opt, short_opt)) in ixs_by_pair {
            if let (Some(l_ix), Some(s_ix)) = (long_opt, short_opt) {
                edges.push(Edge::new(s_ix, l_ix, Tag(0), 1.0));
            }
        }
        doc.add(&Key::DEFAULT, abbr, Provenance::by("test:abbreviations")).unwrap();
        doc.add(
            &Key::<Edges<Abbreviations, Abbreviations>>::DEFAULT,
            Edges::new(kinds, edges),
            Provenance {
                annotator: "test:abbrev-links",
                version: "1",
                config: 0,
                model: None,
                execution: None,
                reads: vec![Key::<Abbreviations>::DEFAULT.id()],
                on: vec![Key::<Abbreviations>::DEFAULT.id(), Key::<Abbreviations>::DEFAULT.id()],
            },
        )
        .unwrap();
    }

    if !spec.coref_pairs.is_empty() {
        let mut mentions = Mentions::new(ViewId::SOURCE);
        let mut chains: Vec<Vec<Ix<Mentions>>> = Vec::new();
        let mut m_items: Vec<(Span, IxRange<Tokens>, Ix<Tokens>, usize)> = Vec::new();
        for (c_idx, &(a_s, b_s)) in spec.coref_pairs.iter().enumerate() {
            if let (Some((a_lo, a_hi)), Some((b_lo, b_hi))) =
                (find_token_range(spec.text, tok_spans, a_s), find_token_range(spec.text, tok_spans, b_s))
            {
                m_items.push((
                    Span::new(tok_spans[a_lo].start, tok_spans[a_hi - 1].end),
                    IxRange::new(a_lo as u32, a_hi as u32),
                    Ix::new((a_hi - 1) as u32),
                    c_idx,
                ));
                m_items.push((
                    Span::new(tok_spans[b_lo].start, tok_spans[b_hi - 1].end),
                    IxRange::new(b_lo as u32, b_hi as u32),
                    Ix::new((b_hi - 1) as u32),
                    c_idx,
                ));
            }
        }
        m_items.sort_by_key(|x| (x.0.start, x.0.end));
        chains.resize(spec.coref_pairs.len(), Vec::new());
        for (sp, tr, head_tok, c_idx) in m_items {
            let ix = mentions.push(sp, Ix::new(0), tr, head_tok, MentionKind::Nominal);
            chains[c_idx].push(ix);
        }
        let non_empty: Vec<Vec<Ix<Mentions>>> = chains.into_iter().filter(|c| c.len() >= 2).collect();
        if !non_empty.is_empty() {
            doc.add(
                &Key::DEFAULT,
                mentions,
                Provenance {
                    annotator: "test:mentions",
                    version: "1",
                    config: 0,
                    model: None,
                    execution: None,
                    reads: vec![Key::<Sentences>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id()],
                    on: vec![Key::<Tokens>::DEFAULT.id(), Key::<Sentences>::DEFAULT.id()],
                },
            )
            .unwrap();
            doc.add(
                &Key::<Groups<Mentions>>::DEFAULT,
                Groups::new(non_empty),
                Provenance {
                    annotator: "test:coref",
                    version: "1",
                    config: 0,
                    model: None,
                    execution: None,
                    reads: vec![Key::<Mentions>::DEFAULT.id()],
                    on: vec![Key::<Mentions>::DEFAULT.id()],
                },
            )
            .unwrap();
        }
    }
}

pub(super) fn add_doc_metadata(doc: &mut Document, spec: &CorpusDocSpec) {
    let mut code = Strs::default();
    code.push("eng");
    let lang = Language { code, score: vec![0.99] };
    doc.add(&Key::DEFAULT, lang, Provenance::by("test:langdetect")).unwrap();

    let cat_tags = TagSet::new("domain", &[spec.category]);
    let cats = Categories::document(cat_tags, Tag(0), &[0.95]);
    doc.add(&Key::DEFAULT, cats, Provenance::by("test:doccat")).unwrap();

    let d = Date::parse(spec.date_iso).unwrap();
    doc.add(&Key::DEFAULT, DocumentDate { date: Some(d), mention: None }, Provenance::by("test:doc-date")).unwrap();
}

pub(super) fn tokenize_words_and_punct(text: &str) -> Vec<Span> {
    let mut out = Vec::new();
    let mut word_start: Option<usize> = None;
    for (i, ch) in text.char_indices() {
        if ch.is_alphanumeric() || (ch == '-' && word_start.is_some()) {
            word_start.get_or_insert(i);
        } else {
            if let Some(s) = word_start.take() {
                out.push(Span::new(s as u32, i as u32));
            }
            if !ch.is_whitespace() {
                out.push(Span::new(i as u32, (i + ch.len_utf8()) as u32));
            }
        }
    }
    if let Some(s) = word_start {
        out.push(Span::new(s as u32, text.len() as u32));
    }
    out
}

pub(super) fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    let h_low = haystack.to_ascii_lowercase();
    let n_low = needle.to_ascii_lowercase();
    h_low.find(&n_low)
}

pub(super) fn find_token_range(text: &str, tok_spans: &[Span], needle: &str) -> Option<(usize, usize)> {
    let start = find_ci(text, needle)? as u32;
    let end = start + needle.len() as u32;
    let lo = tok_spans.iter().position(|t| t.end > start && t.start < end)?;
    let hi = tok_spans.iter().rposition(|t| t.end > start && t.start < end)? + 1;
    Some((lo, hi))
}
