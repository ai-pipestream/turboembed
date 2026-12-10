//! The lexical token rows of a search projection (`#2340`, `#2345`): the
//! arcs of every kept token graph, or the default tokens with their stems
//! or lemmas when the document holds no graph.

use std::any::TypeId;

use turbo_analysis::{Ix, Key, Layer};
use turbo_analysis_layers::{Lemmas, Stems, TokenGraph, Tokens};

use super::entities::token_arc_kind_str;
use super::{Failure, SearchProjCx};
use crate::proto::result::{SearchLexicalToken, SearchSentenceRow};

fn find_sentence_index(sentences: &[SearchSentenceRow], span_start: u32) -> Option<u32> {
    if sentences.is_empty() {
        return None;
    }
    let idx = sentences.partition_point(|s| s.span_end <= span_start);
    sentences.get(idx).filter(|s| span_start >= s.span_start && span_start < s.span_end).map(|s| s.index)
}

pub(super) fn project_lexical_tokens(
    cx: &SearchProjCx<'_>,
    sentences: &[SearchSentenceRow],
) -> Result<Vec<SearchLexicalToken>, Failure> {
    let mut out = Vec::new();
    let mut had_graph = false;
    for k in cx.doc.layers().filter(|k| k.ty == TypeId::of::<TokenGraph>()) {
        let Some(tg) = cx.kept_key(&Key::<TokenGraph>::named(k.name)) else { continue };
        had_graph = true;
        let view = tg.spans.view();
        for (_, arc) in tg.iter() {
            if arc.term.is_empty() {
                continue;
            }
            let (span_start, span_end) = cx.map_to_wire(view, arc.span)?;
            out.push(SearchLexicalToken {
                instance: k.name.to_owned(),
                term: arc.term.to_owned(),
                pos: arc.position,
                pos_len: arc.position_length,
                span_start,
                span_end,
                sentence_index: find_sentence_index(sentences, span_start),
                kind: token_arc_kind_str(arc.kind).to_owned(),
            });
        }
    }
    if had_graph {
        return Ok(out);
    }
    if let Some(tokens) = cx.kept::<Tokens>() {
        let stems = cx.kept::<Stems>();
        let lemmas = cx.kept::<Lemmas>();
        let view = tokens.spans.view();
        let view_text = cx.doc.text(view);
        for i in 0..tokens.len() {
            let span = tokens.spans.get(Ix::new(i as u32));
            let term = if let Some(s) = stems.filter(|s| i < s.len()) {
                s.stem.get(i)
            } else if let Some(l) = lemmas.filter(|l| i < l.len()) {
                l.lemma.get(i)
            } else {
                view_text.get(span.range()).unwrap_or_default()
            };
            if term.is_empty() {
                continue;
            }
            let (span_start, span_end) = cx.map_to_wire(view, span)?;
            let sent_idx = tokens
                .sentence
                .as_ref()
                .and_then(|s| s.get(i).map(|ix| ix.get() as u32))
                .or_else(|| find_sentence_index(sentences, span_start));
            out.push(SearchLexicalToken {
                instance: String::new(),
                term: term.to_owned(),
                pos: i as u32,
                pos_len: 1,
                span_start,
                span_end,
                sentence_index: sent_idx,
                kind: "primary".to_owned(),
            });
        }
    }
    Ok(out)
}
