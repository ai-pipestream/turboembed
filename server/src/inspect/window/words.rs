//! Token and syntactic-word fragment extraction for `InspectDocumentWindow`,
//! joining token-anchored [`PosTags`] or word-anchored [`WordPosTags`] over
//! [`Words`].

use std::any::TypeId;

use turbo_analysis::{Document, Ix, IxRange, Key, KeyId, Layer, Span};
use turbo_analysis_layers::{PosTags, Tokens, WordPosTags, Words};

use super::{ClippedFrag, bad, push_clipped_item, push_clipped_span};
use crate::api::Failure;

fn find_bound_word_pos(doc: &Document, words_key: KeyId) -> Option<&WordPosTags> {
    [Key::<WordPosTags>::named(words_key.name), Key::<WordPosTags>::DEFAULT]
        .into_iter()
        .find_map(|k| doc.get_key(&k).filter(|_| doc.made_on(k.id()).contains(&words_key)))
}

fn find_bound_words(doc: &Document, tok_key: KeyId) -> Option<(KeyId, &Words)> {
    [Key::<Words>::named(tok_key.name), Key::<Words>::DEFAULT]
        .into_iter()
        .find_map(|k| doc.get_key(&k).filter(|_| doc.made_on(k.id()).contains(&tok_key)).map(|w| (k.id(), w)))
}

fn format_split_token(
    words: &Words,
    range: IxRange<Words>,
    word_pos: Option<&WordPosTags>,
    view_text: &str,
    tokens: &Tokens,
) -> (String, f64) {
    let start = range.start.get();
    let end = range.end.get();
    let mut parts = Vec::with_capacity(end - start);
    let mut min_prob: Option<f64> = None;
    for w in start..end {
        let form = words.form(Ix::new(w as u32), view_text, tokens);
        match word_pos.filter(|p| w < p.tags.len()) {
            Some(p) => {
                let tag = p.tagset.label(p.tags[w]);
                parts.push(format!("{form}/{tag}"));
                if let Some(pr) = p.prob.as_ref().and_then(|pr| pr.get(w).copied()) {
                    min_prob = Some(min_prob.map_or(pr, |cur| cur.min(pr)));
                }
            }
            None => parts.push(form.to_owned()),
        }
    }
    (parts.join(" "), min_prob.unwrap_or(1.0))
}

pub(super) fn collect_tokens(
    doc: &Document,
    tokens: &Tokens,
    instance: &'static str,
    window: Span,
    clipped: &mut Vec<ClippedFrag>,
) -> Result<(), Failure> {
    let tok_key = Key::<Tokens>::named(instance).id();
    let pos = [Key::<PosTags>::named(instance), Key::<PosTags>::DEFAULT]
        .into_iter()
        .find_map(|k| doc.get_key(&k).filter(|_| doc.made_on(k.id()).contains(&tok_key)));
    let view_text = doc.text(tokens.spans.view());
    let word_ctx = if pos.is_none() {
        match find_bound_words(doc, tok_key) {
            Some((wkey, words)) => {
                words.check_against(view_text, tokens).map_err(bad)?;
                let wpos = find_bound_word_pos(doc, wkey);
                Some((words, wpos, words.by_token(tokens.spans.len())))
            }
            None => None,
        }
    } else {
        None
    };

    for i in 0..tokens.spans.len() {
        let (label, score) = if let Some(p) = pos.filter(|p| i < p.tags.len()) {
            let lbl = p.tagset.label(p.tags[i]).to_owned();
            let sc = p.prob.as_ref().and_then(|pr| pr.get(i).copied()).unwrap_or(1.0);
            (lbl, sc)
        } else if let Some((words, wpos, by_tok)) = &word_ctx {
            let r = by_tok[i];
            let count = r.end.get().saturating_sub(r.start.get());
            if count == 1 {
                let w = r.start.get();
                match wpos.filter(|p| w < p.tags.len()) {
                    Some(p) => (
                        p.tagset.label(p.tags[w]).to_owned(),
                        p.prob.as_ref().and_then(|pr| pr.get(w).copied()).unwrap_or(1.0),
                    ),
                    None => ("token".to_owned(), 1.0),
                }
            } else if count >= 2 {
                format_split_token(words, r, *wpos, view_text, tokens)
            } else {
                ("token".to_owned(), 1.0)
            }
        } else {
            ("token".to_owned(), 1.0)
        };
        push_clipped_item(clipped, &tokens.spans, i, window, (Tokens::ID, instance), label, score)?;
    }
    Ok(())
}

pub(super) fn collect_words(
    doc: &Document,
    words_key: KeyId,
    words: &Words,
    view: turbo_analysis::ViewId,
    window: Span,
    clipped: &mut Vec<ClippedFrag>,
) -> Result<(), Failure> {
    let tok_key = doc
        .made_on(words_key)
        .iter()
        .find(|k| k.ty == TypeId::of::<Tokens>())
        .copied()
        .unwrap_or_else(|| words.tokens_key.id());
    let tokens = doc
        .get_key(&Key::<Tokens>::named(tok_key.name))
        .ok_or_else(|| bad(format!("{words_key} has a missing token binding {tok_key}")))?;
    if tokens.spans.view() != view {
        return Ok(());
    }
    let view_text = doc.text(view);
    words.check_against(view_text, tokens).map_err(bad)?;
    let word_pos = find_bound_word_pos(doc, words_key);
    let instance = words_key.name;

    for w in 0..words.len() {
        let w_ix = Ix::new(w as u32);
        let span = words.subspan_of(w_ix).unwrap_or_else(|| words.token_span(w_ix, tokens));
        let form = words.form(w_ix, view_text, tokens);
        let same_slice = view_text.get(span.range()) == Some(form);
        let (label, score) = match word_pos.filter(|p| w < p.tags.len()) {
            Some(p) => {
                let tag = p.tagset.label(p.tags[w]);
                let sc = p.prob.as_ref().and_then(|pr| pr.get(w).copied()).unwrap_or(1.0);
                if same_slice { (tag.to_owned(), sc) } else { (format!("{form}/{tag}"), sc) }
            }
            None => {
                if same_slice {
                    ("word".to_owned(), 1.0)
                } else {
                    (form.to_owned(), 1.0)
                }
            }
        };
        let r = words.tokens[w];
        if let Some(sub) = words.subspan_of(w_ix) {
            push_clipped_span(clipped, sub, window, (Words::ID, instance), w as u32, label, score)?;
        } else if r.end.get() - r.start.get() == 1 {
            for frag in tokens.spans.fragments(r.start) {
                push_clipped_span(clipped, frag, window, (Words::ID, instance), w as u32, label.clone(), score)?;
            }
        } else {
            push_clipped_span(clipped, span, window, (Words::ID, instance), w as u32, label, score)?;
        }
    }
    Ok(())
}
