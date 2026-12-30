//! Entity linking, syntactic negation, and epistemic modality partitioning
//! for `SearchDocumentProjection` (`#2345`).

use std::any::TypeId;
use std::borrow::Cow;

use turbo_analysis::{Annotator, Document, Ix, IxRange, Key, Layer, Span, View, ViewId};
use turbo_analysis_layers::{
    COUNTRY_NAMES, Dependencies, Entities, EpistemicStatus, Modality, ModalityPolarity, ModalityTag, NATIONALITY_TYPE,
    TokenArcKind, Tokens, WordDependencies, Words,
};
use turbo_entity_linker::LinkedEntities;
use turbo_relation::ModalityAnnotator;

use super::{Failure, SearchProjCx};
use crate::proto::result::{SearchEntityPolarities, SearchLinkedEntity};
use crate::results::typed::{aligned_key, is_aligned_to};
use crate::results::wire_names;

pub(crate) fn token_arc_kind_str(k: TokenArcKind) -> &'static str {
    match k {
        TokenArcKind::Primary => "primary",
        TokenArcKind::DehyphenatedPart => "dehyphenated_part",
        TokenArcKind::CompoundPart => "compound_part",
        TokenArcKind::CompoundWhole => "compound_whole",
        TokenArcKind::LatticeAlternative => "lattice_alternative",
        TokenArcKind::AbbreviationShort => "abbreviation_short",
        TokenArcKind::AbbreviationLong => "abbreviation_long",
        TokenArcKind::Synonym => "synonym",
    }
}

fn find_view(doc: &Document, view_id: ViewId) -> Option<&View> {
    doc.layers()
        .filter(|k| k.ty == TypeId::of::<View>())
        .find_map(|k| doc.get_key(&Key::<View>::named(k.name)).filter(|v| v.id() == view_id))
}

/// Resolves token-level dependencies from kept `Dependencies<Tokens>`, or by
/// contracting kept `WordDependencies` (`Dependencies<Words>`) over kept
/// `Words`, dropping intra-token arcs.
fn resolve_token_dependencies<'a>(cx: &'a SearchProjCx<'_>) -> Option<Cow<'a, Dependencies>> {
    let tokens = cx.kept::<Tokens>()?;
    let tok_key = Key::<Tokens>::DEFAULT.id();
    if let Some(deps) = cx
        .kept::<Dependencies>()
        .filter(|d| d.head.len() == tokens.len() && is_aligned_to(cx.doc, Key::<Dependencies>::DEFAULT.id(), tok_key))
    {
        return Some(Cow::Borrowed(deps));
    }
    let words_key = Key::<Words>::DEFAULT.id();
    let wd_key = Key::<WordDependencies>::DEFAULT.id();
    let view_text = cx.doc.text(tokens.spans.view());
    let words = cx.kept::<Words>().filter(|w| {
        w.tokens_key.id() == tok_key
            && cx.doc.made_on(words_key).contains(&tok_key)
            && w.check_against(view_text, tokens).is_ok()
    })?;
    let word_deps =
        cx.kept::<WordDependencies>().filter(|d| d.len() == words.len() && is_aligned_to(cx.doc, wd_key, words_key))?;
    words.project_dependencies(tokens.len(), word_deps).ok().map(Cow::Owned)
}

/// The kept modality layer, or one made here from the kept tokens and
/// dependencies when none may leave; a cue is quoted from its view, so
/// only layers the disclosure lets leave are read.
fn resolve_modality_layer(cx: &SearchProjCx<'_>, deps: Option<&Dependencies>) -> Option<Modality> {
    if let Some(m) = cx.kept::<Modality>() {
        return Some(m.clone());
    }
    let tokens = cx.kept::<Tokens>()?;
    let view = find_view(cx.doc, tokens.spans.view())?;
    ModalityAnnotator::new().annotate((view, tokens, deps)).ok().map(|(m,)| m)
}

fn base_rel(deps: &Dependencies, tok: usize) -> &str {
    let raw = deps.relations.label(deps.relation[tok]);
    raw.split(':').next().unwrap_or(raw)
}

fn token_under(deps: &Dependencies, mut tok: usize, ancestor: usize) -> bool {
    let limit = deps.head.len();
    for _ in 0..=limit {
        if tok == ancestor {
            return true;
        }
        match deps.head.get(tok).copied().flatten() {
            Some(h) => tok = h.get(),
            None => return false,
        }
    }
    false
}

/// Refines clausal determiner negation (`"Acme Corp found no evidence of fraud"`):
/// when a `det` cue (`"no"`, `"neither"`) modifies a non-subject dependent
/// nominal `H`, only entities governed inside `H`'s dependency subtree inherit
/// `Negated`, leaving sibling arguments (such as `nsubj` `"Acme Corp"`) affirmed.
fn nominal_det_excludes_entity(
    cx: &SearchProjCx<'_>,
    deps: Option<&Dependencies>,
    modality_view: ViewId,
    cue_span: Span,
    ent_tokens: IxRange<Tokens>,
) -> bool {
    let (Some(tokens), Some(deps)) = (cx.kept::<Tokens>(), deps) else {
        return false;
    };
    if tokens.spans.view() != modality_view || deps.head.len() != tokens.len() {
        return false;
    }
    let Some(cue_tok) = (0..tokens.len()).find(|&t| tokens.spans.get(Ix::new(t as u32)).start == cue_span.start) else {
        return false;
    };
    if base_rel(deps, cue_tok) != "det" {
        return false;
    }
    let Some(head_ix) = deps.head[cue_tok] else {
        return false;
    };
    let head_tok = head_ix.get();
    // Root nominals ("No evidence of fraud.") and negated subjects ("No auditor
    // found fraud.") scope over the entire clause.
    if deps.head[head_tok].is_none() || matches!(base_rel(deps, head_tok), "nsubj" | "csubj") {
        return false;
    }
    let start = ent_tokens.start.get();
    let end = ent_tokens.end.get().min(tokens.len());
    if start >= end {
        return false;
    }
    !(start..end).any(|t| token_under(deps, t, head_tok))
}

fn classify_entity_modality(
    cx: &SearchProjCx<'_>,
    modality: Option<&Modality>,
    deps: Option<&Dependencies>,
    ent_view: ViewId,
    ent_span: Span,
    ent_tokens: IxRange<Tokens>,
) -> (&'static str, &'static str, Option<String>) {
    let Some(m) = modality else {
        return ("affirmed", "asserted", None);
    };
    let doc = cx.doc;
    let m_view = m.spans.view();
    let mapped = if ent_view == m_view {
        ent_span
    } else {
        match doc.map_span(ent_view, m_view, ent_span) {
            Ok(sp) if !sp.is_empty() => sp,
            _ => return ("affirmed", "asserted", None),
        }
    };
    let ModalityTag { mut polarity, epistemic, cue, .. } = m.tag_for_span(mapped).unwrap_or_default();
    let mut resolved_cue = cue;
    if polarity == ModalityPolarity::Negated
        && let Some(c_span) = cue
        && nominal_det_excludes_entity(cx, deps, m_view, c_span, ent_tokens)
    {
        polarity = ModalityPolarity::Affirmed;
        resolved_cue = None;
    }
    let cue_str = resolved_cue.and_then(|sp| doc.text(m_view).get(sp.range()).map(ToOwned::to_owned));
    let bucket = if polarity == ModalityPolarity::Negated {
        "negated"
    } else if matches!(epistemic, EpistemicStatus::Hedged | EpistemicStatus::Reported | EpistemicStatus::Conditional) {
        "uncertain"
    } else {
        "affirmed"
    };
    (bucket, wire_names::epistemic(epistemic), cue_str)
}

pub(crate) fn project_entities(cx: &SearchProjCx<'_>) -> Result<SearchEntityPolarities, Failure> {
    let deps = resolve_token_dependencies(cx);
    let modality = resolve_modality_layer(cx, deps.as_deref());
    let mut affirmed = Vec::new();
    let mut negated = Vec::new();
    let mut uncertain = Vec::new();

    for key in cx.doc.layers().filter(|k| k.ty == TypeId::of::<Entities>()) {
        let Some(ents) = cx.kept_key(&Key::<Entities>::named(key.name)) else { continue };
        // The disclosure judges the entities with their joined names; a
        // name table is read only when it may leave on its own too.
        let linked =
            aligned_key::<LinkedEntities>(cx.doc, key).and_then(|k| cx.kept_key(&Key::<LinkedEntities>::named(k.name)));
        let view = ents.spans.view();
        let view_text = cx.doc.text(view);
        // An index has the names that are read as places, not those that the
        // place-name step doubts, which the document keeps with their score.
        let least = turbo_analysis_layers::least_entity_score(cx.doc, key);
        // The merged entities have no nationality word (`Australian`), so an
        // index has none either where the country step runs alone.
        let countries = cx.doc.provenance(key).is_some_and(|p| p.annotator == COUNTRY_NAMES);
        let is_people = |i: usize| countries && ents.kinds.label(ents.kind[i]) == NATIONALITY_TYPE;
        for i in (0..ents.len()).filter(|&i| !ents.is_below(i, least) && !is_people(i)) {
            let ix = Ix::new(i as u32);
            let span = ents.spans.get(ix);
            let (span_start, span_end) = cx.map_to_wire(view, span)?;
            let surface = view_text.get(span.range()).unwrap_or_default();
            let (kb_id, provider_id, canonical_name, matched_alias, score) = match linked {
                Some(le) if i < le.len() => {
                    let row = le.get(ix);
                    let canon = if row.canonical_name.is_empty() { surface } else { row.canonical_name };
                    let alias = if row.matched_alias.is_empty() { surface } else { row.matched_alias };
                    let sc = if row.score > 0.0 { row.score } else { ents.score[i] };
                    (
                        row.kb_id.map(ToOwned::to_owned),
                        row.provider_id.to_owned(),
                        canon.to_owned(),
                        alias.to_owned(),
                        sc,
                    )
                }
                _ => (None, String::new(), surface.to_owned(), surface.to_owned(), ents.score[i]),
            };
            let (polarity, epistemic, cue) =
                classify_entity_modality(cx, modality.as_ref(), deps.as_deref(), view, span, ents.tokens[i]);
            let item = SearchLinkedEntity {
                entity_index: i as u32,
                span_start,
                span_end,
                entity_kind: ents.kinds.label(ents.kind[i]).to_owned(),
                kb_id,
                provider_id,
                canonical_name,
                matched_alias,
                score,
                polarity: polarity.to_owned(),
                epistemic: epistemic.to_owned(),
                cue,
            };
            match polarity {
                "negated" => negated.push(item),
                "uncertain" => uncertain.push(item),
                _ => affirmed.push(item),
            }
        }
    }

    Ok(SearchEntityPolarities { affirmed, negated, uncertain })
}
