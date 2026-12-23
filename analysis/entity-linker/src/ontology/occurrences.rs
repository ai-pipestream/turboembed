//! Extraction of document input occurrences (`Entities`, `Keywords`, and noun
//! chunks from `PhraseChunks` or POS/dependency layers) for [`super::ConceptTagger`].

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::OnceLock;

use turbo_analysis::{Annotator, Document, Error, Ix, Key, KeyId, Layer, Span, Spans, View, ViewId};
use turbo_analysis_layers::{
    ConceptInputSource, Dependencies, Entities, PhraseChunks, Phrases, PosTags, Sentences, Tokens, WordDependencies,
    WordPosTags, Words,
};
use turbo_keywords::Keywords;
use turbo_phrase_chunker::{ChunkKind, DependencyChunker, PatternChunker, derive};

use crate::similarity::extract_context_terms;

/// Chooses which document occurrence families [`super::ConceptTagger`] links.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ConceptInputSelection {
    /// Link occurrences from `turbo:entities` ([`Entities`]).
    pub entities: bool,
    /// Link occurrences from `turbo:keywords` ([`Keywords`]).
    pub keywords: bool,
    /// Link noun-chunk (`NP`) occurrences from `turbo:phrase-chunks` (or derived from POS/parse).
    pub noun_chunks: bool,
}

impl ConceptInputSelection {
    /// Selects entity occurrences only.
    pub const fn entities_only() -> Self {
        Self { entities: true, keywords: false, noun_chunks: false }
    }

    /// Selects keyphrase (`turbo:keywords`) occurrences only.
    pub const fn keywords_only() -> Self {
        Self { entities: false, keywords: true, noun_chunks: false }
    }

    /// Selects noun-chunk (`NP`) occurrences only.
    pub const fn noun_chunks_only() -> Self {
        Self { entities: false, keywords: false, noun_chunks: true }
    }

    /// Selects all three occurrence families (`entities`, `keywords`, and `noun_chunks`).
    pub const fn all() -> Self {
        Self { entities: true, keywords: true, noun_chunks: true }
    }

    /// Returns `true` if no input source is selected.
    pub const fn is_empty(self) -> bool {
        !self.entities && !self.keywords && !self.noun_chunks
    }

    pub(super) const fn bits(self) -> u8 {
        (self.entities as u8) | ((self.keywords as u8) << 1) | ((self.noun_chunks as u8) << 2)
    }
}

pub(super) struct ExtractedOccurrence<'a> {
    pub(super) fragments: Vec<Span>,
    pub(super) envelope: Span,
    pub(super) surface: Cow<'a, str>,
    pub(super) source: ConceptInputSource,
    pub(super) ner_kind: &'a str,
    pub(super) entity_index: Option<usize>,
}

fn combined_np_chunker() -> &'static PatternChunker {
    static CHUNKER: OnceLock<PatternChunker> = OnceLock::new();
    CHUNKER.get_or_init(|| {
        PatternChunker::from_patterns([(
            "NP",
            "<DET|PDT|DT|PRP$|WDT|WP$>?<NUM|CD>*<ADV|ADJ|RB.*|JJ.*>*<NOUN|PROPN|PRON|NN.*|PRP|WP>+",
        )])
        .expect("valid built-in UD and Penn NP chunk pattern")
    })
}

fn check_view_span(annotator: &'static str, text: &str, view: ViewId, sp: Span) -> Result<(), Error> {
    let s = sp.start as usize;
    let e = sp.end as usize;
    if s > e || e > text.len() || !text.is_char_boundary(s) || !text.is_char_boundary(e) {
        return Err(Error::Annotator {
            annotator,
            detail: format!("span {}..{} is outside UTF-8 boundaries of view {} (len {})", s, e, view.0, text.len()),
        });
    }
    Ok(())
}

fn surface_of_fragments<'a>(
    annotator: &'static str,
    text: &'a str,
    view: ViewId,
    frags: &[Span],
) -> Result<Cow<'a, str>, Error> {
    for &f in frags {
        check_view_span(annotator, text, view, f)?;
    }
    if let [one] = frags {
        return Ok(Cow::Borrowed(&text[one.range()]));
    }
    let mut joined = String::new();
    for f in frags {
        let part = text[f.range()].trim();
        if !part.is_empty() {
            if !joined.is_empty() {
                joined.push(' ');
            }
            joined.push_str(part);
        }
    }
    Ok(Cow::Owned(joined))
}

fn map_spans_to_view<L>(
    annotator: &'static str,
    doc: &Document,
    spans: &Spans<L>,
    ix: Ix<L>,
    target_view: ViewId,
) -> Result<Vec<Span>, Error> {
    let src_view = spans.view();
    if src_view == target_view {
        return Ok(spans.fragments(ix).collect());
    }
    let mut out = Vec::new();
    for frag in spans.fragments(ix) {
        let mapped = doc.map_span(src_view, target_view, frag).map_err(|e| Error::Annotator {
            annotator,
            detail: format!("failed to map span from view {} to {}: {e}", src_view.0, target_view.0),
        })?;
        out.push(mapped);
    }
    Ok(out)
}

fn push_read(reads: &mut Vec<KeyId>, key: KeyId) {
    if !reads.contains(&key) {
        reads.push(key);
    }
}

pub(super) fn collect_occurrences<'a>(
    annotator: &'static str,
    doc: &'a Document,
    view: &'a View,
    inputs: ConceptInputSelection,
) -> Result<(Vec<ExtractedOccurrence<'a>>, Vec<KeyId>), Error> {
    let mut out = Vec::new();
    let mut reads = vec![Key::<View>::DEFAULT.id()];
    let text = view.text();
    let vid = view.id();

    if inputs.entities
        && let Some(entities) = doc.get_key(&Key::<Entities>::DEFAULT)
    {
        entities.check().map_err(|detail| Error::Annotator { annotator, detail })?;
        push_read(&mut reads, Key::<Entities>::DEFAULT.id());
        for i in 0..entities.len() {
            let ix = Ix::<Entities>::new(i as u32);
            let frags = map_spans_to_view(annotator, doc, &entities.spans, ix, vid)?;
            let Some(&first) = frags.first() else { continue };
            let last = *frags.last().unwrap_or(&first);
            let surface = surface_of_fragments(annotator, text, vid, &frags)?;
            if surface.trim().is_empty() {
                continue;
            }
            out.push(ExtractedOccurrence {
                envelope: Span::new(first.start, last.end),
                fragments: frags,
                surface,
                source: ConceptInputSource::Entity,
                ner_kind: entities.kinds.label(entities.kind[i]),
                entity_index: Some(i),
            });
        }
    }

    if inputs.keywords
        && let Some(keywords) = doc.get_key(&Key::<Keywords>::DEFAULT)
    {
        keywords.check().map_err(|detail| Error::Annotator { annotator, detail })?;
        push_read(&mut reads, Key::<Keywords>::DEFAULT.id());
        for i in 0..keywords.len() {
            let ix = Ix::<Keywords>::new(i as u32);
            let frags = map_spans_to_view(annotator, doc, &keywords.spans, ix, vid)?;
            let Some(&first) = frags.first() else { continue };
            let last = *frags.last().unwrap_or(&first);
            let surface = surface_of_fragments(annotator, text, vid, &frags)?;
            if surface.trim().is_empty() {
                continue;
            }
            out.push(ExtractedOccurrence {
                envelope: Span::new(first.start, last.end),
                fragments: frags,
                surface,
                source: ConceptInputSource::Keyword,
                ner_kind: "CONCEPT",
                entity_index: None,
            });
        }
    }

    if inputs.noun_chunks {
        collect_noun_chunks(annotator, doc, view, &mut out, &mut reads)?;
    }

    Ok((out, reads))
}

fn push_np_span<'a>(
    annotator: &'static str,
    text: &'a str,
    vid: ViewId,
    frags: Vec<Span>,
    out: &mut Vec<ExtractedOccurrence<'a>>,
) -> Result<(), Error> {
    let Some(&first) = frags.first() else { return Ok(()) };
    let last = *frags.last().unwrap_or(&first);
    let surface = surface_of_fragments(annotator, text, vid, &frags)?;
    if !surface.trim().is_empty() {
        out.push(ExtractedOccurrence {
            envelope: Span::new(first.start, last.end),
            fragments: frags,
            surface,
            source: ConceptInputSource::NounChunk,
            ner_kind: "CONCEPT",
            entity_index: None,
        });
    }
    Ok(())
}

fn collect_noun_chunks<'a>(
    annotator: &'static str,
    doc: &'a Document,
    view: &'a View,
    out: &mut Vec<ExtractedOccurrence<'a>>,
    reads: &mut Vec<KeyId>,
) -> Result<(), Error> {
    let text = view.text();
    let vid = view.id();

    if let Some(chunks) = doc.get_key(&Key::<PhraseChunks>::DEFAULT) {
        chunks.check().map_err(|detail| Error::Annotator { annotator, detail })?;
        push_read(reads, Key::<PhraseChunks>::DEFAULT.id());
        for i in 0..chunks.len() {
            if chunks.kinds.label(chunks.kind[i]) != "NP" {
                continue;
            }
            let ix = Ix::<PhraseChunks>::new(i as u32);
            let frags = map_spans_to_view(annotator, doc, &chunks.spans, ix, vid)?;
            push_np_span(annotator, text, vid, frags, out)?;
        }
        return Ok(());
    }

    if let Some(phrases) = doc.get_key(&Key::<Phrases>::DEFAULT) {
        phrases.check().map_err(|detail| Error::Annotator { annotator, detail })?;
        push_read(reads, Key::<Phrases>::DEFAULT.id());
        for i in 0..phrases.len() {
            if phrases.kinds.label(phrases.kind[i]) != "NP" {
                continue;
            }
            let ix = Ix::<Phrases>::new(i as u32);
            let frags = map_spans_to_view(annotator, doc, &phrases.spans, ix, vid)?;
            push_np_span(annotator, text, vid, frags, out)?;
        }
        return Ok(());
    }

    if let (Some(tokens), Some(pos)) = (doc.get_key(&Key::<Tokens>::DEFAULT), doc.get_key(&Key::<PosTags>::DEFAULT))
        && tokens.spans.view() == vid
    {
        push_read(reads, Key::<Tokens>::DEFAULT.id());
        push_read(reads, Key::<PosTags>::DEFAULT.id());
        let derived = if let Some(deps) = doc.get_key(&Key::<Dependencies<Tokens>>::DEFAULT) {
            push_read(reads, Key::<Dependencies<Tokens>>::DEFAULT.id());
            let (pc,) = DependencyChunker::default().annotate((view, tokens, pos, deps))?;
            pc
        } else {
            let (pc,) = combined_np_chunker().annotate((view, tokens, pos))?;
            pc
        };
        for i in 0..derived.len() {
            if derived.kinds.label(derived.kind[i]) == "NP" {
                let sp = derived.spans.get(Ix::new(i as u32));
                push_np_span(annotator, text, vid, vec![sp], out)?;
            }
        }
        return Ok(());
    }

    if let (Some(tokens), Some(words), Some(wpos), Some(wdeps)) = (
        doc.get_key(&Key::<Tokens>::DEFAULT),
        doc.get_key(&Key::<Words>::DEFAULT),
        doc.get_key(&Key::<WordPosTags>::DEFAULT),
        doc.get_key(&Key::<WordDependencies>::DEFAULT),
    ) && tokens.spans.view() == vid
        && words.len() == wpos.len()
        && words.len() == wdeps.len()
    {
        push_read(reads, Key::<Tokens>::DEFAULT.id());
        push_read(reads, Key::<Words>::DEFAULT.id());
        push_read(reads, Key::<WordPosTags>::DEFAULT.id());
        push_read(reads, Key::<WordDependencies>::DEFAULT.id());
        let n = words.len();
        let forms: Vec<&str> = (0..n).map(|i| words.form(Ix::new(i as u32), text, tokens)).collect();
        let tags: Vec<&str> = wpos.tags.iter().map(|&t| wpos.tagset.label(t)).collect();
        let heads: Vec<Option<usize>> = wdeps.head.iter().map(|h| h.map(|ix| ix.get())).collect();
        let rels: Vec<&str> = wdeps.relation.iter().map(|&r| wdeps.relations.label(r)).collect();
        for c in derive(&tags, &heads, &rels, &forms) {
            if c.kind != ChunkKind::Noun {
                continue;
            }
            let start_sp = words.token_span(Ix::new(c.start as u32), tokens);
            let end_sp = words.token_span(Ix::new((c.end - 1) as u32), tokens);
            if start_sp.start < end_sp.end {
                push_np_span(annotator, text, vid, vec![Span::new(start_sp.start, end_sp.end)], out)?;
            }
        }
    }
    Ok(())
}

pub(super) fn build_occurrence_contexts(
    text: &str,
    occurrences: &[ExtractedOccurrence<'_>],
    sentences: Option<&Sentences>,
    tokens: Option<&Tokens>,
    window_tokens: usize,
) -> (Vec<HashSet<String>>, Vec<HashSet<String>>) {
    let n = occurrences.len();
    let mut local_sets = Vec::with_capacity(n);
    let mut doc_sets = Vec::with_capacity(n);
    let all_doc_terms = extract_context_terms(text);

    for occ in occurrences {
        let occ_terms: HashSet<String> =
            occ.fragments.iter().flat_map(|f| extract_context_terms(text.get(f.range()).unwrap_or_default())).collect();

        let local_slice = if let Some(sents) = sentences
            && let Some((_, s_span)) =
                sents.spans.iter().find(|(_, s)| s.start <= occ.envelope.start && occ.envelope.end <= s.end)
        {
            text.get(s_span.range()).unwrap_or(text)
        } else if let Some(toks) = tokens
            && !toks.is_empty()
        {
            let (starts, ends) = toks.spans.columns();
            let first_tok = ends.partition_point(|&e| e <= occ.envelope.start).min(toks.len() - 1);
            let last_tok = starts.partition_point(|&s| s < occ.envelope.end).max(first_tok + 1).min(toks.len());
            let lo_tok = first_tok.saturating_sub(window_tokens);
            let hi_tok = last_tok.saturating_add(window_tokens).clamp(1, toks.len());
            let lo = (starts[lo_tok] as usize).min(text.len());
            let hi = (ends[hi_tok - 1] as usize).clamp(lo, text.len());
            text.get(lo..hi).unwrap_or(text)
        } else {
            text
        };

        let local_set: HashSet<String> =
            extract_context_terms(local_slice).into_iter().filter(|t| !occ_terms.contains(t)).collect();
        let doc_set: HashSet<String> = all_doc_terms.iter().filter(|t| !occ_terms.contains(*t)).cloned().collect();
        local_sets.push(local_set);
        doc_sets.push(doc_set);
    }
    (local_sets, doc_sets)
}
