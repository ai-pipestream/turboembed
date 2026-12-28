//! Extraction of document input occurrences (`Entities`, `Keywords`, and noun
//! chunks from `PhraseChunks` or POS/dependency layers) for [`super::ConceptTagger`].

use std::borrow::Cow;
use std::sync::OnceLock;

use turbo_analysis::{Annotator, Document, Error, Ix, Key, KeyId, Layer, Span, Spans, View, ViewId};
use turbo_analysis_layers::{
    ConceptInputSource, Dependencies, Entities, PhraseChunks, Phrases, PosTags, Sentences, Tokens, WordDependencies,
    WordPosTags, Words,
};
use turbo_keywords::Keywords;
use turbo_phrase_chunker::{ChunkKind, DependencyChunker, PatternChunker, TokenTag, derive};

use crate::context::MentionContexts;

/// Whether the default `layer` indexes the default instance of `L`: by each
/// key it names (`named`), and by what the document recorded when the layer
/// was added. A step that read another instance (`turbo:tokens@gold`) writes
/// indices into that one, under a default key as well, and they are no
/// indices into the default instance.
pub(crate) fn indexes_default<L: Layer>(doc: &Document, layer: KeyId, named: &[KeyId]) -> bool {
    let target = Key::<L>::DEFAULT.id();
    named.iter().all(|&key| key == target) && doc.made_on(layer).contains(&target)
}

/// The default `L`, when it has one row for each of the `len` items of the
/// default `A`. A layer without keys of its own (tags, lemmas, a parse) can
/// have as many rows as the default tokens and still be over other ones.
pub(crate) fn aligned_to_default<A: Layer, L: Layer>(doc: &Document, len: usize) -> Option<&L> {
    let key = Key::<L>::DEFAULT;
    doc.get_key(&key).filter(|layer| layer.len() == len && indexes_default::<A>(doc, key.id(), &[]))
}

/// Whether the default words are the words of `tokens`, the default
/// tokenization. A document can hold a second tokenization under another
/// name with the default words on it.
pub(crate) fn words_of_default_tokens(doc: &Document, words: &Words, tokens: &Tokens, text: &str) -> bool {
    indexes_default::<Tokens>(doc, Key::<Words>::DEFAULT.id(), &[words.tokens_key.id()])
        && words.check_against(text, tokens).is_ok()
}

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

pub(crate) struct ExtractedOccurrence<'a> {
    pub(crate) fragments: Vec<Span>,
    pub(crate) envelope: Span,
    pub(crate) surface: Cow<'a, str>,
    pub(crate) source: ConceptInputSource,
    pub(crate) ner_kind: &'a str,
    pub(crate) entity_index: Option<usize>,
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

fn view_text<'a>(annotator: &'static str, doc: &'a Document, view: ViewId) -> Result<&'a str, Error> {
    if (view.0 as usize) >= doc.view_count() {
        return Err(Error::Annotator {
            annotator,
            detail: format!("unknown view {} (document has {} views)", view.0, doc.view_count()),
        });
    }
    Ok(doc.text(view))
}

fn map_and_coalesce_spans(
    annotator: &'static str,
    doc: &Document,
    src_view: ViewId,
    native_frags: &[Span],
    target_view: &View,
) -> Result<Vec<Span>, Error> {
    let target_id = target_view.id();
    let target_text = target_view.text();
    let mut mapped_spans = Vec::with_capacity(native_frags.len());
    for &frag in native_frags {
        let mapped = if src_view == target_id {
            frag
        } else {
            doc.map_span(src_view, target_id, frag).map_err(|e| Error::Annotator {
                annotator,
                detail: format!("failed to map span from view {} to {}: {e}", src_view.0, target_id.0),
            })?
        };
        if mapped.is_empty() {
            continue;
        }
        check_view_span(annotator, target_text, target_id, mapped)?;
        mapped_spans.push(mapped);
    }
    mapped_spans.sort_by_key(|s| (s.start, s.end));
    let mut coalesced: Vec<Span> = Vec::with_capacity(mapped_spans.len());
    for mapped in mapped_spans {
        if let Some(last) = coalesced.last_mut()
            && last.end >= mapped.start
        {
            last.end = last.end.max(mapped.end);
        } else {
            coalesced.push(mapped);
        }
    }
    Ok(coalesced)
}

type ProjectedSpans<'a> = (Vec<Span>, Span, Cow<'a, str>);

fn project_occurrence_spans<'a, L>(
    annotator: &'static str,
    doc: &'a Document,
    spans: &Spans<L>,
    ix: Ix<L>,
    target_view: &View,
) -> Result<Option<ProjectedSpans<'a>>, Error> {
    let src_view = spans.view();
    let src_text = view_text(annotator, doc, src_view)?;
    let native_frags: Vec<Span> = spans.fragments(ix).collect();
    let surface = surface_of_fragments(annotator, src_text, src_view, &native_frags)?;
    if surface.trim().is_empty() {
        return Ok(None);
    }
    let frags = map_and_coalesce_spans(annotator, doc, src_view, &native_frags, target_view)?;
    let Some(&first) = frags.first() else {
        return Ok(None);
    };
    let last = *frags.last().unwrap_or(&first);
    Ok(Some((frags, Span::new(first.start, last.end), surface)))
}

fn push_read(reads: &mut Vec<KeyId>, key: KeyId) {
    if !reads.contains(&key) {
        reads.push(key);
    }
}

pub(crate) fn collect_occurrences<'a>(
    annotator: &'static str,
    doc: &'a Document,
    view: &'a View,
    inputs: ConceptInputSelection,
) -> Result<(Vec<ExtractedOccurrence<'a>>, Vec<KeyId>), Error> {
    let mut out = Vec::new();
    let mut reads = vec![Key::<View>::DEFAULT.id()];

    if inputs.entities
        && let Some(entities) = doc.get_key(&Key::<Entities>::DEFAULT)
    {
        entities.check().map_err(|detail| Error::Annotator { annotator, detail })?;
        push_read(&mut reads, Key::<Entities>::DEFAULT.id());
        // The place-name step reports the names it doubts as well.
        let least = turbo_analysis_layers::least_entity_score(doc, Key::<Entities>::DEFAULT.id());
        for i in (0..entities.len()).filter(|&i| !entities.is_below(i, least)) {
            let ix = Ix::<Entities>::new(i as u32);
            let Some((fragments, envelope, surface)) =
                project_occurrence_spans(annotator, doc, &entities.spans, ix, view)?
            else {
                continue;
            };
            out.push(ExtractedOccurrence {
                envelope,
                fragments,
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
            let Some((fragments, envelope, surface)) =
                project_occurrence_spans(annotator, doc, &keywords.spans, ix, view)?
            else {
                continue;
            };
            out.push(ExtractedOccurrence {
                envelope,
                fragments,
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
            if let Some((fragments, envelope, surface)) =
                project_occurrence_spans(annotator, doc, &chunks.spans, ix, view)?
            {
                out.push(ExtractedOccurrence {
                    envelope,
                    fragments,
                    surface,
                    source: ConceptInputSource::NounChunk,
                    ner_kind: "CONCEPT",
                    entity_index: None,
                });
            }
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
            if let Some((fragments, envelope, surface)) =
                project_occurrence_spans(annotator, doc, &phrases.spans, ix, view)?
            {
                out.push(ExtractedOccurrence {
                    envelope,
                    fragments,
                    surface,
                    source: ConceptInputSource::NounChunk,
                    ner_kind: "CONCEPT",
                    entity_index: None,
                });
            }
        }
        return Ok(());
    }

    if let (Some(tokens), Some(words)) = (doc.get_key(&Key::<Tokens>::DEFAULT), doc.get_key(&Key::<Words>::DEFAULT))
        && tokens.spans.view() == vid
        && let Some(wpos) = aligned_to_default::<Words, WordPosTags>(doc, words.len())
        && words_of_default_tokens(doc, words, tokens, text)
    {
        push_read(reads, Key::<Tokens>::DEFAULT.id());
        push_read(reads, Key::<Words>::DEFAULT.id());
        push_read(reads, Key::<WordPosTags>::DEFAULT.id());
        let n = words.len();
        let forms: Vec<&str> = (0..n).map(|i| words.form(Ix::new(i as u32), text, tokens)).collect();
        let tags: Vec<&str> = wpos.tags.iter().map(|&t| wpos.tagset.label(t)).collect();
        if let Some(wdeps) = aligned_to_default::<Words, WordDependencies>(doc, n) {
            wdeps.check_forest().map_err(|detail| Error::Annotator { annotator, detail })?;
            push_read(reads, Key::<WordDependencies>::DEFAULT.id());
            let heads: Vec<Option<usize>> = wdeps.head.iter().map(|h| h.map(|ix| ix.get())).collect();
            let rels: Vec<&str> = wdeps.relation.iter().map(|&r| wdeps.relations.label(r)).collect();
            for c in derive(&tags, &heads, &rels, &forms) {
                if c.kind == ChunkKind::Noun {
                    let start_sp = words.token_span(Ix::new(c.start as u32), tokens);
                    let end_sp = words.token_span(Ix::new((c.end - 1) as u32), tokens);
                    if start_sp.start < end_sp.end {
                        push_np_span(annotator, text, vid, vec![Span::new(start_sp.start, end_sp.end)], out)?;
                    }
                }
            }
        } else {
            let sents = doc.get_key(&Key::<Sentences>::DEFAULT).filter(|s| s.spans.view() == vid && !s.is_empty());
            let tagged: Vec<TokenTag<'_>> = (0..n).map(|i| TokenTag { token: forms[i], tag: tags[i] }).collect();
            let mut seg_start = 0;
            while seg_start < n {
                let sent_ix = sents.map_or(0, |s| {
                    let wsp = words.token_span(Ix::new(seg_start as u32), tokens);
                    s.spans.columns().1.partition_point(|&e| e <= wsp.start)
                });
                let mut seg_end = seg_start + 1;
                while seg_end < n {
                    let next_ix = sents.map_or(0, |s| {
                        let wsp = words.token_span(Ix::new(seg_end as u32), tokens);
                        s.spans.columns().1.partition_point(|&e| e <= wsp.start)
                    });
                    if next_ix != sent_ix {
                        break;
                    }
                    seg_end += 1;
                }
                for m in combined_np_chunker().chunk_sentence(&tagged[seg_start..seg_end]) {
                    if m.kind == "NP" {
                        let start_sp = words.token_span(Ix::new((seg_start + m.start) as u32), tokens);
                        let end_sp = words.token_span(Ix::new((seg_start + m.end - 1) as u32), tokens);
                        if start_sp.start < end_sp.end {
                            push_np_span(annotator, text, vid, vec![Span::new(start_sp.start, end_sp.end)], out)?;
                        }
                    }
                }
                seg_start = seg_end;
            }
        }
        return Ok(());
    }

    if let Some(tokens) = doc.get_key(&Key::<Tokens>::DEFAULT)
        && tokens.spans.view() == vid
        && let Some(pos) = aligned_to_default::<Tokens, PosTags>(doc, tokens.len())
    {
        push_read(reads, Key::<Tokens>::DEFAULT.id());
        push_read(reads, Key::<PosTags>::DEFAULT.id());
        let derived = if let Some(deps) = aligned_to_default::<Tokens, Dependencies<Tokens>>(doc, tokens.len()) {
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
    }
    Ok(())
}

/// The words around each occurrence: its sentence, else its token window.
pub(super) fn occurrence_contexts<'a>(
    text: &'a str,
    occurrences: &[ExtractedOccurrence<'_>],
    sentences: Option<&'a Sentences>,
    tokens: Option<&Tokens>,
    window_tokens: usize,
) -> MentionContexts<'a> {
    let tokens = tokens.filter(|t| !t.is_empty());
    let mut contexts = MentionContexts::new(text, sentences, occurrences.len());
    for occ in occurrences {
        contexts.push(occ.envelope, occ.fragments.iter().copied(), || {
            let toks = tokens?;
            let (starts, ends) = toks.spans.columns();
            let first = ends.partition_point(|&e| e <= occ.envelope.start).min(toks.len() - 1);
            let last = starts.partition_point(|&s| s < occ.envelope.end).max(first + 1).min(toks.len());
            let first = first.saturating_sub(window_tokens);
            let last = last.saturating_add(window_tokens).clamp(1, toks.len());
            Some(starts[first] as usize..ends[last - 1] as usize)
        });
    }
    contexts
}
