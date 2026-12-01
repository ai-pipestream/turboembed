//! Document graph chunk extraction and sentence-budget raw text segmentation
//! for `TurboSearchService` (`#1221`).

use turbo_analysis::{Document, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{
    Chunks, LayoutBoxes, Level, Levels, PageBoundingBox, Sentences, SparseTerms, Subwords, Vectors,
};
use turbo_chunker::ChunkCitations;

use crate::api::Result;
use crate::proto::search::{ChunkInput, PageBoundingBoxProto, SparseEntryProto, TokenVectorInput};
use crate::search::registry::bad_arg;

fn to_proto_boxes(boxes: &[PageBoundingBox]) -> Vec<PageBoundingBoxProto> {
    boxes.iter().map(|b| PageBoundingBoxProto { page: b.page, x0: b.x0, y0: b.y0, x1: b.x1, y1: b.y1 }).collect()
}

pub(crate) fn apply_layout_boxes_to_chunks(
    doc: Option<&Document>,
    chunk_view: ViewId,
    layout: &LayoutBoxes,
    chunks: &mut [ChunkInput],
) {
    for c in chunks {
        if c.has_page_span || !c.page_boxes.is_empty() {
            continue;
        }
        let span = Span::new(c.span_start, c.span_end);
        let mapped = if chunk_view == layout.spans.view() {
            Some(span)
        } else {
            doc.and_then(|d| d.map_span(chunk_view, layout.spans.view(), span).ok())
        };
        let Some(target_span) = mapped else { continue };
        let union = layout.union_boxes_by_page(target_span);
        if let (Some(first), Some(last)) = (union.first(), union.last()) {
            c.page_start = first.page;
            c.page_end = last.page;
            c.has_page_span = true;
            c.page_boxes = to_proto_boxes(&union);
        }
    }
}

pub(crate) fn extract_chunks_from_doc(doc: &Document, doc_id: &str, budget_tokens: u32) -> Result<Vec<ChunkInput>> {
    let text = doc.source();
    let dense_chunks = doc.get::<Vectors<Chunks>>();
    let sparse_chunks = doc.get::<SparseTerms<Chunks>>();
    let subwords = doc.get::<Subwords>();
    let subword_vecs = doc.get::<Vectors<Subwords>>();

    if let Some(levels) = doc.get::<Levels>()
        && !levels.is_empty()
    {
        let mut out = Vec::new();
        for i in 0..levels.len() {
            let ix = Ix::<Levels>::new(i as u32);
            let span = row_source_span(doc, levels.spans.view(), levels.spans.get(ix))?;
            let kind_str = match levels.level(ix) {
                Level::Chunk => "chunk",
                Level::Section => "section",
                Level::Document => "document",
            };
            let (parent_start, parent_end, has_parent) = match levels.parent[i] {
                Some(p) => {
                    let ps = row_source_span(doc, levels.spans.view(), levels.spans.get(p))?;
                    (ps.start, ps.end, true)
                }
                None => (0, 0, false),
            };
            out.push(ChunkInput {
                chunk_id: format!("{doc_id}#L{i}"),
                level_kind: kind_str.to_owned(),
                span_start: span.start,
                span_end: span.end,
                parent_start,
                parent_end,
                has_parent,
                dense_vector: Vec::new(),
                sparse_terms: Vec::new(),
                token_vectors: token_vecs(
                    doc,
                    subwords,
                    subword_vecs,
                    (levels.spans.view(), levels.spans.get(ix)),
                    span,
                )?,
                attributes: Default::default(),
                page_start: 0,
                page_end: 0,
                has_page_span: false,
                page_boxes: Vec::new(),
            });
        }
        if let Some(layout) = doc.get::<LayoutBoxes>() {
            apply_layout_boxes_to_chunks(Some(doc), ViewId::SOURCE, layout, &mut out);
        }
        return Ok(out);
    }

    if let Some(chunks) = doc.get::<Chunks>()
        && !chunks.is_empty()
    {
        let citations = doc.get::<ChunkCitations>().filter(|c| c.len() == chunks.len());
        let sparse_view = match sparse_chunks {
            Some(_) => sparse_anchor_view(doc)?,
            None => ViewId::SOURCE,
        };
        let mut out = Vec::with_capacity(chunks.len());
        for i in 0..chunks.len() {
            let ix = Ix::<Chunks>::new(i as u32);
            let span = row_source_span(doc, chunks.spans.view(), chunks.spans.get(ix))?;
            let dense_vector =
                dense_chunks.filter(|v| i < v.len() && !v.is_empty(ix)).map(|v| v.row(ix).to_vec()).unwrap_or_default();
            let sparse_terms = match sparse_chunks.filter(|s| i < s.len()) {
                Some(s) => extract_sparse_unit(doc, s, i, sparse_view, span)?,
                None => Vec::new(),
            };
            let (page_start, page_end, has_page_span, page_boxes) = match citations {
                Some(cit) => match cit.page_span(ix) {
                    Some((a, b)) => (a, b, true, to_proto_boxes(cit.page_boxes(ix))),
                    None => (0, 0, false, Vec::new()),
                },
                None => (0, 0, false, Vec::new()),
            };
            out.push(ChunkInput {
                chunk_id: format!("{doc_id}#C{i}"),
                level_kind: "chunk".to_owned(),
                span_start: span.start,
                span_end: span.end,
                parent_start: 0,
                parent_end: text.len() as u32,
                has_parent: true,
                dense_vector,
                sparse_terms,
                token_vectors: token_vecs(
                    doc,
                    subwords,
                    subword_vecs,
                    (chunks.spans.view(), chunks.spans.get(ix)),
                    span,
                )?,
                attributes: Default::default(),
                page_start,
                page_end,
                has_page_span,
                page_boxes,
            });
        }
        if citations.is_none()
            && let Some(layout) = doc.get::<LayoutBoxes>()
        {
            apply_layout_boxes_to_chunks(Some(doc), ViewId::SOURCE, layout, &mut out);
        }
        return Ok(out);
    }

    if let Some(sents) = doc.get::<Sentences>()
        && !sents.is_empty()
    {
        let mut out = Vec::with_capacity(sents.len());
        for i in 0..sents.len() {
            let ix = Ix::<Sentences>::new(i as u32);
            let span = row_source_span(doc, sents.spans.view(), sents.spans.get(ix))?;
            out.push(ChunkInput {
                chunk_id: format!("{doc_id}#S{i}"),
                level_kind: "sentence".to_owned(),
                span_start: span.start,
                span_end: span.end,
                parent_start: 0,
                parent_end: text.len() as u32,
                has_parent: true,
                dense_vector: Vec::new(),
                sparse_terms: Vec::new(),
                token_vectors: token_vecs(
                    doc,
                    subwords,
                    subword_vecs,
                    (sents.spans.view(), sents.spans.get(ix)),
                    span,
                )?,
                attributes: Default::default(),
                page_start: 0,
                page_end: 0,
                has_page_span: false,
                page_boxes: Vec::new(),
            });
        }
        if let Some(layout) = doc.get::<LayoutBoxes>() {
            apply_layout_boxes_to_chunks(Some(doc), ViewId::SOURCE, layout, &mut out);
        }
        return Ok(out);
    }

    let mut out = segment_raw_text(text, doc_id, budget_tokens);
    if let Some(layout) = doc.get::<LayoutBoxes>() {
        apply_layout_boxes_to_chunks(Some(doc), ViewId::SOURCE, layout, &mut out);
    }
    Ok(out)
}

/// The view of the `Chunks` instance `SparseTerms<Chunks>` was made on: its
/// entry spans are offsets into that view.
fn sparse_anchor_view(doc: &Document) -> Result<ViewId> {
    let key = Key::<SparseTerms<Chunks>>::DEFAULT.id();
    let anchor = doc.made_on(key).first().ok_or_else(|| bad_arg("sparse chunk terms name no chunk layer"))?;
    let chunks = doc
        .get_key(&Key::<Chunks>::named(anchor.name))
        .ok_or_else(|| bad_arg(format!("sparse chunk terms name chunk layer `{}`, which is absent", anchor.name)))?;
    Ok(chunks.spans.view())
}

/// The entries of one chunk, each span mapped from `view` to the source
/// and kept inside `chunk`, the chunk's source span.
fn extract_sparse_unit(
    doc: &Document,
    sparse: &SparseTerms<Chunks>,
    unit: usize,
    view: ViewId,
    chunk: Span,
) -> Result<Vec<SparseEntryProto>> {
    let start = sparse.row[unit] as usize;
    let end = sparse.row[unit + 1] as usize;
    (start..end)
        .map(|e| {
            let sp = match sparse.span.get(e).copied().flatten() {
                Some(sp) => Some(within_chunk(source_span(doc, view, sp)?, chunk)),
                None => None,
            };
            Ok(SparseEntryProto {
                term_id: sparse.term[e],
                term_text: String::new(),
                weight: sparse.weight[e],
                span_start: sp.map_or(0, |s| s.start),
                span_end: sp.map_or(0, |s| s.end),
                has_span: sp.is_some(),
            })
        })
        .collect()
}

/// `s` cut to `chunk`: an entry whose view collapses source bytes (two
/// characters normalized to one) can map wider than the chunk that holds
/// it, and an entry's span is cited within its chunk.
fn within_chunk(s: Span, chunk: Span) -> Span {
    let start = s.start.clamp(chunk.start, chunk.end);
    Span::new(start, s.end.clamp(start, chunk.end))
}

/// `span` of `view`, in bytes of the document's source text: a layer on a
/// derived view (a trimmed or normalized text) has offsets into that view,
/// and a chunk's span is sliced out of the source.
fn source_span(doc: &Document, view: ViewId, span: Span) -> Result<Span> {
    if view == ViewId::SOURCE {
        return Ok(span);
    }
    doc.map_span(view, ViewId::SOURCE, span)
        .map_err(|e| bad_arg(format!("span {}..{} of view {} has no source span: {e}", span.start, span.end, view.0)))
}

/// `source_span` for a chunk or level row: a row with text in its view and
/// none in the source (text a normalizer inserted) has nothing to index.
fn row_source_span(doc: &Document, view: ViewId, span: Span) -> Result<Span> {
    let s = source_span(doc, view, span)?;
    if s.is_empty() && !span.is_empty() {
        return Err(bad_arg(format!(
            "span {}..{} of view {} has no text in the source view",
            span.start, span.end, view.0
        )));
    }
    Ok(s)
}

/// The token vectors of the subwords inside one chunk row, `(view, span)`
/// in its own view, each with its source span kept inside `chunk`, the
/// row's source span. The row is mapped straight to the subword view: a
/// detour through the source would widen it where an edit is cut and take
/// in a neighbour's subwords.
fn token_vecs(
    doc: &Document,
    subwords: Option<&Subwords>,
    vecs: Option<&Vectors<Subwords>>,
    (view, row): (ViewId, Span),
    chunk: Span,
) -> Result<Vec<TokenVectorInput>> {
    let (Some(sub), Some(v)) = (subwords, vecs) else { return Ok(Vec::new()) };
    let sub_view = sub.spans.view();
    let within = if view == sub_view {
        row
    } else {
        doc.map_span(view, sub_view, row).map_err(|e| bad_arg(format!("subword view {}: {e}", sub_view.0)))?
    };
    let r = sub.spans.within(within);
    let mut out = Vec::new();
    for i in r.start.get()..r.end.get() {
        let ix = Ix::<Subwords>::new(i as u32);
        if !v.is_empty(ix) {
            let sp = within_chunk(source_span(doc, sub_view, sub.spans.get(ix))?, chunk);
            out.push(TokenVectorInput {
                values: v.row(ix).to_vec(),
                span_start: sp.start,
                span_end: sp.end,
                has_span: true,
            });
        }
    }
    Ok(out)
}

pub fn segment_raw_text(text: &str, doc_id: &str, budget_tokens: u32) -> Vec<ChunkInput> {
    if text.is_empty() {
        return Vec::new();
    }
    let make_chunk = |idx: usize, start: u32, end: u32| ChunkInput {
        chunk_id: format!("{doc_id}#{idx}"),
        level_kind: "chunk".to_owned(),
        span_start: start,
        span_end: end,
        parent_start: 0,
        parent_end: text.len() as u32,
        has_parent: true,
        dense_vector: Vec::new(),
        sparse_terms: Vec::new(),
        token_vectors: Vec::new(),
        attributes: Default::default(),
        page_start: 0,
        page_end: 0,
        has_page_span: false,
        page_boxes: Vec::new(),
    };
    let budget = if budget_tokens == 0 { 64usize } else { budget_tokens as usize };
    let det = turbo_sentdetect::RuleSentenceDetector::new("en");
    let doc = Document::new(text);
    let view = doc.get::<turbo_analysis::View>().expect("source view");
    let sents = turbo_analysis::Annotator::annotate(&det, (view,)).map(|(s,)| s).unwrap_or_else(|_| {
        let mut s = Sentences { spans: turbo_analysis::Spans::new(view.id()) };
        s.spans.push(Span::new(0, text.len() as u32));
        s
    });
    if sents.is_empty() {
        return vec![make_chunk(0, 0, text.len() as u32)];
    }
    let mut chunks = Vec::new();
    let first_sp = sents.spans.get(Ix::new(0));
    let mut cur_start = first_sp.start;
    let mut cur_end = first_sp.end;
    let mut cur_words = text.get(cur_start as usize..cur_end as usize).map_or(0, |s| s.split_whitespace().count());
    for i in 1..sents.len() {
        let sp = sents.spans.get(Ix::new(i as u32));
        let words = text.get(sp.start as usize..sp.end as usize).map_or(0, |s| s.split_whitespace().count());
        if cur_words + words > budget && cur_words > 0 {
            let idx = chunks.len();
            chunks.push(make_chunk(idx, cur_start, cur_end));
            cur_start = sp.start;
            cur_end = sp.end;
            cur_words = words;
        } else {
            cur_end = sp.end;
            cur_words += words;
        }
    }
    let idx = chunks.len();
    chunks.push(make_chunk(idx, cur_start, cur_end));
    chunks
}
