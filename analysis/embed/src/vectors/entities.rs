//! Late-pooled entity mention vectors (`turbo:embeddings<turbo:entities>`).

use std::sync::Arc;

use turbo_analysis::{Annotator, Error, Execution, Ix, Layer, ModelRef, Placed, Refs, Span, Spans};
use turbo_analysis_layers::{Chunks, Entities, Sentences, Subwords, Vectors};

use super::{Embedder, Input, Output, VectorAnnotator};
use crate::window::Which;

/// Writes `turbo:embeddings<turbo:entities>`: one contextual vector per
/// [`Entities`] row, late-pooled on the device over each mention's subword
/// range inside its enclosing sentence or document window.
pub struct EntityVectors<E: Embedder = VectorAnnotator>(pub Arc<E>);

impl<E: Embedder> Clone for EntityVectors<E> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

struct PreparedDoc<'d> {
    subwords: &'d Subwords,
    active_sentences: Option<Spans<Sentences>>,
    targets: Spans<Chunks>,
}

fn has_gaps<L>(spans: &Spans<L>) -> bool {
    spans.iter().any(|(ix, _)| spans.is_discontinuous(ix))
}

fn copy_target_spans(src: &Spans<Entities>) -> Result<Spans<Chunks>, String> {
    let mut out = Spans::<Chunks>::with_capacity(src.view(), src.len());
    let mut frags: Vec<Span> = Vec::new();
    for (ix, span) in src.iter() {
        if src.is_discontinuous(ix) {
            frags.clear();
            frags.extend(src.fragments(ix));
            out.try_push_fragments(&frags).map_err(|e| e.to_string())?;
        } else {
            out.push(span);
        }
    }
    Ok(out)
}

fn prepare_doc<'d>(
    annotator: &'static str,
    (subwords, sentences, entities): (&'d Subwords, Option<&'d Sentences>, &'d Entities),
) -> Result<PreparedDoc<'d>, Error> {
    let fail = |detail: String| Err(Error::Annotator { annotator, detail });
    if has_gaps(&subwords.spans) || sentences.is_some_and(|s| has_gaps(&s.spans)) || has_gaps(&entities.spans) {
        return fail("discontinuous spans are not supported by vector window pooling".into());
    }
    let view = subwords.spans.view();
    if let Some(sents) = sentences {
        let (s_starts, s_ends) = sents.spans.columns();
        if let Some(k) = s_starts.iter().zip(s_ends).position(|(s, e)| s > e) {
            return fail(format!("sentence {k} ends before it starts: {}..{}", s_starts[k], s_ends[k]));
        }
        if let Err(e) = sents.check() {
            return fail(format!("the sentences: {e}"));
        }
        if sents.spans.view() != view {
            return fail(format!(
                "the sentences are in view {}, the subwords in view {}",
                sents.spans.view().0,
                view.0
            ));
        }
    }
    let (e_starts, e_ends) = entities.spans.columns();
    if let Some(k) = e_starts.iter().zip(e_ends).position(|(s, e)| s > e) {
        return fail(format!("entity {k} ends before it starts: {}..{}", e_starts[k], e_ends[k]));
    }
    if let Err(e) = entities.check() {
        return fail(format!("the entities: {e}"));
    }
    if entities.spans.view() != view {
        return fail(format!("the entities are in view {}, the subwords in view {}", entities.spans.view().0, view.0));
    }
    let targets = copy_target_spans(&entities.spans)
        .map_err(|e| Error::Annotator { annotator, detail: format!("the entities: {e}") })?;
    let active_sentences = sentences.and_then(|sents| {
        if entities.is_empty() {
            return None;
        }
        let mut active = Spans::<Sentences>::new(sents.spans.view());
        for (_, s_span) in sents.spans.iter() {
            let overlaps_any =
                entities.spans.iter().any(|(_, e_span)| e_span.start < s_span.end && s_span.start < e_span.end);
            if overlaps_any {
                active.push(s_span);
            }
        }
        (!active.is_empty()).then_some(active)
    });
    Ok(PreparedDoc { subwords, active_sentences, targets })
}

fn into_entity_vectors(output: Output) -> (Vectors<Entities>,) {
    let c = output.chunks.expect("entity target spans were requested");
    let empty = c.empty.into_iter().map(|ix| Ix::<Entities>::new(ix.get() as u32)).collect();
    (Vectors::new(c.dim, c.data, empty, c.model),)
}

impl<E: Embedder> Annotator for EntityVectors<E> {
    const ID: &'static str = "turbo:entity-vectors";
    const VERSION: &'static str = "1";

    type Reads = (Subwords, Option<Sentences>, Entities);
    type Writes = (Vectors<Entities>,);

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.annotate_batch(vec![input]).remove(0)
    }

    fn annotate_batch<'d>(&self, inputs: Vec<Refs<'d, Self>>) -> Vec<Result<Self::Writes, Error>> {
        self.annotate_batch_placed(inputs).into_iter().map(|r| r.map(|(w, _)| w)).collect()
    }

    fn annotate_batch_placed<'d>(&self, inputs: Vec<Refs<'d, Self>>) -> Vec<Placed<Self::Writes>> {
        let mut slots: Vec<Option<Placed<Self::Writes>>> = Vec::with_capacity(inputs.len());
        let mut ok_docs: Vec<PreparedDoc<'d>> = Vec::with_capacity(inputs.len());
        let mut ok_at: Vec<usize> = Vec::with_capacity(inputs.len());
        for (idx, input) in inputs.into_iter().enumerate() {
            match prepare_doc(Self::ID, input) {
                Ok(doc) => {
                    slots.push(None);
                    ok_at.push(idx);
                    ok_docs.push(doc);
                }
                Err(err) => slots.push(Some(Err(err))),
            }
        }
        if !ok_docs.is_empty() {
            let batch_inputs: Vec<Input<'_>> = ok_docs
                .iter()
                .map(|p| Input {
                    subwords: p.subwords,
                    sentences: p.active_sentences.as_ref(),
                    chunks: Some(&p.targets),
                    levels: None,
                })
                .collect();
            let (outputs, at) = self.0.embed_placed(Self::ID, &batch_inputs);
            for (slot_idx, res) in ok_at.into_iter().zip(outputs) {
                slots[slot_idx] = Some(res.map(|o| (into_entity_vectors(o), at.clone())));
            }
        }
        slots.into_iter().map(|s| s.expect("every batch slot populated")).collect()
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.0.model().clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.0.execution().clone())
    }

    fn config_hash(&self) -> u64 {
        self.0.config(Which::Sentences) ^ 0x517c_c1b7_2722_0a95
    }
}
