//! Late-pooled entity mention vectors (`turbo:embeddings<turbo:entities>`).

use std::sync::Arc;

use turbo_analysis::{Annotator, Error, Execution, Ix, Layer, ModelRef, Placed, Refs, Spans};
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

fn prepare_doc<'d>(
    (subwords, sentences, entities): (&'d Subwords, Option<&'d Sentences>, &'d Entities),
) -> PreparedDoc<'d> {
    let view = entities.spans.view();
    let mut targets = Spans::<Chunks>::with_capacity(view, entities.len());
    for (_, span) in entities.spans.iter() {
        targets.push(span);
    }
    let active_sentences = sentences.and_then(|sents| {
        if sents.spans.view() != subwords.spans.view() {
            let mut copy = Spans::<Sentences>::with_capacity(sents.spans.view(), sents.len());
            for (_, sp) in sents.spans.iter() {
                copy.push(sp);
            }
            return Some(copy);
        }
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
    PreparedDoc { subwords, active_sentences, targets }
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
        let prepared: Vec<PreparedDoc<'d>> = inputs.into_iter().map(prepare_doc).collect();
        let batch_inputs: Vec<Input<'_>> = prepared
            .iter()
            .map(|p| Input {
                subwords: p.subwords,
                sentences: p.active_sentences.as_ref(),
                chunks: Some(&p.targets),
                levels: None,
            })
            .collect();
        let (outputs, at) = self.0.embed_placed(Self::ID, &batch_inputs);
        outputs.into_iter().map(|r| r.map(|o| (into_entity_vectors(o), at.clone()))).collect()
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
