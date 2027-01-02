use std::sync::Arc;

use turbo::{TURBO_PRECISION_EXACT, TURBO_PRECISION_FASTEST};
use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Bound};
use turbo_analysis_embed::{
    ChunkVectors, Device, EncoderOptions, LevelVectors, Precision, SentenceChunkVectors, SentenceVectors,
    SparseAnnotator, SubwordAnnotator, SubwordVectors, VectorAnnotator,
};
use turbo_analysis_layers::{Subwords, VectorKind};
use turbo_chunker::{Budget, Chunker};
use turbo_gliner::ExtractionSchema;
use turbo_sat::SatAnnotator;

use super::super::cache::{CallScope, ScopedAnnotator};
use super::super::normalize::{NormalizedSubwordsStep, SubwordPieces};
use super::bundles::Bundles;
use super::heads::{HeadGroup, HeadStep};
use super::subwords::SubwordInstances;
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::ChunkBudget;
use crate::state::{Loaded, Served};

/// `AnalyzePipelineRequest.chunk_budget`, the field a refusal of it names.
const CHUNK_BUDGET_FIELD: u32 = 19;

/// The pipeline chunker's default size weight: a chunk a whole target
/// away from the target pays what one plain sentence boundary costs
/// (`Boundaries::UNIT`), as the chunker's other callers price it
/// (docs/chunker-size-weight.md has the measurement behind it).
const SIZE_WEIGHT: u32 = 1000;

pub(super) fn is_chunker_step(name: &str) -> bool {
    matches!(name, "turbo:chunker" | "turbo:chunks")
}

pub(super) fn bad_budget(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, CHUNK_BUDGET_FIELD, message)
}

/// The chunker's budget: what the request asks for, over the defaults of
/// the embedding model whose tokens it counts. `model` is the most
/// tokens one window of that model holds and the tokens every row
/// carries besides its text; none without an embedding model. A zero
/// `size_weight` keeps `SIZE_WEIGHT`.
pub(super) fn chunk_budget(model: Option<(u32, u32)>, asked: Option<&ChunkBudget>) -> Result<Budget, Failure> {
    let (window, overhead) = model.unwrap_or((256, 0));
    let (max_tokens, target_tokens, asked_weight) =
        asked.map_or((0, 0, 0), |b| (b.max_tokens, b.target_tokens, b.size_weight));
    let max = if max_tokens == 0 { window } else { max_tokens };
    if model.is_some() && max > window {
        return Err(bad_budget(format!(
            "chunk_budget.max_tokens {max} is over the {window} tokens one window of the model holds"
        )));
    }
    if max_tokens != 0 && max <= overhead {
        return Err(bad_budget(format!(
            "chunk_budget.max_tokens {max} leaves no room for text: every row carries {overhead} tokens besides it"
        )));
    }
    if target_tokens > max {
        return Err(bad_budget(format!("chunk_budget.target_tokens {target_tokens} is over max_tokens {max}")));
    }
    let target = if target_tokens == 0 { (max / 2).max(1) } else { target_tokens };
    let size_weight = if asked_weight == 0 { SIZE_WEIGHT } else { asked_weight };
    Ok(Budget { max, target, size_weight, overhead })
}

/// The encoder options a progressive call over `loaded` opens its
/// encoders with: the loaded session's device, precision and shape.
pub(crate) fn served_encoder_options(loaded: &Loaded) -> EncoderOptions {
    let slot = &loaded.slots[0];
    let precision = match slot.desc.precision {
        TURBO_PRECISION_FASTEST => Precision::Fastest,
        TURBO_PRECISION_EXACT => Precision::Exact,
        _ => Precision::Model,
    };
    EncoderOptions {
        device: Device::Index(loaded.device),
        precision,
        max_batch: slot.info.max_batch,
        max_seq: slot.info.max_seq,
        max_ranges: 0,
        cpu_threads: 0,
        layers: 0,
    }
}

#[derive(Clone)]
pub(crate) struct EmbedContext {
    pub(super) served: Arc<Served>,
    pub(super) loaded: Arc<Loaded>,
    pub(super) scope: CallScope,
}

impl EmbedContext {
    pub(super) fn encoder_options(&self) -> EncoderOptions {
        served_encoder_options(&self.loaded)
    }

    pub(super) fn scope<A>(&self, annotator: A) -> ScopedAnnotator<A> {
        ScopedAnnotator::new(annotator, self.scope.clone())
    }

    pub(super) fn subword_annotator(&self) -> Result<Arc<SubwordAnnotator>, Failure> {
        self.served.progressive.subword_annotator(&self.loaded)
    }

    pub(super) fn vector_annotator(&self) -> Result<Arc<VectorAnnotator>, Failure> {
        self.served.progressive.vector_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn sparse_annotator(&self) -> Result<Arc<SparseAnnotator>, Failure> {
        self.served.progressive.sparse_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn sat_annotator(&self) -> Result<Arc<SatAnnotator>, Failure> {
        self.served.progressive.sat_annotator(&self.loaded, &self.encoder_options())
    }

    pub(super) fn concept_encoder(&self) -> Result<turbo_entity_linker::ConceptEncoder, Failure> {
        self.served.progressive.concept_encoder(&self.loaded, &self.encoder_options())
    }

    pub(super) fn head_group(&self, steps: &[(HeadStep, Option<&str>)], who: &str) -> Result<Arc<HeadGroup>, Failure> {
        self.served.progressive.head_group(&self.loaded, &self.encoder_options(), steps, who, self.scope.clone())
    }
}

/// Adds the subword step of `annotator`, over `norm_view` when the call
/// normalizes its text, writing the subword instance called `instance`.
pub(super) fn add_subwords<A>(
    builder: Builder,
    annotator: A,
    norm_view: Option<&'static str>,
    instance: &'static str,
) -> Builder
where
    A: SubwordPieces + Annotator<Writes = (Subwords,)>,
{
    match norm_view {
        Some(norm_view) => builder.step(NormalizedSubwordsStep { annotator, norm_view, instance }),
        None => builder.step(Bound::new(annotator).write(0, instance)),
    }
}

pub(super) fn add_step(
    builder: Builder,
    name: &str,
    bundles: &Bundles,
    active_norm_view: Option<&'static str>,
    gliner: Option<&(super::gliner::GlinerTarget, ExtractionSchema)>,
    budget: Option<&ChunkBudget>,
    instances: &mut SubwordInstances,
) -> Result<(Builder, bool), Failure> {
    let reads = super::is_subwords_step(name)
        || is_chunker_step(name)
        || super::step_needs_vectors(name)
        || super::step_needs_sparse(name);
    let builder = if reads { instances.write(builder, active_norm_view)? } else { builder };
    let builder = match name {
        "turbo:subwords" | "subwords" => {
            if let Some(cx) = &bundles.text {
                add_subwords(builder, cx.subword_annotator()?, active_norm_view, "")
            } else {
                let (target, _) = gliner.expect("GLiNER subwords resolved");
                let ann = turbo_gliner::GlinerSubwords::new(target.model.clone());
                add_subwords(builder, ann, active_norm_view, "")
            }
        }
        name if is_chunker_step(name) => {
            let model = match &bundles.text {
                Some(cx) => {
                    let va = cx.vector_annotator()?;
                    Some((va.width(), va.overhead()))
                }
                None => None,
            };
            // Input 1 is the subwords.
            builder.step(Bound::new(Chunker { budget: chunk_budget(model, budget)? }).read(1, instances.text))
        }
        "turbo:sentence-vectors" | "sentence_vectors" => {
            let cx = bundles.text.as_ref().expect("a bundle for the vectors");
            builder.step(Bound::new(cx.scope(SentenceVectors(cx.vector_annotator()?))).read(0, instances.text))
        }
        "turbo:chunk-vectors" | "chunk_vectors" => {
            let cx = bundles.text.as_ref().expect("a bundle for the vectors");
            builder.step(Bound::new(cx.scope(ChunkVectors(cx.vector_annotator()?))).read(0, instances.text))
        }
        "turbo:sentence-chunk-vectors" | "sentence_chunk_vectors" => {
            let cx = bundles.text.as_ref().expect("a bundle for the vectors");
            builder.step(Bound::new(cx.scope(SentenceChunkVectors(cx.vector_annotator()?))).read(0, instances.text))
        }
        "turbo:subword-vectors" | "subword_vectors" => {
            let cx = bundles.text.as_ref().expect("a bundle for the vectors");
            builder.step(Bound::new(cx.scope(SubwordVectors(cx.vector_annotator()?))).read(0, instances.text))
        }
        "turbo:level-vectors" | "level_vectors" => {
            let cx = bundles.text.as_ref().expect("a bundle for the vectors");
            let step = cx.scope(LevelVectors(cx.vector_annotator()?));
            let step = Bound::new(step).read(0, instances.text);
            builder.step(step.write(0, VectorKind::Local.name()).write(1, VectorKind::Contextual.name()))
        }
        "turbo:sparse" | "turbo:sparse-terms" | "sparse_terms" => {
            let cx = bundles.sparse.as_ref().expect("a bundle for the sparse terms");
            // Input 1 is the subwords.
            builder.step(Bound::new(cx.scope(cx.sparse_annotator()?)).read(1, instances.sparse))
        }
        _ => return Ok((builder, false)),
    };
    Ok((builder, true))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The budget is the model's defaults until the request asks: one
    /// window at most, half of it aimed at, 1000 for the size weight, and
    /// what is asked is held to the window and to the room a row has for
    /// text.
    #[test]
    fn the_chunk_budget_is_the_requests_over_the_models_defaults() {
        let ask = |max_tokens, target_tokens| ChunkBudget { max_tokens, target_tokens, size_weight: 0 };
        let weighted = |max_tokens, target_tokens, size_weight| ChunkBudget { max_tokens, target_tokens, size_weight };
        let of =
            |model, asked: Option<ChunkBudget>| chunk_budget(model, asked.as_ref()).map_err(|f| (f.field, f.message));
        // A zero size_weight keeps 1000 at every target: one sentence boundary.
        let budget = |max, target, overhead| Ok(Budget { max, target, size_weight: 1000, overhead });
        let with_weight = |max, target, size_weight, overhead| Ok(Budget { max, target, size_weight, overhead });
        // Unasked, and asked with every field 0: as before the field was there.
        assert_eq!(of(Some((510, 2)), None), budget(510, 255, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(0, 0))), budget(510, 255, 2));
        assert_eq!(of(None, None), budget(256, 128, 0));
        assert_eq!(of(Some((1, 2)), None), budget(1, 1, 2));
        // Asked.
        assert_eq!(of(Some((510, 2)), Some(ask(64, 0))), budget(64, 32, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(64, 48))), budget(64, 48, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(0, 100))), budget(510, 100, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(510, 510))), budget(510, 510, 2));
        assert_eq!(of(Some((510, 2)), Some(ask(3, 0))), budget(3, 1, 2));
        // A non-zero size_weight sets the chunker's size weight, with or
        // without max_tokens and target_tokens.
        assert_eq!(of(Some((510, 2)), Some(weighted(0, 0, 1))), with_weight(510, 255, 1, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 64))), with_weight(64, 32, 64, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 1000))), budget(64, 32, 2));
        assert_eq!(of(Some((510, 2)), Some(weighted(64, 32, 8000))), with_weight(64, 32, 8000, 2));
        assert_eq!(of(None, Some(weighted(0, 0, u32::MAX))), with_weight(256, 128, u32::MAX, 0));
        // No embedding model has no window to hold the budget to.
        assert_eq!(of(None, Some(ask(1000, 0))), budget(1000, 500, 0));
        assert_eq!(of(None, Some(ask(1, 0))), budget(1, 1, 0));
        // Refused, naming the field.
        for (asked, says) in [
            (ask(511, 0), "max_tokens 511 is over the 510 tokens one window"),
            (weighted(511, 0, 64), "max_tokens 511 is over the 510 tokens one window"),
            (ask(2, 0), "max_tokens 2 leaves no room for text: every row carries 2 tokens"),
            (ask(1, 0), "max_tokens 1 leaves no room for text"),
            (ask(64, 65), "target_tokens 65 is over max_tokens 64"),
            (weighted(64, 65, 8000), "target_tokens 65 is over max_tokens 64"),
            (ask(0, 511), "target_tokens 511 is over max_tokens 510"),
        ] {
            let (field, message) = of(Some((510, 2)), Some(asked)).unwrap_err();
            assert_eq!(field, CHUNK_BUDGET_FIELD, "{message}");
            assert!(message.contains(says), "{message}");
        }
        let (_, message) = of(None, Some(ask(8, 9))).unwrap_err();
        assert!(message.contains("target_tokens 9 is over max_tokens 8"), "{message}");
    }
}
