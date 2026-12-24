//! Batched device encoding of ontology concepts into [`VectorIndex`] and
//! batched device encoding of document occurrence slices and entity mentions.

use std::path::Path;
use std::sync::Arc;

use turbo::TURBO_POOLING_MODEL;
use turbo::bundle::Bundle;
use turbo::manifest::{PromptRole, Truncation};
use turbo::tokenizer::{Encode, Tokenizer};
use turbo_analysis::{Execution, Ix, Layer, ModelRef, View};
use turbo_analysis_embed::{Encoder, EncoderInfo, EncoderOptions, Rows};
use turbo_analysis_layers::{Entities, Vectors};
use turbo_vector_index::{IndexBuilder, Metric, Normalization, Space, VectorIndex};

use super::{ConceptScheme, SchemeError};

/// Batched embedding output for borrowed occurrence slices.
#[derive(Clone, Debug)]
pub struct EmbeddedSlices {
    /// Vector dimension (`> 0`).
    pub dim: u32,
    /// Row-major `slices.len() * dim` `f32` embedding buffer (zero-filled for empty rows).
    pub data: Vec<f32>,
    /// `true` for rows whose input slice was blank or tokenized to zero tokens.
    pub empty: Vec<bool>,
}

impl EmbeddedSlices {
    /// Returns the vector slice for row `i`, or `None` if row `i` is marked empty.
    pub fn row(&self, i: usize) -> Option<&[f32]> {
        if *self.empty.get(i)? {
            return None;
        }
        let dim = self.dim as usize;
        self.data.get(i * dim..(i + 1) * dim)
    }
}

/// Loaded dense encoder and tokenizer for building concept vector indexes
/// and batched occurrence embeddings on the configured device (CPU or GPU).
pub struct ConceptEncoder {
    encoder: Encoder,
    tokenizer: Arc<Tokenizer>,
    model: ModelRef,
    batches_run: u64,
    rows_run: u64,
}

impl ConceptEncoder {
    /// Opens the model bundle at `bundle_dir` on the device named in `options`.
    pub fn open(bundle_dir: &Path, options: &EncoderOptions) -> Result<Self, SchemeError> {
        let bundle = Bundle::open(bundle_dir)
            .map_err(|e| SchemeError::EncodeError { detail: format!("{}: {e}", bundle_dir.display()) })?;
        let encoder = Encoder::open(bundle_dir, options)
            .map_err(|e| SchemeError::EncodeError { detail: format!("{}: {e}", bundle_dir.display()) })?;
        Self::from_parts(&bundle, encoder)
    }

    /// Wraps an already-opened [`Bundle`] and [`Encoder`] session without reloading weights.
    pub fn from_parts(bundle: &Bundle, encoder: Encoder) -> Result<Self, SchemeError> {
        let tokenizer =
            Arc::new(Tokenizer::load(bundle).map_err(|e| SchemeError::EncodeError { detail: e.to_string() })?);
        let m = &bundle.manifest.model;
        let model = ModelRef { id: m.id.clone(), revision: m.revision.clone(), sha256: bundle.manifest_sha256.clone() };
        Ok(Self::from_shared_parts(tokenizer, encoder, model))
    }

    /// Wraps a shared [`Tokenizer`], an [`Encoder`], and a [`ModelRef`] without reloading files.
    pub fn from_shared_parts(tokenizer: Arc<Tokenizer>, encoder: Encoder, model: ModelRef) -> Self {
        Self { encoder, tokenizer, model, batches_run: 0, rows_run: 0 }
    }

    pub fn model(&self) -> &ModelRef {
        &self.model
    }

    pub fn info(&self) -> &EncoderInfo {
        self.encoder.info()
    }

    pub fn execution(&self) -> &Execution {
        &self.encoder.info().execution
    }

    pub fn dim(&self) -> u32 {
        self.encoder.info().dim
    }

    pub fn max_batch(&self) -> u32 {
        self.encoder.info().max_batch
    }

    pub fn normalization(&self) -> Normalization {
        if self.encoder.info().l2 { Normalization::Unit } else { Normalization::None }
    }

    pub fn space(&self) -> Space {
        Space::new(self.model.clone(), self.dim(), self.normalization())
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Number of batched forward passes executed by this [`ConceptEncoder`] instance.
    pub fn batches_forwarded(&self) -> u64 {
        self.batches_run
    }

    /// Total rows forwarded through the device by this [`ConceptEncoder`] instance.
    pub fn rows_forwarded(&self) -> u64 {
        self.rows_run
    }

    /// Embeds every concept in `scheme` on the device in batched forward passes
    /// (`max_batch` rows per run) and stores the resulting embeddings in an exact
    /// [`VectorIndex<u32>`] scored by [`Metric::Cosine`].
    pub fn embed_scheme(
        &mut self,
        scheme: &ConceptScheme,
        prompt: PromptRole,
    ) -> Result<VectorIndex<u32>, SchemeError> {
        let (index, batches, rows) =
            embed_concepts_with(&mut self.encoder, &self.tokenizer, &self.model, scheme, prompt)?;
        self.batches_run += batches;
        self.rows_run += rows;
        Ok(index)
    }

    /// Embeds borrowed text `slices` on the device in batched forward passes
    /// (`max_batch` rows per run) without intermediate string allocations.
    pub fn embed_slices(&mut self, slices: &[&str], prompt: PromptRole) -> Result<EmbeddedSlices, SchemeError> {
        let info = self.encoder.info().clone();
        let dim = info.dim as usize;
        let n = slices.len();
        if n == 0 {
            return Ok(EmbeddedSlices { dim: info.dim, data: Vec::new(), empty: Vec::new() });
        }
        let opts = Encode { add_special_tokens: true, truncation: Truncation::Right, max_tokens: info.max_seq, prompt };
        let batch_cap = (info.max_batch as usize).max(1);
        let mut rows = Rows::new(info.max_seq, self.tokenizer.fill_id());
        let mut ids = Vec::new();
        let mut batch_buf = Vec::new();
        let mut data = vec![0.0f32; n * dim];
        let mut empty = vec![false; n];
        let mut active_indices = Vec::with_capacity(batch_cap);

        for start in (0..n).step_by(batch_cap) {
            let end = (start + batch_cap).min(n);
            rows.clear();
            active_indices.clear();
            for (i, &slice) in slices[start..end].iter().enumerate() {
                let row_idx = start + i;
                if slice.trim().is_empty() {
                    empty[row_idx] = true;
                    continue;
                }
                ids.clear();
                self.tokenizer
                    .encode_into(slice, opts, &mut ids)
                    .map_err(|e| SchemeError::EncodeError { detail: e.to_string() })?;
                if ids.is_empty() {
                    empty[row_idx] = true;
                    continue;
                }
                rows.push(&[&ids]);
                active_indices.push(row_idx);
            }
            if !rows.is_empty() {
                self.encoder
                    .run_rows_pooled(&rows, TURBO_POOLING_MODEL, info.l2, &mut batch_buf)
                    .map_err(|e| SchemeError::EncodeError { detail: e.to_string() })?;
                self.batches_run += 1;
                self.rows_run += u64::from(rows.len());
                for (row_vec, &row_idx) in batch_buf.chunks_exact(dim).zip(&active_indices) {
                    data[row_idx * dim..(row_idx + 1) * dim].copy_from_slice(row_vec);
                }
            }
        }
        Ok(EmbeddedSlices { dim: info.dim, data, empty })
    }

    /// Embeds all [`Entities`] mention spans of `view` on the device in batched
    /// forward passes (`max_batch` rows per run), borrowing mention slices directly
    /// from `view.text()` without intermediate string copies.
    ///
    /// Refuses discontinuous multi-fragment [`Entities`] spans and out-of-bounds
    /// or malformed layers with [`SchemeError::EncodeError`] before running any
    /// forward pass on the device.
    pub fn embed_mentions(
        &mut self,
        view: &View,
        entities: &Entities,
        prompt: PromptRole,
    ) -> Result<Vectors<Entities>, SchemeError> {
        validate_mention_entities(view, entities)?;
        let text = view.text();
        let mut slices = Vec::with_capacity(entities.len());
        for (_, sp) in entities.spans.iter() {
            slices.push(text.get(sp.start as usize..sp.end as usize).unwrap_or_default());
        }
        let embedded = self.embed_slices(&slices, prompt)?;
        let empty = embedded
            .empty
            .into_iter()
            .enumerate()
            .filter(|&(_, is_empty)| is_empty)
            .map(|(i, _)| Ix::<Entities>::new(i as u32))
            .collect();
        Ok(Vectors::new(embedded.dim, embedded.data, empty, self.model.clone()))
    }
}

fn validate_mention_entities(view: &View, entities: &Entities) -> Result<(), SchemeError> {
    if entities.spans.view() != view.id() {
        return Err(SchemeError::EncodeError {
            detail: format!("Entities view {:?} does not match View {:?}", entities.spans.view(), view.id()),
        });
    }
    entities.check().map_err(|e| SchemeError::EncodeError { detail: format!("invalid Entities layer: {e}") })?;
    let text = view.text();
    for (ix, sp) in entities.spans.iter() {
        if entities.spans.is_discontinuous(ix) {
            return Err(SchemeError::EncodeError {
                detail: format!(
                    "entity {} has discontinuous mention spans, which cannot be embedded as a contiguous slice",
                    ix.get()
                ),
            });
        }
        if text.get(sp.start as usize..sp.end as usize).is_none() {
            return Err(SchemeError::EncodeError {
                detail: format!(
                    "entity {} span {}..{} is not a valid UTF-8 range in view of {} bytes",
                    ix.get(),
                    sp.start,
                    sp.end,
                    text.len()
                ),
            });
        }
    }
    Ok(())
}

/// Embeds `scheme` using an existing [`Encoder`], [`Tokenizer`], and [`ModelRef`].
pub(super) fn embed_concepts_with(
    encoder: &mut Encoder,
    tokenizer: &Tokenizer,
    model: &ModelRef,
    scheme: &ConceptScheme,
    prompt: PromptRole,
) -> Result<(VectorIndex<u32>, u64, u64), SchemeError> {
    let info = encoder.info().clone();
    let norm = if info.l2 { Normalization::Unit } else { Normalization::None };
    let space = Space::new(model.clone(), info.dim, norm);
    let mut builder =
        IndexBuilder::new(space, Metric::Cosine).map_err(|e| SchemeError::IndexError { detail: e.to_string() })?;

    let opts = Encode { add_special_tokens: true, truncation: Truncation::Right, max_tokens: info.max_seq, prompt };
    let dim = info.dim as usize;
    let batch_cap = (info.max_batch as usize).max(1);
    let mut rows = Rows::new(info.max_seq, tokenizer.fill_id());
    let mut ids = Vec::new();
    let mut batch_buf = Vec::new();
    let mut batches_run = 0u64;
    let mut rows_run = 0u64;

    let concepts = scheme.concepts();
    for (chunk_idx, chunk) in concepts.chunks(batch_cap).enumerate() {
        let base_idx = chunk_idx * batch_cap;
        rows.clear();
        for concept in chunk {
            let passage = concept.embedding_text();
            ids.clear();
            tokenizer
                .encode_into(&passage, opts, &mut ids)
                .map_err(|e| SchemeError::EncodeError { detail: format!("concept '{}': {e}", concept.iri) })?;
            if ids.is_empty() {
                return Err(SchemeError::EncodeError {
                    detail: format!("concept '{}' tokenized to zero tokens", concept.iri),
                });
            }
            rows.push(&[&ids]);
        }
        encoder
            .run_rows_pooled(&rows, TURBO_POOLING_MODEL, info.l2, &mut batch_buf)
            .map_err(|e| SchemeError::EncodeError { detail: e.to_string() })?;
        batches_run += 1;
        rows_run += u64::from(rows.len());
        for (offset, row_vec) in batch_buf.chunks_exact(dim).enumerate() {
            let concept_idx = (base_idx + offset) as u32;
            builder.push(row_vec, concept_idx).map_err(|e| SchemeError::IndexError {
                detail: format!("concept '{}': {e}", concepts[concept_idx as usize].iri),
            })?;
        }
    }
    Ok((builder.build(), batches_run, rows_run))
}
