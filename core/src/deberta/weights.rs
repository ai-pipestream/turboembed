use super::{Config, math::Norm};
use crate::{
    cpu::{Matrix, Mode, reserved_vec, zeroed},
    safetensors::{Dtype, File},
    status::{Error, OUT_OF_MEMORY, Result, invalid},
};

/// One linear layer packed for the CPU kernels, and its bias.
pub(super) struct Dense {
    pub w: Matrix,
    pub b: Vec<f32>,
}

pub(super) struct Layer {
    /// Q, K and V as one product of 3 * hidden columns.
    pub qkv: Dense,
    pub attention: Dense,
    pub intermediate: Dense,
    pub output: Dense,
    pub attention_norm: Norm,
    pub output_norm: Norm,
    /// The shared-key projections of every normalized relative row,
    /// [2 * position_buckets, 2 * hidden]: query_proj then key_proj. They
    /// depend on weights alone, so they are made once at load. None when
    /// they would pass POSITION_CACHE_BYTES; a run then projects only the
    /// rows its distances reach, with the same product.
    pub pos: Option<Vec<f32>>,
}

pub(super) struct Weights {
    pub embedding: Vec<f32>,
    pub embedding_norm: Norm,
    pub relative: Vec<f32>,
    pub layers: Vec<Layer>,
}

/// The most bytes of relative projections kept across all layers.
pub(super) const POSITION_CACHE_BYTES: usize = 1 << 30;

#[derive(Debug)]
pub(crate) enum WeightError {
    Invalid(Error),
    Allocation(usize),
}

impl From<Error> for WeightError {
    fn from(error: Error) -> Self {
        Self::Invalid(error)
    }
}

impl WeightError {
    fn into_error(self) -> Error {
        match self {
            Self::Invalid(error) => error,
            Self::Allocation(bytes) => allocation_error(bytes),
        }
    }
}

pub(super) fn allocation_error(bytes: usize) -> Error {
    use std::fmt::Write;
    let mut message = String::new();
    const REASON: &str = " bytes for DeBERTa";
    // One decimal digit per bit is an upper bound for the byte count.
    if message.try_reserve_exact(usize::BITS as usize + REASON.len()).is_ok() {
        let _ = write!(message, "{bytes}{REASON}");
    }
    Error::new(OUT_OF_MEMORY, message)
}

pub(super) fn zeros(n: usize) -> Result<Vec<f32>> {
    zeroed(n).map_err(allocation_error)
}

impl Weights {
    pub fn load(config: &Config, file: &File<'_>) -> Result<Self> {
        // Check all shapes before copying any tensor. Header dimensions never
        // determine allocation sizes until matched to validated configuration.
        for (name, shape) in config.tensor_shapes()? {
            let t = file.get(&name, Dtype::F32, shape.len())?;
            if t.shape != shape {
                return Err(invalid(format!("deberta {name}: shape mismatch")));
            }
            if t.data.as_chunks::<4>().0.iter().any(|b| !f32::from_le_bytes(*b).is_finite()) {
                return Err(invalid(format!("deberta {name}: non-finite weight")));
            }
        }
        Self::build(config, &|name: &str| file.tensor(name).unwrap().f32s()).map_err(WeightError::into_error)
    }

    /// The weights from the backend table's tensors, F32, in
    /// TURBO_DEBERTA_* then TURBO_BERT_* layer order: each the length its
    /// canonical shape gives, and finite.
    pub fn from_table(config: &Config, tensors: &[&[f32]]) -> std::result::Result<Self, WeightError> {
        let shapes = config.tensor_shapes()?;
        if tensors.len() != shapes.len() {
            return Err(invalid(format!("deberta table: {} tensors, not {}", tensors.len(), shapes.len())).into());
        }
        let at = |name: &str| table_index(name).map(|i| tensors[i]);
        for (name, shape) in &shapes {
            let t = at(name).ok_or_else(|| invalid(format!("deberta {name}: no place in the table")))?;
            if t.len() as u64 != shape.iter().product::<u64>() {
                return Err(invalid(format!("deberta {name}: shape mismatch")).into());
            }
            if t.iter().any(|x| !x.is_finite()) {
                return Err(invalid(format!("deberta {name}: non-finite weight")).into());
            }
        }
        // An element-wise copy: measured faster here than a bulk to_vec of
        // these sizes before the packing in build reads the copies.
        Self::build(config, &|name: &str| {
            let t = at(name).unwrap();
            let mut copy = Vec::with_capacity(t.len());
            copy.extend(t.iter().copied());
            copy
        })
    }

    fn build(config: &Config, get: &dyn Fn(&str) -> Vec<f32>) -> std::result::Result<Self, WeightError> {
        let norm = |stem: &str| Norm { weight: get(&format!("{stem}.weight")), bias: get(&format!("{stem}.bias")) };
        let h = config.hidden;
        let dense = |stems: &[String], input: usize| -> std::result::Result<Dense, WeightError> {
            let ws: Vec<Vec<f32>> = stems.iter().map(|s| get(&format!("{s}.weight"))).collect();
            let parts: Vec<&[f32]> = ws.iter().map(Vec::as_slice).collect();
            let b = stems.iter().flat_map(|s| get(&format!("{s}.bias"))).collect();
            Ok(Dense { w: Matrix::from_rows(&parts, input).map_err(WeightError::Allocation)?, b })
        };
        let mut relative = get("encoder.rel_embeddings.weight");
        norm("encoder.LayerNorm").apply(&mut relative, config.layer_norm_eps)?;
        let rows = 2 * config.position_buckets;
        let cache = config.layers.saturating_mul(rows).saturating_mul(2 * h).saturating_mul(4) <= POSITION_CACHE_BYTES;
        let mut layers = reserved_vec(config.layers).map_err(WeightError::Allocation)?;
        for i in 0..config.layers {
            let p = format!("encoder.layer.{i}");
            let stem = |s: &str| format!("{p}.{s}");
            let qkv = dense(
                &[
                    stem("attention.self.query_proj"),
                    stem("attention.self.key_proj"),
                    stem("attention.self.value_proj"),
                ],
                h,
            )?;
            let pos = if cache {
                let mut all = zeroed(rows * 3 * h).map_err(WeightError::Allocation)?;
                qkv.w.apply(&relative, h, rows, Some(&qkv.b), &mut all, 3 * h, Mode::Plain);
                let mut pos = zeroed(rows * 2 * h).map_err(WeightError::Allocation)?;
                for (dst, src) in pos.chunks_exact_mut(2 * h).zip(all.chunks_exact(3 * h)) {
                    dst.copy_from_slice(&src[..2 * h]);
                }
                Some(pos)
            } else {
                None
            };
            layers.push(Layer {
                qkv,
                attention: dense(&[stem("attention.output.dense")], h)?,
                intermediate: dense(&[stem("intermediate.dense")], h)?,
                output: dense(&[stem("output.dense")], config.intermediate)?,
                attention_norm: norm(&stem("attention.output.LayerNorm")),
                output_norm: norm(&stem("output.LayerNorm")),
                pos,
            });
        }
        Ok(Self {
            embedding: get("embeddings.word_embeddings.weight"),
            embedding_norm: norm("embeddings.LayerNorm"),
            relative,
            layers,
        })
    }
}

/// Where the canonical tensor `name` sits in the backend table
/// (turbo_backend.h, TURBO_DEBERTA_* and TURBO_BERT_*).
pub(super) fn table_index(name: &str) -> Option<usize> {
    const EMBEDDINGS: [&str; 6] = [
        "embeddings.word_embeddings.weight",
        "embeddings.LayerNorm.weight",
        "embeddings.LayerNorm.bias",
        "encoder.rel_embeddings.weight",
        "encoder.LayerNorm.weight",
        "encoder.LayerNorm.bias",
    ];
    const LAYER: [&str; 16] = [
        "attention.self.query_proj.weight",
        "attention.self.query_proj.bias",
        "attention.self.key_proj.weight",
        "attention.self.key_proj.bias",
        "attention.self.value_proj.weight",
        "attention.self.value_proj.bias",
        "attention.output.dense.weight",
        "attention.output.dense.bias",
        "attention.output.LayerNorm.weight",
        "attention.output.LayerNorm.bias",
        "intermediate.dense.weight",
        "intermediate.dense.bias",
        "output.dense.weight",
        "output.dense.bias",
        "output.LayerNorm.weight",
        "output.LayerNorm.bias",
    ];
    if let Some(i) = EMBEDDINGS.iter().position(|&e| e == name) {
        return Some(i);
    }
    let (layer, rest) = name.strip_prefix("encoder.layer.")?.split_once('.')?;
    let r = LAYER.iter().position(|&l| l == rest)?;
    Some(EMBEDDINGS.len() + layer.parse::<usize>().ok()? * LAYER.len() + r)
}
