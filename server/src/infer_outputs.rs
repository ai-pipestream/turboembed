//! The outputs a ModelInfer names (docs/kserve.md, Output): `vectors`,
//! and the code outputs `vectors_int8` and `vectors_ubinary`, so one
//! encoder run answers float vectors and their codes together. A request
//! that names a code output runs F32, and each code output is made from
//! that run's vectors by the core's own quantizer (core/src/quantize.rs),
//! the function the session codes with on the host and that every device
//! kernel matches bit for bit: the bytes are the ones a one-output call
//! with that `quantization` answers.

use turbo::quantize::{self, Quantization};
use turbo::{TURBO_QUANTIZE_MODEL, TURBO_QUANTIZE_NONE};

use crate::api::{Failure, Result, TURBO_E_INVALID_ARGUMENT};
use crate::infer::bad;
use crate::infer_ranges::{self, Int8Ranges};
use crate::proto::ModelInferRequest;

/// The float output, as the request's `quantization` makes it.
pub(crate) const VECTORS: &str = "vectors";
/// The int8 codes of the run's vectors, by the request's `int8_ranges`.
pub(crate) const VECTORS_INT8: &str = "vectors_int8";
/// The packed sign bits of the run's vectors.
pub(crate) const VECTORS_UBINARY: &str = "vectors_ubinary";

/// turbo_embed_options' field number of quantization.
const QUANTIZATION_FIELD: u32 = 7;

/// A request that names a code output: what it names, in its order, and
/// the `int8_ranges` that `vectors_int8` is coded by. The library's write
/// never sees these ranges; the run is F32.
pub struct Coded {
    pub outputs: Vec<(&'static str, Quantization)>,
    pub int8_ranges: Option<Int8Ranges>,
}

/// The output a requested name is, or the refusal.
fn named(name: &str) -> Result<(&'static str, Quantization)> {
    match name {
        VECTORS => Ok((VECTORS, Quantization::F32)),
        VECTORS_INT8 => Ok((VECTORS_INT8, Quantization::Int8)),
        VECTORS_UBINARY => Ok((VECTORS_UBINARY, Quantization::UBinary)),
        other => Err(bad(format!(
            "requested output `{other}`: the outputs are `{VECTORS}`, `{VECTORS_INT8}` and `{VECTORS_UBINARY}`"
        ))),
    }
}

/// The request's outputs when it names a code output; `None` when it
/// names none, or `vectors` alone, which the library's write makes as
/// `quantization` says.
pub(crate) fn requested(req: &ModelInferRequest) -> Result<Option<Vec<(&'static str, Quantization)>>> {
    let mut out: Vec<(&'static str, Quantization)> = Vec::with_capacity(req.outputs.len());
    for o in &req.outputs {
        let (name, q) = named(&o.name)?;
        if !o.parameters.is_empty() {
            return Err(bad(format!("requested output `{name}` has parameters; none are defined")));
        }
        if out.iter().any(|(n, _)| *n == name) {
            return Err(bad(format!("requested output `{name}` is named more than once")));
        }
        out.push((name, q));
    }
    Ok(out.iter().any(|(_, q)| *q != Quantization::F32).then_some(out))
}

/// The coded request, refused when its `quantization` would not leave
/// the run F32. Its `int8_ranges` are checked at the write
/// ([`Coded::check_width`], [`Coded::check_table`]), where the library
/// checks its own, so a code output is refused as the one-output call with
/// that quantization is.
pub(crate) fn coded(
    outputs: Vec<(&'static str, Quantization)>,
    quantization: u32,
    int8_ranges: Option<Int8Ranges>,
) -> Result<Coded> {
    if quantization != TURBO_QUANTIZE_MODEL && quantization != TURBO_QUANTIZE_NONE {
        let name = crate::api::names::QUANTIZE.iter().find(|(c, _)| *c == quantization).map_or("?", |(_, n)| n);
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            QUANTIZATION_FIELD,
            format!(
                "parameter quantization is {name}, and the request names a code output: \
                 each output names its own codes, so quantization is QUANTIZE_MODEL, QUANTIZE_NONE or absent"
            ),
        ));
    }
    Ok(Coded { outputs, int8_ranges })
}

impl Coded {
    /// Before the write, as the server holds the library's own table: the
    /// table is the write's `output_dim` wide.
    pub(crate) fn check_width(&self, output_dim: impl FnOnce() -> Result<u32>) -> Result<()> {
        match &self.int8_ranges {
            Some(r) => r.for_width(output_dim()?).map(drop),
            None => Ok(()),
        }
    }

    /// After the write has checked the other options, where the library
    /// checks its own table: given exactly when `vectors_int8` is named,
    /// and of values the core can code by.
    pub(crate) fn check_table(&self) -> Result<()> {
        let int8 = self.outputs.iter().any(|(_, q)| *q == Quantization::Int8);
        let field = |m: String| Failure::new(TURBO_E_INVALID_ARGUMENT, infer_ranges::FIELD, m);
        match (&self.int8_ranges, int8) {
            (None, true) => {
                Err(field(format!("requested output `{VECTORS_INT8}` needs the `{}` input", infer_ranges::NAME)))
            }
            (Some(_), false) => Err(field(format!(
                "input `{}` is given, and no requested output is `{VECTORS_INT8}`",
                infer_ranges::NAME
            ))),
            (Some(r), true) => quantize::check_int8_ranges(&r.values).map_err(field),
            (None, false) => Ok(()),
        }
    }
}

/// `f32` (little-endian rows of `dim` values) as `q` codes, row by row.
/// `ranges` is the `[2, dim]` table, read for int8 alone.
pub(crate) fn codes(q: Quantization, f32: &[u8], dim: usize, ranges: &[f32]) -> Vec<u8> {
    if dim == 0 {
        return Vec::new();
    }
    let width = q.row_bytes(dim);
    let mut out = vec![0u8; f32.len() / (dim * 4) * width];
    let mut row = vec![0f32; dim];
    for (src, dst) in f32.chunks_exact(dim * 4).zip(out.chunks_exact_mut(width)) {
        for (v, b) in row.iter_mut().zip(src.as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*b);
        }
        quantize::rows(q, &row, dim, ranges, dst);
    }
    out
}

#[cfg(test)]
mod tests;
