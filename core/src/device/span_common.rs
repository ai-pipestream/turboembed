//! Shared weight validation and matrix transforms for the span and relation
//! device head ops (`gliner`, `gliner2`, `glirel`).

use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result};

/// Borrowed `[out_dim, in_dim]` row-major F32 weight matrix and `[out_dim]` bias.
#[derive(Clone, Copy, Debug)]
pub struct LinearWeights<'a> {
    pub weight: &'a [f32],
    pub bias: &'a [f32],
    pub out_dim: usize,
    pub in_dim: usize,
}

impl LinearWeights<'_> {
    pub(super) fn validate(&self, what: &str, want_out: Option<usize>, want_in: Option<usize>) -> Result<()> {
        if self.out_dim == 0 || self.in_dim == 0 {
            return Err(Error::new(INVALID_SHAPE, format!("{what}: linear dimensions must be positive")));
        }
        if let Some(wo) = want_out
            && self.out_dim != wo
        {
            return Err(Error::new(INVALID_SHAPE, format!("{what}: out_dim is {}, expected {wo}", self.out_dim)));
        }
        if let Some(wi) = want_in
            && self.in_dim != wi
        {
            return Err(Error::new(INVALID_SHAPE, format!("{what}: in_dim is {}, expected {wi}", self.in_dim)));
        }
        let _ = to_i32(what, "out_dim", self.out_dim)?;
        let _ = to_i32(what, "in_dim", self.in_dim)?;
        if Some(self.weight.len()) != self.out_dim.checked_mul(self.in_dim) || self.bias.len() != self.out_dim {
            return Err(Error::new(
                INVALID_SHAPE,
                format!(
                    "{what}: weight length {} or bias length {} does not match [{} x {}]",
                    self.weight.len(),
                    self.bias.len(),
                    self.out_dim,
                    self.in_dim
                ),
            ));
        }
        check_finite_slice(what, self.weight)?;
        check_finite_slice(what, self.bias)
    }
}

pub(super) fn to_i32(op: &str, field: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::new(INVALID_SHAPE, format!("{op} head: {field} {value} exceeds i32")))
}

pub(super) fn checked_add_i32(op: &str, field: &str, a: usize, b: usize) -> Result<(usize, i32)> {
    let sum = a.checked_add(b).ok_or_else(|| Error::new(INVALID_SHAPE, format!("{op} head: {field} overflows")))?;
    Ok((sum, to_i32(op, field, sum)?))
}

pub(super) fn checked_mul_i32(op: &str, field: &str, a: usize, b: usize) -> Result<(usize, i32)> {
    let prod = a.checked_mul(b).ok_or_else(|| Error::new(INVALID_SHAPE, format!("{op} head: {field} overflows")))?;
    Ok((prod, to_i32(op, field, prod)?))
}

pub(super) fn check_finite_slice(what: &str, values: &[f32]) -> Result<()> {
    let ok = values.chunks(64).all(|c| c.iter().fold(true, |a, x| a & x.is_finite()));
    if !ok {
        return Err(Error::new(INVALID_ARGUMENT, format!("{what}: value is not finite")));
    }
    Ok(())
}

/// Splits a row-major `[out_dim, 2 * half_in]` matrix into its left and right
/// `[out_dim, half_in]` column blocks.
#[cfg(any(feature = "cuda", feature = "levelzero"))]
pub(super) fn split_two_columns(weight: &[f32], out_dim: usize, half_in: usize) -> (Vec<f32>, Vec<f32>) {
    let full = 2 * half_in;
    let mut left = Vec::with_capacity(out_dim * half_in);
    let mut right = Vec::with_capacity(out_dim * half_in);
    for row in weight.chunks_exact(full) {
        left.extend_from_slice(&row[..half_in]);
        right.extend_from_slice(&row[half_in..]);
    }
    (left, right)
}

/// Transposes a row-major `[rows, cols]` matrix into `[cols, rows]`.
#[cfg(any(feature = "cuda", feature = "levelzero"))]
pub(super) fn transpose_f32(weight: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for (r, row) in weight.chunks_exact(cols).enumerate() {
        for (c, &v) in row.iter().enumerate() {
            out[c * rows + r] = v;
        }
    }
    out
}

/// Concatenates forward and reverse direction `(w, u, b)` slices for the
/// persistent 2-block GPU BiLSTM.
#[cfg(any(feature = "cuda", feature = "levelzero"))]
pub(super) fn concat_bilstm_dirs(
    fwd: &super::lstm::Weights<'_>,
    rev: &super::lstm::Weights<'_>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let join = |a: &[f32], b: &[f32]| {
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out
    };
    (join(fwd.w, rev.w), join(fwd.u, rev.u), join(fwd.b, rev.b))
}
