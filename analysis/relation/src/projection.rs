//! Immutable shared Matrix projections, lock-free device workspace pooling,
//! and caller-owned reusable storage.

use std::sync::{Mutex, PoisonError};

use turbo::cpu::{Matrix, MatrixWorkers};
use turbo::device::gliner::LinearWeights;
use turbo::head::Linear;

/// Maximum idle device workspaces retained per loaded model, matching the
/// server's `MAX_SESSIONS_PER_MODEL` concurrency ceiling.
pub(crate) const WORK_POOL_CAP: usize = 32;

/// Lock-free-during-compute pool of reusable device `Work` handles. Each
/// call pops one handle under a brief lock, runs on that handle's private
/// non-blocking stream without holding any mutex, and returns it afterward.
pub(crate) struct WorkPool<W>(Mutex<Vec<W>>);

impl<W> Default for WorkPool<W> {
    fn default() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

impl<W: Default> WorkPool<W> {
    pub fn clear(&self) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).clear();
    }

    pub fn with<R>(&self, f: impl FnOnce(&mut W) -> R) -> R {
        let mut w = self.0.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        let out = f(&mut w);
        let mut guard = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() < WORK_POOL_CAP {
            guard.push(w);
        }
        drop(guard);
        out
    }
}

/// Reusable projection scratch, owned by a caller, never shared by heads.
/// Retain it between requests to retain capacities and the threads that large
/// projections are split over. Model heads remain immutable.
#[derive(Default)]
pub struct Scratch {
    pub(crate) buffers: [Vec<f32>; 8],
    pub(crate) lstm: turbo::device::lstm::Work,
    pub(crate) workers: MatrixWorkers,
}

pub(crate) struct Projection {
    pub in_dim: usize,
    pub out_dim: usize,
    matrix: Matrix,
    raw: Vec<f32>,
    bias: Vec<f32>,
}

impl Projection {
    pub fn new(l: &Linear) -> Result<Self, String> {
        let matrix = Matrix::from_rows(&[l.weight()], l.in_dim)
            .map_err(|bytes| format!("packing a {}x{} layer needs {bytes} bytes", l.out_dim, l.in_dim))?;
        Ok(Self { in_dim: l.in_dim, out_dim: l.out_dim, matrix, raw: l.weight().to_vec(), bias: l.bias().to_vec() })
    }

    pub fn as_weights(&self) -> LinearWeights<'_> {
        LinearWeights { weight: &self.raw, bias: &self.bias, out_dim: self.out_dim, in_dim: self.in_dim }
    }

    /// The layer over `n` rows. A large product is split over the workers and
    /// has the bits it has on one thread.
    pub fn rows_into(&self, x: &[f32], n: usize, workers: &mut MatrixWorkers, out: &mut Vec<f32>) {
        assert_eq!(Some(x.len()), n.checked_mul(self.in_dim), "rows of the input width");
        out.resize(n.checked_mul(self.out_dim).expect("projection output overflow"), 0.0);
        workers.apply(&self.matrix, x, self.in_dim, n, &self.bias, out, self.out_dim);
    }
}

pub(crate) fn linear_as_weights(l: &Linear) -> LinearWeights<'_> {
    LinearWeights { weight: l.weight(), bias: l.bias(), out_dim: l.out_dim, in_dim: l.in_dim }
}

pub(crate) fn relu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x = x.max(0.0));
}

pub(crate) fn mlp_into(
    p: &[Projection; 2],
    x: &[f32],
    n: usize,
    workers: &mut MatrixWorkers,
    tmp: &mut Vec<f32>,
    out: &mut Vec<f32>,
) {
    p[0].rows_into(x, n, workers, tmp);
    relu(tmp);
    p[1].rows_into(tmp, n, workers, out);
}

#[cfg(test)]
mod tests;
