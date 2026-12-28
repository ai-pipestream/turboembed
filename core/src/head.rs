//! A bundle's classification head on the host: the optional pooler
//! (`dense` + `tanh`) and linear classifier (`dense`) named by
//! `manifest.classifier` and `artifacts[].tensor_names`, plus numerically
//! stable softmax over the head's logits.

use crate::bundle::{AlignedBytes, Bundle};
use crate::manifest::{ClassifierKind, Format};
use crate::model::{Placed, classifier_tensors, place};
pub use crate::projection::ProjectionHead;
use crate::status::{BUNDLE_NO_ARTIFACT, Error, INVALID_ARGUMENT, INVALID_SHAPE, Result, invalid};
use crate::{TURBO_DTYPE_F16, TURBO_DTYPE_F32};

mod adapter;
mod linear;
mod words;
pub use linear::Linear;
pub mod boundary;
pub mod coref;
pub mod crf;
pub mod edit_tree;
pub mod hash_embed;
pub mod lemmatizer;
pub mod open_span;
pub mod parser;
mod pieces;
pub mod relation;
pub mod run;
pub mod span;
pub mod split;
pub mod tagger;
pub mod tree;
pub use boundary::SentenceBoundary;
pub use coref::CorefRanker;
pub use lemmatizer::EditTreeLemmatizer;
pub use open_span::OpenSpanMatcher;
pub use parser::BiaffineParser;
pub use relation::RelationClassifier;
pub use span::SpanClassifier;
pub use split::TokenSplitter;
pub use tagger::TokenTagger;
#[cfg(test)]
mod boundary_tests;
#[cfg(test)]
mod coref_tests;
#[cfg(test)]
mod edit_tree_tests;
#[cfg(test)]
mod hash_embed_tests;
#[cfg(test)]
mod language_tests;
#[cfg(test)]
mod lemmatizer_tests;
#[cfg(test)]
mod open_span_tests;
#[cfg(test)]
mod parser_tests;
#[cfg(test)]
mod pieces_tests;
#[cfg(test)]
mod relation_tests;
#[cfg(test)]
mod span_tests;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod tagger_tests;
#[cfg(test)]
mod tree_merge_tests;
#[cfg(test)]
mod tree_tests;

/// A classification head loaded from a bundle's raw-weights artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct Head {
    pub kind: ClassifierKind,
    pub hidden: usize,
    pub labels: Vec<String>,
    pub pooler: Option<Linear>,
    pub classifier: Linear,
}

impl Head {
    /// Load the classification head from the first `FORMAT_SAFETENSORS`
    /// artifact in `bundle`.
    pub fn load(bundle: &Bundle) -> Result<Self> {
        let index =
            bundle.manifest.artifacts.iter().position(|a| a.format == Format::Safetensors).ok_or_else(|| {
                Error::new(BUNDLE_NO_ARTIFACT, "no FORMAT_SAFETENSORS artifact carries the head weights")
            })?;
        Self::load_artifact(bundle, index)
    }

    /// Load the classification head from artifact `index` of `bundle`,
    /// verifying its files and checking tensor shapes, dtypes and alignment.
    pub fn load_artifact(bundle: &Bundle, index: usize) -> Result<Self> {
        let m = &bundle.manifest;
        let art = m.artifacts.get(index).ok_or_else(|| {
            Error::new(INVALID_ARGUMENT, format!("artifact {index}: bundle has {} artifacts", m.artifacts.len()))
        })?;
        if art.format != Format::Safetensors {
            return Err(invalid(format!(
                "manifest.json: artifacts[{index}].format: head weights require FORMAT_SAFETENSORS"
            )));
        }
        let c = m
            .classifier
            .as_ref()
            .ok_or_else(|| invalid("manifest.json: classifier: bundle has no classification head"))?;
        let a = m
            .architecture
            .as_ref()
            .ok_or_else(|| invalid("manifest.json: architecture: required for a classification head"))?;

        let expected = classifier_tensors(index, art, a, c)?;
        let files = art.files.iter().map(|f| bundle.read_verified_aligned(f)).collect::<Result<Vec<_>>>()?;
        let (placed, _) = place(art, &files, &expected)?;

        let hidden = a.hidden as usize;
        let num_labels = c.labels.len();
        let (pooler, cls_slice) = if placed.len() == 4 {
            let pw = read_f32(&files, &placed[0]);
            let pb = read_f32(&files, &placed[1]);
            (Some(Linear::new(hidden, hidden, pw, pb)?), &placed[2..4])
        } else {
            (None, &placed[0..2])
        };
        let cw = read_f32(&files, &cls_slice[0]);
        let cb = read_f32(&files, &cls_slice[1]);
        let classifier = Linear::new(hidden, num_labels, cw, cb)?;

        Ok(Self { kind: c.kind, hidden, labels: c.labels.clone(), pooler, classifier })
    }

    /// Number of output labels.
    pub fn num_labels(&self) -> usize {
        self.labels.len()
    }

    /// The label for `index`, if in `0..self.num_labels()`.
    pub fn label(&self, index: usize) -> Option<&str> {
        self.labels.get(index).map(String::as_str)
    }

    /// Compute logits (`[n, num_labels]`) for `n` hidden states (`[n, hidden]`).
    ///
    /// For a sequence classifier with a pooler (`BertPooler`), each `hidden`
    /// vector is passed through `tanh(x * W_pool^T + b_pool)` before the
    /// linear classifier; otherwise the linear classifier is applied directly.
    pub fn logits(&self, states: &[f32]) -> Result<Vec<f32>> {
        let (rows, total) = self.check_states(states)?;
        let _ = rows;
        let mut out = vec![0.0f32; total];
        self.logits_into(states, &mut out)?;
        Ok(out)
    }

    /// Compute logits for `states` (`[n, hidden]`) into `out` (`[n, num_labels]`).
    pub fn logits_into(&self, states: &[f32], out: &mut [f32]) -> Result<()> {
        let (rows, total) = self.check_states(states)?;
        let num_labels = self.labels.len();
        if out.len() != total {
            return Err(Error::new(
                INVALID_SHAPE,
                format!("logits output has {} values, expected {total} ({rows}x{num_labels})", out.len()),
            ));
        }
        self.check_finite(states)?;
        self.logits_batched(states, rows, out);
        Ok(())
    }

    /// Every state finite, checked before any product runs so a refused
    /// call leaves the caller's output untouched.
    fn check_finite(&self, states: &[f32]) -> Result<()> {
        if states.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(Error::new(INVALID_ARGUMENT, "hidden state contains non-finite value"))
        }
    }

    /// The pooler (when the head has one) and the classifier over all
    /// `rows` states at once, one packed product each.
    fn logits_batched(&self, states: &[f32], rows: usize, out: &mut [f32]) {
        if let Some(pooler) = &self.pooler {
            let mut pooled = vec![0.0f32; rows * self.hidden];
            pooler.apply_rows(states, rows, &mut pooled);
            for v in &mut pooled {
                *v = tanh(*v);
            }
            self.classifier.apply_rows(&pooled, rows, out);
        } else {
            self.classifier.apply_rows(states, rows, out);
        }
    }

    /// Compute softmax probabilities (`[n, num_labels]`) in `f64` for `n`
    /// hidden states (`[n, hidden]`).
    pub fn probabilities(&self, states: &[f32]) -> Result<Vec<f64>> {
        let (rows, total) = self.check_states(states)?;
        let _ = rows;
        let mut out = vec![0.0f64; total];
        self.probabilities_into(states, &mut out)?;
        Ok(out)
    }

    /// Compute softmax probabilities for `states` (`[n, hidden]`) into `out`
    /// (`[n, num_labels]`).
    pub fn probabilities_into(&self, states: &[f32], out: &mut [f64]) -> Result<()> {
        let (rows, total) = self.check_states(states)?;
        let num_labels = self.labels.len();
        if out.len() != total {
            return Err(Error::new(
                INVALID_SHAPE,
                format!("probabilities output has {} values, expected {total} ({rows}x{num_labels})", out.len()),
            ));
        }
        self.check_finite(states)?;
        let mut logits = vec![0.0f32; total];
        self.logits_batched(states, rows, &mut logits);
        for (row, dst) in logits.chunks_exact(num_labels).zip(out.chunks_exact_mut(num_labels)) {
            softmax(row, dst)?;
        }
        Ok(())
    }

    fn check_states(&self, states: &[f32]) -> Result<(usize, usize)> {
        if self.hidden == 0 {
            return Err(Error::new(INVALID_ARGUMENT, "head hidden width must be positive"));
        }
        if self.labels.is_empty() {
            return Err(Error::new(INVALID_SHAPE, "head labels must not be empty"));
        }
        if self.classifier.in_dim != self.hidden || self.classifier.out_dim != self.labels.len() {
            return Err(Error::new(
                INVALID_SHAPE,
                format!(
                    "classifier dimensions [{}, {}] do not match head [{}, {}]",
                    self.classifier.out_dim,
                    self.classifier.in_dim,
                    self.labels.len(),
                    self.hidden
                ),
            ));
        }
        self.classifier.validate("classifier")?;
        if let Some(pooler) = &self.pooler {
            if pooler.in_dim != self.hidden || pooler.out_dim != self.hidden {
                return Err(Error::new(
                    INVALID_SHAPE,
                    format!(
                        "pooler dimensions [{}, {}] do not match head hidden width {}",
                        pooler.out_dim, pooler.in_dim, self.hidden
                    ),
                ));
            }
            pooler.validate("pooler")?;
        }
        if !states.len().is_multiple_of(self.hidden) {
            return Err(Error::new(
                INVALID_SHAPE,
                format!("states length {} is not a multiple of hidden width {}", states.len(), self.hidden),
            ));
        }
        let rows = states.len() / self.hidden;
        let total = rows.checked_mul(self.labels.len()).ok_or_else(|| {
            Error::new(INVALID_SHAPE, format!("head output dimensions [{rows}, {}] overflow usize", self.labels.len()))
        })?;
        Ok((rows, total))
    }
}

/// The logistic sigmoid in F32, numerically stable at both tails:
/// e^-|x| keeps `exp` away from overflow for large negative inputs,
/// where `1 / (1 + e^-x)` alone goes through an infinity (and `NaN` in
/// further arithmetic). The exponential is the cpu backend's own
/// (`turbo::cpu::exp`), not the C library's, whose bits differ between
/// its versions: a head gives the same bits on every machine. That
/// exponential is 0 under -80, which keeps the kernels off subnormals;
/// the sigmoid's tail there is e^(x/2) squared, which is e^x / (1 + e^x)
/// to F32 rounding and holds down to the smallest subnormal. Each case is
/// a choice of values, not a branch, so a loop of it vectorizes.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    let (positive, tail) = (x >= 0.0, x < -80.0);
    let e = crate::cpu::exp(if tail { x / 2.0 } else { -x.abs() });
    let body = (if positive { 1.0 } else { e }) / (1.0 + e);
    if tail { e * e } else { body }
}

/// The hyperbolic tangent in F32, `1 - 2 / (e^2x + 1)`, from the same
/// exponential as [`sigmoid`] for the same reason; exact at both tails.
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (crate::cpu::exp(2.0 * x) + 1.0)
}

/// [`sigmoid`] in `f64`.
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Softmax over `logits` in place, in `f64`: the largest logit is
/// subtracted before exponentiating, and a row whose exponentials
/// do not sum to a positive finite number becomes uniform.
pub fn softmax_f64_in_place(logits: &mut [f64]) {
    if logits.is_empty() {
        return;
    }
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0f64;
    for z in logits.iter_mut() {
        *z = (*z - max).exp();
        sum += *z;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for z in logits.iter_mut() {
            *z *= inv;
        }
    } else {
        logits.fill(1.0 / logits.len() as f64);
    }
}

/// Numerically stable softmax over a single row of `logits`, written as `f64`
/// probabilities into `out`.
pub fn softmax(logits: &[f32], out: &mut [f64]) -> Result<()> {
    if logits.is_empty() {
        return Err(Error::new(INVALID_SHAPE, "softmax logits slice is empty"));
    }
    if logits.len() != out.len() {
        return Err(Error::new(
            INVALID_SHAPE,
            format!("softmax output length {} does not match logits length {}", out.len(), logits.len()),
        ));
    }
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        if !v.is_finite() {
            return Err(Error::new(INVALID_ARGUMENT, "logit is not finite"));
        }
        let v = v as f64;
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f64;
    for (&v, dst) in logits.iter().zip(out.iter_mut()) {
        let e = (v as f64 - max).exp();
        *dst = e;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 1.0 / (out.len() as f64);
        out.fill(uniform);
    } else {
        for dst in out.iter_mut() {
            *dst /= sum;
        }
    }
    Ok(())
}

pub(crate) fn read_f32(files: &[AlignedBytes], p: &Placed) -> Vec<f32> {
    let bytes = &files[p.file][p.range.clone()];
    if p.dtype == TURBO_DTYPE_F32 {
        return bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    }
    let widen = if p.dtype == TURBO_DTYPE_F16 { f16_to_f32 } else { bf16_to_f32 };
    bytes.as_chunks::<2>().0.iter().map(|b| widen(u16::from_le_bytes(*b))).collect()
}

/// An IEEE half to the single it names exactly.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let man = (h & 0x3ff) as u32;
    match exp {
        // Zero and subnormals: man * 2^-24, exact in F32.
        0 => sign * man as f32 * f32::from_bits(0x3380_0000),
        0x1f => f32::from_bits(((h as u32 & 0x8000) << 16) | 0x7f80_0000 | (man << 13)),
        e => f32::from_bits(((h as u32 & 0x8000) << 16) | ((e as u32 + 112) << 23) | (man << 13)),
    }
}

/// A bfloat16 is the top half of the single it names.
pub(crate) fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[cfg(test)]
#[path = "head/tests.rs"]
mod tests;
