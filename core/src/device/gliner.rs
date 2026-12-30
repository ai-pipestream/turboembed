//! GLiNER markerV0 and token-level head pipeline on an accelerator [`Device`].
//!
//! Pre-uploads projection, prompt MLP, BiLSTM, boundary MLPs, and factored
//! span/token scoring weights onto device memory at load time so a GPU window
//! runs without intermediate host copies or `SPANS=128` host GEMM blocks.

use super::Device;
use super::lstm::Weights as LstmDirWeights;
pub use super::span_common::LinearWeights;
use super::span_common::{checked_add_i32, checked_mul_i32, to_i32};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use super::span_common::{concat_bilstm_dirs, split_two_columns, transpose_f32};
use crate::cpu::lstm as cpu_lstm;
use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result, UNSUPPORTED};

/// One threshold-surviving candidate written directly by the device kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CompactCandidate {
    pub span_idx: i32,
    pub label: i32,
    pub logit: f32,
    pub score: f32,
}

/// Optional prompt MLP on projected entity markers.
#[derive(Clone, Copy, Debug)]
pub enum PromptWeights<'a> {
    Mlp { first: LinearWeights<'a>, last: LinearWeights<'a> },
    Identity,
}

/// Marker (`SpanMarkerV0`) or token-level span scorer weights.
#[derive(Clone, Copy, Debug)]
pub enum SpanWeights<'a> {
    Marker {
        start_first: LinearWeights<'a>,
        start_last: LinearWeights<'a>,
        end_first: LinearWeights<'a>,
        end_last: LinearWeights<'a>,
        out_first: LinearWeights<'a>,
        out_last: Option<LinearWeights<'a>>,
    },
    Token {
        proj_token: LinearWeights<'a>,
        proj_label: LinearWeights<'a>,
        out_first: LinearWeights<'a>,
        out_last: LinearWeights<'a>,
    },
}

/// Complete borrowed weights for [`GlinerHead::new`].
#[derive(Clone, Copy, Debug)]
pub struct GlinerWeights<'a> {
    pub enc_hidden: usize,
    pub hidden: usize,
    pub projection: LinearWeights<'a>,
    pub prompt: PromptWeights<'a>,
    pub lstm_fwd: LstmDirWeights<'a>,
    pub lstm_rev: LstmDirWeights<'a>,
    pub span: SpanWeights<'a>,
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
enum Inner {
    #[cfg(feature = "cuda")]
    Cuda(super::cuda_gliner::GlinerHead),
    #[cfg(feature = "levelzero")]
    LevelZero(Box<crate::levelzero::heads::gliner::GlinerHead>),
}

/// Validated GLiNER head pipeline placed on a GPU [`Device`].
pub struct GlinerHead {
    device: Device,
    enc_hidden: usize,
    hidden: usize,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    inner: Inner,
}

/// Reusable device stream/queue state and high-water-mark buffers.
#[derive(Default)]
pub struct Work {
    #[cfg(feature = "cuda")]
    cuda: super::cuda_gliner::Work,
    #[cfg(feature = "levelzero")]
    levelzero: crate::levelzero::heads::gliner::Work,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    compact: Vec<CompactCandidate>,
}

impl GlinerWeights<'_> {
    fn validate(&self) -> Result<()> {
        let (e, d) = (self.enc_hidden, self.hidden);
        if e == 0 || d == 0 || !d.is_multiple_of(2) || d > 4096 {
            return Err(Error::new(INVALID_SHAPE, format!("gliner head: invalid widths enc={e} hidden={d}")));
        }
        self.projection.validate("gliner projection", Some(d), Some(e))?;
        if let PromptWeights::Mlp { first, last } = &self.prompt {
            first.validate("gliner prompt.0", None, Some(d))?;
            last.validate("gliner prompt.3", Some(d), Some(first.out_dim))?;
        }
        if self.lstm_fwd.reverse || !self.lstm_rev.reverse {
            return Err(Error::new(INVALID_ARGUMENT, "gliner lstm: expected forward then reverse direction"));
        }
        let _ = cpu_lstm::Lstm::new(d, d / 2, &[self.lstm_fwd, self.lstm_rev])?;
        match &self.span {
            SpanWeights::Marker { start_first, start_last, end_first, end_last, out_first, out_last } => {
                start_first.validate("gliner project_start.0", None, Some(d))?;
                start_last.validate("gliner project_start.3", Some(d), Some(start_first.out_dim))?;
                end_first.validate("gliner project_end.0", None, Some(d))?;
                end_last.validate("gliner project_end.3", Some(d), Some(end_first.out_dim))?;
                if end_first.out_dim != start_first.out_dim {
                    return Err(Error::new(INVALID_SHAPE, "gliner start and end intermediate widths differ"));
                }
                match out_last {
                    Some(last) => {
                        out_first.validate("gliner out_project.0", None, Some(2 * d))?;
                        last.validate("gliner out_project.3", Some(d), Some(out_first.out_dim))?;
                    }
                    None => out_first.validate("gliner out_project", Some(d), Some(2 * d))?,
                }
            }
            SpanWeights::Token { proj_token, proj_label, out_first, out_last } => {
                proj_token.validate("gliner proj_token", Some(2 * d), Some(d))?;
                proj_label.validate("gliner proj_label", Some(2 * d), Some(d))?;
                out_first.validate("gliner scorer.out_mlp.0", Some(4 * d), Some(3 * d))?;
                out_last.validate("gliner scorer.out_mlp.3", Some(3), Some(4 * d))?;
            }
        }
        Ok(())
    }
}

impl GlinerHead {
    /// Uploads `weights` onto `device` after validating all shapes and finiteness.
    /// Refuses unsupported devices with `UNSUPPORTED` and absent ordinals with
    /// `DEVICE_NOT_FOUND`.
    pub fn new(device: Device, weights: &GlinerWeights<'_>) -> Result<Self> {
        weights.validate()?;
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(ordinal) => Self::new_cuda(device, ordinal, weights),
            #[cfg(feature = "levelzero")]
            Device::LevelZero(ordinal) => Self::new_levelzero(device, ordinal, weights),
            _ => Err(Error::new(UNSUPPORTED, format!("gliner head: device {device:?} is not supported"))),
        }
    }

    #[cfg(feature = "levelzero")]
    fn new_levelzero(device: Device, ordinal: u32, w: &GlinerWeights<'_>) -> Result<Self> {
        use crate::levelzero::heads::gliner::{GlinerHead as LzHead, GlinerInit, MarkerInit, SpanInit, TokenInit};

        let (e, d) = (w.enc_hidden, w.hidden);
        let (lstm_w, lstm_u, lstm_b) = concat_bilstm_dirs(&w.lstm_fwd, &w.lstm_rev);
        let prompt = match &w.prompt {
            PromptWeights::Mlp { first, last } => Some((*first, *last)),
            PromptWeights::Identity => None,
        };
        let (fs_vec, fe_vec, fold_vec): (Vec<f32>, Vec<f32>, Vec<f32>);
        let span = match &w.span {
            SpanWeights::Marker { start_first, start_last, end_first, end_last, out_first, out_last } => {
                (fs_vec, fe_vec) = split_two_columns(out_first.weight, out_first.out_dim, d);
                fold_vec =
                    out_last.as_ref().map(|last| transpose_f32(last.weight, d, out_first.out_dim)).unwrap_or_default();
                let fold_and_last_b = out_last.as_ref().map(|last| (fold_vec.as_slice(), last.bias));
                SpanInit::Marker(MarkerInit {
                    start_first: *start_first,
                    start_last: *start_last,
                    end_first: *end_first,
                    end_last: *end_last,
                    first_start_w: &fs_vec,
                    first_end_w: &fe_vec,
                    first_b: out_first.bias,
                    fold_and_last_b,
                    boundary_inter: start_first.out_dim,
                    span_inter: out_first.out_dim,
                })
            }
            SpanWeights::Token { proj_token, proj_label, out_first, out_last } => SpanInit::Token(TokenInit {
                proj_token: *proj_token,
                proj_label: *proj_label,
                out_first: *out_first,
                out_last: *out_last,
            }),
        };
        let lz = LzHead::new(
            ordinal,
            GlinerInit {
                enc_hidden: e,
                hidden: d,
                projection: w.projection,
                prompt,
                lstm_w: &lstm_w,
                lstm_u: &lstm_u,
                lstm_b: &lstm_b,
                span,
            },
        )?;
        Ok(Self { device, enc_hidden: e, hidden: d, inner: Inner::LevelZero(Box::new(lz)) })
    }

    #[cfg(feature = "cuda")]
    fn new_cuda(device: Device, ordinal: u32, w: &GlinerWeights<'_>) -> Result<Self> {
        use super::cuda_gliner::{GlinerHead as CudaHead, RawGlinerDesc};
        use super::cuda_heads::to_i32;
        use std::ptr;

        let (e, d) = (w.enc_hidden, w.hidden);
        let (lstm_w, lstm_u, lstm_b) = concat_bilstm_dirs(&w.lstm_fwd, &w.lstm_rev);

        let (has_prompt_mlp, prompt_inter, pw0, pb0, pw1, pb1) = match &w.prompt {
            PromptWeights::Mlp { first, last } => (
                1,
                to_i32("gliner", "prompt_inter", first.out_dim)?,
                first.weight.as_ptr(),
                first.bias.as_ptr(),
                last.weight.as_ptr(),
                last.bias.as_ptr(),
            ),
            PromptWeights::Identity => (0, 0, ptr::null(), ptr::null(), ptr::null(), ptr::null()),
        };

        let mut desc = RawGlinerDesc {
            proj_w: w.projection.weight.as_ptr(),
            proj_b: w.projection.bias.as_ptr(),
            prompt_w0: pw0,
            prompt_b0: pb0,
            prompt_w1: pw1,
            prompt_b1: pb1,
            lstm_w: lstm_w.as_ptr(),
            lstm_u: lstm_u.as_ptr(),
            lstm_b: lstm_b.as_ptr(),
            start_w0: ptr::null(),
            start_b0: ptr::null(),
            start_w1: ptr::null(),
            start_b1: ptr::null(),
            end_w0: ptr::null(),
            end_b0: ptr::null(),
            end_w1: ptr::null(),
            end_b1: ptr::null(),
            first_start_w: ptr::null(),
            first_end_w: ptr::null(),
            first_b: ptr::null(),
            fold_w: ptr::null(),
            last_b: ptr::null(),
            tok_proj_w: ptr::null(),
            tok_proj_b: ptr::null(),
            lbl_proj_w: ptr::null(),
            lbl_proj_b: ptr::null(),
            tok_mlp_w0: ptr::null(),
            tok_mlp_b0: ptr::null(),
            tok_mlp_w1: ptr::null(),
            tok_mlp_b1: ptr::null(),
            ordinal: 0,
            enc_hidden: to_i32("gliner", "enc_hidden", e)?,
            hidden: to_i32("gliner", "hidden", d)?,
            prompt_inter,
            boundary_inter: 0,
            span_inter: 0,
            has_prompt_mlp,
            token_level: 0,
            out_project_mlp: 0,
        };
        let _marker_storage = fill_span_desc(&w.span, d, &mut desc)?;
        let cuda = CudaHead::from_raw_desc(ordinal, desc)?;
        Ok(Self { device, enc_hidden: e, hidden: d, inner: Inner::Cuda(cuda) })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn enc_hidden(&self) -> usize {
        self.enc_hidden
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    fn check_inputs(&self, states: &[f32], n_labels: usize, n_words: usize, pairs: &[i32]) -> Result<(usize, usize)> {
        check_gliner_inputs(self.enc_hidden, states, n_labels, n_words, pairs)
    }

    /// Scores all `(span, label)` pairs on the device, writing `[num_spans, n_labels]`
    /// logits and sigmoid scores into `out_logits` and `out_scores`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_all(
        &self,
        states: &[f32],
        n_labels: usize,
        n_words: usize,
        pairs: &[i32],
        out_logits: &mut [f32],
        out_scores: &mut [f32],
        work: &mut Work,
    ) -> Result<()> {
        let (_num_spans, want) = self.check_inputs(states, n_labels, n_words, pairs)?;
        if out_logits.len() != want || out_scores.len() != want {
            return Err(Error::new(INVALID_SHAPE, "gliner head: output buffer length mismatch"));
        }
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            match &self.inner {
                #[cfg(feature = "cuda")]
                Inner::Cuda(cuda) => cuda.run_all(
                    super::cuda_gliner::RunAll { states, pairs, n_labels, n_words, out_logits, out_scores },
                    &mut work.cuda,
                ),
                #[cfg(feature = "levelzero")]
                Inner::LevelZero(lz) => lz.run_all(
                    crate::levelzero::heads::gliner::RunAll {
                        states,
                        pairs,
                        n_labels,
                        n_words,
                        out_logits,
                        out_scores,
                    },
                    &mut work.levelzero,
                ),
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let _ = work;
            unreachable!("no GPU GlinerHead backend exists")
        }
    }

    /// Scores all `(span, label)` pairs on the device and compacts only those
    /// passing `threshold` (`score > threshold`, or `logit > 0 && score >= 0.5`
    /// at `threshold == 0.5`), returning the surviving candidates.
    pub fn score_threshold<'w>(
        &self,
        states: &[f32],
        n_labels: usize,
        n_words: usize,
        pairs: &[i32],
        threshold: f32,
        work: &'w mut Work,
    ) -> Result<&'w [CompactCandidate]> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(Error::new(INVALID_ARGUMENT, "gliner head: threshold must be finite and in [0, 1]"));
        }
        let (_num_spans, total) = self.check_inputs(states, n_labels, n_words, pairs)?;
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            if total == 0 {
                return Ok(&[]);
            }
            let init_cap = total.clamp(64, 1024);
            if work.compact.len() < init_cap {
                work.compact.resize(init_cap, CompactCandidate::default());
            }
            let cap = work.compact.len().min(total);
            let Work {
                compact,
                #[cfg(feature = "cuda")]
                    cuda: cuda_work,
                #[cfg(feature = "levelzero")]
                    levelzero: lz_work,
            } = work;
            let mut run_once = |buf: &mut [CompactCandidate]| -> Result<usize> {
                match &self.inner {
                    #[cfg(feature = "cuda")]
                    Inner::Cuda(cuda) => cuda.run_threshold(
                        super::cuda_gliner::RunThreshold {
                            states,
                            pairs,
                            n_labels,
                            n_words,
                            threshold,
                            compact_out: buf,
                        },
                        cuda_work,
                    ),
                    #[cfg(feature = "levelzero")]
                    Inner::LevelZero(lz) => lz.run_threshold(
                        crate::levelzero::heads::gliner::RunThreshold {
                            states,
                            pairs,
                            n_labels,
                            n_words,
                            threshold,
                            compact_out: buf,
                        },
                        lz_work,
                    ),
                }
            };
            let found = run_once(&mut compact[..cap])?;
            if found > cap {
                compact.resize(found, CompactCandidate::default());
                let rerun = run_once(&mut compact[..found])?;
                return Ok(&compact[..rerun.min(found)]);
            }
            Ok(&compact[..found])
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let _ = (total, work);
            unreachable!("no GPU GlinerHead backend exists")
        }
    }
}

fn check_gliner_inputs(
    enc_hidden: usize,
    states: &[f32],
    n_labels: usize,
    n_words: usize,
    pairs: &[i32],
) -> Result<(usize, usize)> {
    let _ = to_i32("gliner", "labels", n_labels)?;
    let _ = to_i32("gliner", "words", n_words)?;
    let (rows, _) = checked_add_i32("gliner", "labels + words", n_labels, n_words)?;
    let _ = checked_mul_i32("gliner", "words * labels", n_words, n_labels)?;
    if !pairs.len().is_multiple_of(2) {
        return Err(Error::new(INVALID_SHAPE, "gliner head: span pairs must be (start, end) pairs"));
    }
    let num_spans = pairs.len() / 2;
    let _ = to_i32("gliner", "spans", num_spans)?;
    let (want_out, _) = checked_mul_i32("gliner", "spans * labels", num_spans, n_labels)?;
    if Some(states.len()) != rows.checked_mul(enc_hidden) {
        return Err(Error::new(
            INVALID_SHAPE,
            format!("gliner head: {} state floats for {rows} rows of {enc_hidden}", states.len()),
        ));
    }
    for &[s, e] in pairs.as_chunks::<2>().0 {
        if s < 0 || e < s || (e as usize) >= n_words {
            return Err(Error::new(INVALID_ARGUMENT, format!("gliner head: span {s}..={e} out of 0..{n_words}")));
        }
    }
    Ok((num_spans, want_out))
}

#[cfg(feature = "cuda")]
type MarkerStorage = (Vec<f32>, Vec<f32>, Vec<f32>);

#[cfg(feature = "cuda")]
fn fill_span_desc(
    span: &SpanWeights<'_>,
    d: usize,
    desc: &mut super::cuda_gliner::RawGlinerDesc,
) -> Result<Option<MarkerStorage>> {
    use super::cuda_heads::to_i32;

    match span {
        SpanWeights::Marker { start_first, start_last, end_first, end_last, out_first, out_last } => {
            let (fs_vec, fe_vec) = split_two_columns(out_first.weight, out_first.out_dim, d);
            let fold_vec =
                out_last.as_ref().map(|last| transpose_f32(last.weight, d, out_first.out_dim)).unwrap_or_default();
            let storage = Some((fs_vec, fe_vec, fold_vec));
            let (fs_ref, fe_ref, fold_ref) = storage.as_ref().expect("inserted above");
            desc.boundary_inter = to_i32("gliner", "boundary_inter", start_first.out_dim)?;
            desc.span_inter = to_i32("gliner", "span_inter", out_first.out_dim)?;
            desc.start_w0 = start_first.weight.as_ptr();
            desc.start_b0 = start_first.bias.as_ptr();
            desc.start_w1 = start_last.weight.as_ptr();
            desc.start_b1 = start_last.bias.as_ptr();
            desc.end_w0 = end_first.weight.as_ptr();
            desc.end_b0 = end_first.bias.as_ptr();
            desc.end_w1 = end_last.weight.as_ptr();
            desc.end_b1 = end_last.bias.as_ptr();
            desc.first_start_w = fs_ref.as_ptr();
            desc.first_end_w = fe_ref.as_ptr();
            desc.first_b = out_first.bias.as_ptr();
            if let Some(last) = out_last {
                desc.out_project_mlp = 1;
                desc.fold_w = fold_ref.as_ptr();
                desc.last_b = last.bias.as_ptr();
            }
            Ok(storage)
        }
        SpanWeights::Token { proj_token, proj_label, out_first, out_last } => {
            desc.token_level = 1;
            desc.tok_proj_w = proj_token.weight.as_ptr();
            desc.tok_proj_b = proj_token.bias.as_ptr();
            desc.lbl_proj_w = proj_label.weight.as_ptr();
            desc.lbl_proj_b = proj_label.bias.as_ptr();
            desc.tok_mlp_w0 = out_first.weight.as_ptr();
            desc.tok_mlp_b0 = out_first.bias.as_ptr();
            desc.tok_mlp_w1 = out_last.weight.as_ptr();
            desc.tok_mlp_b1 = out_last.bias.as_ptr();
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::check_gliner_inputs;
    use crate::status::INVALID_SHAPE;

    #[test]
    fn input_validation_rejects_word_label_and_row_overflows() {
        let states_100k = vec![0.0f32; 100_000];
        let err = check_gliner_inputs(1, &states_100k, 50_000, 50_000, &[]).unwrap_err();
        assert_eq!(err.code, INVALID_SHAPE, "n_words * n_labels > i32::MAX with empty pairs: {err}");

        let half_over = (i32::MAX as usize) / 2 + 2;
        assert_eq!(check_gliner_inputs(1, &[], half_over, half_over, &[]).unwrap_err().code, INVALID_SHAPE);
        assert_eq!(check_gliner_inputs(1, &[], usize::MAX, 1, &[]).unwrap_err().code, INVALID_SHAPE);
        assert_eq!(check_gliner_inputs(1, &[], i32::MAX as usize + 1, 0, &[]).unwrap_err().code, INVALID_SHAPE);
        assert_eq!(check_gliner_inputs(1, &[], 0, i32::MAX as usize + 1, &[]).unwrap_err().code, INVALID_SHAPE);
    }
}
