//! GLiREL projection, BiLSTM, entity `SpanMarkerV1`, and pair-by-label scoring
//! head pipeline on an accelerator [`Device`].

use super::Device;
use super::lstm::Weights as LstmDirWeights;
use super::span_common::{LinearWeights, checked_add_i32, checked_mul_i32, to_i32};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use super::span_common::{concat_bilstm_dirs, split_two_columns, transpose_f32};
use crate::cpu::lstm as cpu_lstm;
use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result, UNSUPPORTED};

/// Complete borrowed weights for [`GlirelHead::new`].
#[derive(Clone, Copy, Debug)]
pub struct GlirelWeights<'a> {
    pub enc_width: usize,
    pub width: usize,
    pub projection: LinearWeights<'a>,
    pub lstm_fwd: LstmDirWeights<'a>,
    pub lstm_rev: LstmDirWeights<'a>,
    pub prompt: [LinearWeights<'a>; 2],
    pub start: [LinearWeights<'a>; 2],
    pub end: [LinearWeights<'a>; 2],
    pub entity_first: LinearWeights<'a>,
    pub entity_last: LinearWeights<'a>,
    pub pair_first: LinearWeights<'a>,
    pub pair_last: LinearWeights<'a>,
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
enum Inner {
    #[cfg(feature = "cuda")]
    Cuda(super::cuda_glirel::GlirelHead),
    #[cfg(feature = "levelzero")]
    LevelZero(Box<crate::levelzero::heads::glirel::GlirelHead>),
}

/// Validated GLiREL head pipeline placed on a GPU [`Device`].
pub struct GlirelHead {
    device: Device,
    enc_width: usize,
    width: usize,
    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    inner: Inner,
}

/// Reusable device stream/queue state and high-water-mark scratch buffers.
#[derive(Default)]
pub struct Work {
    #[cfg(feature = "cuda")]
    cuda: super::cuda_glirel::Work,
    #[cfg(feature = "levelzero")]
    levelzero: crate::levelzero::heads::glirel::Work,
}

impl GlirelWeights<'_> {
    fn validate(&self) -> Result<()> {
        let (e, h) = (self.enc_width, self.width);
        if e == 0 || h == 0 || !h.is_multiple_of(2) || h > 4096 {
            return Err(Error::new(INVALID_SHAPE, format!("glirel head: invalid widths enc={e} head={h}")));
        }
        self.projection.validate("glirel projection", Some(h), Some(e))?;
        if self.lstm_fwd.reverse || !self.lstm_rev.reverse {
            return Err(Error::new(INVALID_ARGUMENT, "glirel lstm: expected forward then reverse direction"));
        }
        let _ = cpu_lstm::Lstm::new(h, h / 2, &[self.lstm_fwd, self.lstm_rev])?;
        for (name, mlp) in [("glirel prompt", &self.prompt), ("glirel start", &self.start), ("glirel end", &self.end)] {
            mlp[0].validate(name, None, Some(h))?;
            mlp[1].validate(name, Some(h), Some(mlp[0].out_dim))?;
        }
        self.entity_first.validate("glirel entity_first", None, Some(2 * h))?;
        self.entity_last.validate("glirel entity_last", Some(h), Some(self.entity_first.out_dim))?;
        self.pair_first.validate("glirel pair_first", None, Some(2 * h))?;
        self.pair_last.validate("glirel pair_last", Some(h), Some(self.pair_first.out_dim))
    }
}

impl GlirelHead {
    /// Uploads `weights` onto `device` after validating shapes and finiteness.
    pub fn new(device: Device, weights: &GlirelWeights<'_>) -> Result<Self> {
        weights.validate()?;
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(ordinal) => Self::new_cuda(device, ordinal, weights),
            #[cfg(feature = "levelzero")]
            Device::LevelZero(ordinal) => Self::new_levelzero(device, ordinal, weights),
            _ => Err(Error::new(UNSUPPORTED, format!("glirel head: device {device:?} is not supported"))),
        }
    }

    #[cfg(feature = "levelzero")]
    fn new_levelzero(device: Device, ordinal: u32, w: &GlirelWeights<'_>) -> Result<Self> {
        let (e, h) = (w.enc_width, w.width);
        let (lstm_w, lstm_u, lstm_b) = concat_bilstm_dirs(&w.lstm_fwd, &w.lstm_rev);
        let (ent0, ent1) = split_two_columns(w.entity_first.weight, w.entity_first.out_dim, h);
        let (pair0, pair1) = split_two_columns(w.pair_first.weight, w.pair_first.out_dim, h);
        let pair_fold = transpose_f32(w.pair_last.weight, h, w.pair_first.out_dim);
        let lz = crate::levelzero::heads::glirel::GlirelHead::new(
            ordinal, w, &lstm_w, &lstm_u, &lstm_b, &ent0, &ent1, &pair0, &pair1, &pair_fold,
        )?;
        Ok(Self { device, enc_width: e, width: h, inner: Inner::LevelZero(Box::new(lz)) })
    }

    #[cfg(feature = "cuda")]
    fn new_cuda(device: Device, ordinal: u32, w: &GlirelWeights<'_>) -> Result<Self> {
        use super::cuda_glirel::{GlirelHead as CudaHead, RawGlirelDesc};
        use super::cuda_heads::to_i32;

        let (e, h) = (w.enc_width, w.width);
        let (lstm_w, lstm_u, lstm_b) = concat_bilstm_dirs(&w.lstm_fwd, &w.lstm_rev);

        let (ent0, ent1) = split_two_columns(w.entity_first.weight, w.entity_first.out_dim, h);
        let (pair0, pair1) = split_two_columns(w.pair_first.weight, w.pair_first.out_dim, h);
        let pair_fold = transpose_f32(w.pair_last.weight, h, w.pair_first.out_dim);

        let desc = RawGlirelDesc {
            proj_w: w.projection.weight.as_ptr(),
            proj_b: w.projection.bias.as_ptr(),
            lstm_w: lstm_w.as_ptr(),
            lstm_u: lstm_u.as_ptr(),
            lstm_b: lstm_b.as_ptr(),
            prompt_w0: w.prompt[0].weight.as_ptr(),
            prompt_b0: w.prompt[0].bias.as_ptr(),
            prompt_w1: w.prompt[1].weight.as_ptr(),
            prompt_b1: w.prompt[1].bias.as_ptr(),
            start_w0: w.start[0].weight.as_ptr(),
            start_b0: w.start[0].bias.as_ptr(),
            start_w1: w.start[1].weight.as_ptr(),
            start_b1: w.start[1].bias.as_ptr(),
            end_w0: w.end[0].weight.as_ptr(),
            end_b0: w.end[0].bias.as_ptr(),
            end_w1: w.end[1].weight.as_ptr(),
            end_b1: w.end[1].bias.as_ptr(),
            ent_first0_w: ent0.as_ptr(),
            ent_first1_w: ent1.as_ptr(),
            ent_bias: w.entity_first.bias.as_ptr(),
            ent_last_w: w.entity_last.weight.as_ptr(),
            ent_last_b: w.entity_last.bias.as_ptr(),
            pair_first0_w: pair0.as_ptr(),
            pair_first1_w: pair1.as_ptr(),
            pair_bias: w.pair_first.bias.as_ptr(),
            pair_fold_w: pair_fold.as_ptr(),
            pair_last_b: w.pair_last.bias.as_ptr(),
            ordinal: 0,
            enc_width: to_i32("glirel", "enc_width", e)?,
            width: to_i32("glirel", "width", h)?,
            prompt_inter: to_i32("glirel", "prompt_inter", w.prompt[0].out_dim)?,
            start_inter: to_i32("glirel", "start_inter", w.start[0].out_dim)?,
            end_inter: to_i32("glirel", "end_inter", w.end[0].out_dim)?,
            ent_inter: to_i32("glirel", "ent_inter", w.entity_first.out_dim)?,
            pair_inter: to_i32("glirel", "pair_inter", w.pair_first.out_dim)?,
        };
        let cuda = CudaHead::from_raw_desc(ordinal, desc)?;
        Ok(Self { device, enc_width: e, width: h, inner: Inner::Cuda(cuda) })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    fn check_pass_rows(&self, rows: &[f32], n_words: usize, n_labels: usize) -> Result<()> {
        check_glirel_pass_rows(self.enc_width, rows, n_words, n_labels)
    }

    fn check_entities_and_pairs(
        &self,
        n_words: usize,
        n_labels: usize,
        entities: &[i32],
        pairs: &[i32],
        out_logits: &[f32],
    ) -> Result<()> {
        check_glirel_entities_and_pairs(n_words, n_labels, entities, pairs, out_logits)
    }

    /// Runs the entity-free pass (`projection` + `BiLSTM` + label mean + `prompt` MLP)
    /// and copies `out_lstm [n_words, H]` and `out_types [n_labels, H]` back to host.
    pub fn run_pass(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        out_lstm: &mut [f32],
        out_types: &mut [f32],
        work: &mut Work,
    ) -> Result<()> {
        self.check_pass_rows(rows, n_words, n_labels)?;
        if Some(out_lstm.len()) != n_words.checked_mul(self.width)
            || Some(out_types.len()) != n_labels.checked_mul(self.width)
        {
            return Err(Error::new(INVALID_SHAPE, "glirel head: pass output slice length mismatch"));
        }
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            match &self.inner {
                #[cfg(feature = "cuda")]
                Inner::Cuda(cuda) => {
                    cuda.run_pass(rows, n_words, n_labels, Some((out_lstm, out_types)), &mut work.cuda)
                }
                #[cfg(feature = "levelzero")]
                Inner::LevelZero(lz) => {
                    lz.run_pass(rows, n_words, n_labels, Some((out_lstm, out_types)), &mut work.levelzero)
                }
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let _ = work;
            unreachable!("no GPU GlirelHead backend exists")
        }
    }

    /// Scores `pairs` of `entities` from host `lstm [n_words, H]` and `types [n_labels, H]`.
    pub fn run_pairs(
        &self,
        lstm: &[f32],
        types: &[f32],
        entities: &[i32],
        pairs: &[i32],
        out_logits: &mut [f32],
        work: &mut Work,
    ) -> Result<()> {
        if !lstm.len().is_multiple_of(self.width) || !types.len().is_multiple_of(self.width) || types.is_empty() {
            return Err(Error::new(INVALID_SHAPE, "glirel head: lstm or types width mismatch"));
        }
        let (n_words, n_labels) = (lstm.len() / self.width, types.len() / self.width);
        self.check_entities_and_pairs(n_words, n_labels, entities, pairs, out_logits)?;
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            match &self.inner {
                #[cfg(feature = "cuda")]
                Inner::Cuda(cuda) => cuda.run_pairs(
                    super::cuda_glirel::PairsReq {
                        host_states: Some((lstm, types)),
                        n_words,
                        n_labels,
                        entities,
                        pairs,
                        out_logits,
                    },
                    &mut work.cuda,
                ),
                #[cfg(feature = "levelzero")]
                Inner::LevelZero(lz) => lz.run_pairs(
                    Some((lstm, types)),
                    n_words,
                    n_labels,
                    entities,
                    pairs,
                    out_logits,
                    &mut work.levelzero,
                ),
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let _ = work;
            unreachable!("no GPU GlirelHead backend exists")
        }
    }

    /// Fused end-to-end GLiREL head execution (`projection` + `BiLSTM` + `prompt`
    /// MLP + `entity` MLP + `pair` scoring) keeping `lstm` and `types` resident
    /// on the GPU without intermediate host copies.
    #[allow(clippy::too_many_arguments)]
    pub fn run_full(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        entities: &[i32],
        pairs: &[i32],
        out_logits: &mut [f32],
        work: &mut Work,
    ) -> Result<()> {
        if n_labels == 0 {
            return Err(Error::new(INVALID_ARGUMENT, "glirel head: at least one label is required"));
        }
        self.check_pass_rows(rows, n_words, n_labels)?;
        self.check_entities_and_pairs(n_words, n_labels, entities, pairs, out_logits)?;
        #[cfg(any(feature = "cuda", feature = "levelzero"))]
        {
            match &self.inner {
                #[cfg(feature = "cuda")]
                Inner::Cuda(cuda) => {
                    cuda.run_pass(rows, n_words, n_labels, None, &mut work.cuda)?;
                    cuda.run_pairs(
                        super::cuda_glirel::PairsReq {
                            host_states: None,
                            n_words,
                            n_labels,
                            entities,
                            pairs,
                            out_logits,
                        },
                        &mut work.cuda,
                    )
                }
                #[cfg(feature = "levelzero")]
                Inner::LevelZero(lz) => {
                    lz.run_pass(rows, n_words, n_labels, None, &mut work.levelzero)?;
                    lz.run_pairs(None, n_words, n_labels, entities, pairs, out_logits, &mut work.levelzero)
                }
            }
        }
        #[cfg(not(any(feature = "cuda", feature = "levelzero")))]
        {
            let _ = work;
            unreachable!("no GPU GlirelHead backend exists")
        }
    }
}

fn check_glirel_pass_rows(enc_width: usize, rows: &[f32], n_words: usize, n_labels: usize) -> Result<()> {
    let _ = to_i32("glirel", "words", n_words)?;
    let _ = to_i32("glirel", "labels", n_labels)?;
    let (two_m, _) = checked_mul_i32("glirel", "2 * labels", n_labels, 2)?;
    let (total, _) = checked_add_i32("glirel", "words + 2 * labels", n_words, two_m)?;
    if Some(rows.len()) != total.checked_mul(enc_width) {
        return Err(Error::new(
            INVALID_SHAPE,
            format!("glirel head: {} floats for {total} rows of {enc_width}", rows.len()),
        ));
    }
    Ok(())
}

fn check_glirel_entities_and_pairs(
    n_words: usize,
    n_labels: usize,
    entities: &[i32],
    pairs: &[i32],
    out_logits: &[f32],
) -> Result<()> {
    let _ = to_i32("glirel", "words", n_words)?;
    let _ = to_i32("glirel", "labels", n_labels)?;
    if !entities.len().is_multiple_of(2) || !pairs.len().is_multiple_of(2) {
        return Err(Error::new(INVALID_SHAPE, "glirel head: entities and pairs must be index pairs"));
    }
    let (n_ent, n_pairs) = (entities.len() / 2, pairs.len() / 2);
    let _ = to_i32("glirel", "entities", n_ent)?;
    let _ = to_i32("glirel", "pairs", n_pairs)?;
    let (want, _) = checked_mul_i32("glirel", "pairs * labels", n_pairs, n_labels)?;
    for &[e0, e1] in entities.as_chunks::<2>().0 {
        if e0 < 0 || e1 < e0 || (e1 as usize) >= n_words {
            return Err(Error::new(INVALID_ARGUMENT, "glirel head: entity range outside words"));
        }
    }
    for &[p0, p1] in pairs.as_chunks::<2>().0 {
        if p0 < 0 || p1 < 0 || (p0 as usize) >= n_ent || (p1 as usize) >= n_ent {
            return Err(Error::new(INVALID_ARGUMENT, "glirel head: pair index outside entities"));
        }
    }
    if out_logits.len() != want {
        return Err(Error::new(INVALID_SHAPE, "glirel head: out_logits length mismatch"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_glirel_entities_and_pairs, check_glirel_pass_rows};
    use crate::status::INVALID_SHAPE;

    #[test]
    fn pass_and_pair_validation_reject_row_and_label_overflows() {
        for (n_words, n_labels) in [
            (1_500_000_000, 400_000_000),
            (1, 1_100_000_000),
            (usize::MAX, 1),
            (1, usize::MAX),
            (i32::MAX as usize + 1, 0),
        ] {
            let err = check_glirel_pass_rows(1, &[], n_words, n_labels).unwrap_err();
            assert_eq!(err.code, INVALID_SHAPE, "words={n_words} labels={n_labels}: {err}");
        }
        assert_eq!(
            check_glirel_entities_and_pairs(1, i32::MAX as usize + 1, &[0, 0], &[0, 0], &[]).unwrap_err().code,
            INVALID_SHAPE
        );
    }
}
