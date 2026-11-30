//! [`crate::mlm::MlmHead`] SPLADE pooling on a [`Device`] (`#2612`): the
//! same transform (`dense` + GELU erf + LayerNorm), vocabulary decoder and
//! `relu(logit)` peak accumulation as the CPU form, with weights held in
//! device memory and multi-document token spans pooled on the GPU before
//! copying `[num_spans, vocab]` peaks back to the host.
//!
//! The CPU form is the reference: device peaks are held to it within the
//! precision tier's bound (`1e-5` at `Model`, `1e-2` at `Fastest`).

use super::{Device, Precision};
use crate::sparse::{MaxLogPool, SparseOptions, SparseTerm};
use crate::status::{Error, INVALID_ARGUMENT, INVALID_SHAPE, Result, UNSUPPORTED};

/// Largest magnitude representable in IEEE-754 F16.
const F16_MAX: f32 = 65504.0;

fn check_f16_weights(what: &str, weights: &[f32]) -> Result<()> {
    if let Some(&v) = weights.iter().find(|v| v.abs() > F16_MAX) {
        let msg = format!("{what}: a weight of {v} is past F16's range, so FASTEST cannot hold it");
        return Err(Error::new(INVALID_ARGUMENT, msg));
    }
    Ok(())
}

/// Checked masked language model head on a [`Device`].
pub struct MlmHead {
    device: Device,
    precision: Precision,
    cpu: crate::mlm::MlmHead,
    #[cfg(feature = "cuda")]
    cuda: Option<super::cuda_mlm::MlmHead>,
}

/// Reusable scratch buffers and CUDA stream for [`MlmHead`] runs so warm
/// batches of the same or smaller shape allocate nothing on host or device.
#[derive(Default)]
pub struct Work {
    #[cfg(feature = "cuda")]
    cuda: super::cuda_mlm::Work,
    #[cfg(feature = "cuda")]
    spans: Vec<i32>,
    #[cfg(feature = "cuda")]
    active: Vec<u8>,
    #[cfg(feature = "cuda")]
    peaks: Vec<f32>,
}

impl MlmHead {
    /// Places `cpu` on `device` at [`Precision::Model`], validating `cpu`
    /// first. Refuses devices not built in with `UNSUPPORTED` and absent
    /// CUDA ordinals with `DEVICE_NOT_FOUND`.
    pub fn new(device: Device, cpu: crate::mlm::MlmHead) -> Result<Self> {
        Self::new_at(device, Precision::Model, cpu)
    }

    /// Places `cpu` on `device` at `precision`. At [`Precision::Fastest`],
    /// transform and decoder weights are narrowed to F16 on the GPU while
    /// biases, LayerNorm parameters and sums remain F32; any weight past
    /// `65504.0` in magnitude is refused on the host with `INVALID_ARGUMENT`.
    /// `Device::Cpu` has no F16 form and is refused at `Fastest` with
    /// `UNSUPPORTED`.
    pub fn new_at(device: Device, precision: Precision, cpu: crate::mlm::MlmHead) -> Result<Self> {
        cpu.validate()?;
        if precision == Precision::Fastest {
            check_f16_weights("mlm transform", cpu.transform.weight())?;
            check_f16_weights("mlm decoder", cpu.decoder().weight())?;
        }
        if device == Device::Cpu {
            if precision == Precision::Fastest {
                return Err(Error::new(UNSUPPORTED, "mlm: the CPU form has no FASTEST (F16 weights)"));
            }
            return Ok(Self {
                device,
                precision,
                cpu,
                #[cfg(feature = "cuda")]
                cuda: None,
            });
        }
        match device {
            #[cfg(feature = "cuda")]
            Device::Cuda(ordinal) => {
                let cuda = super::cuda_mlm::MlmHead::new(ordinal, &cpu, precision == Precision::Fastest)?;
                Ok(Self { device, precision, cpu, cuda: Some(cuda) })
            }
            _ => Err(Error::new(UNSUPPORTED, format!("mlm: device {device:?} is not supported"))),
        }
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The validated host [`crate::mlm::MlmHead`] backing this head.
    pub fn cpu(&self) -> &crate::mlm::MlmHead {
        &self.cpu
    }

    pub fn hidden(&self) -> usize {
        self.cpu.hidden
    }

    pub fn vocab(&self) -> usize {
        self.cpu.vocab
    }

    /// Computes SPLADE sparse terms for a single document's token `states`
    /// (`[tokens, hidden]`), cut according to `opts`.
    pub fn sparse_terms(&self, states: &[f32], opts: &SparseOptions, work: &mut Work) -> Result<Vec<SparseTerm>> {
        let mut pool = MaxLogPool::new(self.vocab());
        self.relu_peak_into(states, &mut pool, work)?;
        pool.terms(opts)
    }

    /// Accumulates each vocabulary term's peak `relu(logit)` over all token
    /// rows in `states` (`[tokens, hidden]`) into `pool`.
    pub fn relu_peak_into(&self, states: &[f32], pool: &mut MaxLogPool, work: &mut Work) -> Result<()> {
        let h = self.hidden();
        if !states.len().is_multiple_of(h) {
            let msg = format!("states length {} is not a multiple of hidden width {h}", states.len());
            return Err(Error::new(INVALID_SHAPE, msg));
        }
        let rows = states.len() / h;
        self.relu_peaks_into(states, &[(0, rows)], &mut [pool], work)
    }

    /// Accumulates each vocabulary term's peak `relu(logit)` over `spans`
    /// (token row ranges `(start, end)` within `states` `[total_tokens, hidden]`)
    /// into the corresponding entry of `pools`.
    pub fn relu_peaks_into(
        &self,
        states: &[f32],
        spans: &[(usize, usize)],
        pools: &mut [&mut MaxLogPool],
        work: &mut Work,
    ) -> Result<()> {
        let (h, v) = (self.hidden(), self.vocab());
        if !states.len().is_multiple_of(h) {
            let msg = format!("states length {} is not a multiple of hidden width {h}", states.len());
            return Err(Error::new(INVALID_SHAPE, msg));
        }
        let total_tokens = states.len() / h;
        if spans.len() != pools.len() {
            let msg = format!("mlm: {} spans given for {} pools", spans.len(), pools.len());
            return Err(Error::new(INVALID_SHAPE, msg));
        }
        for pool in pools.iter() {
            if pool.vocab() != v {
                return Err(Error::new(INVALID_SHAPE, format!("pool has {} terms, expected {v}", pool.vocab())));
            }
        }
        for &(start, end) in spans {
            if start > end || end > total_tokens {
                let msg = format!("mlm: span {start}..{end} is out of bounds for {total_tokens} tokens");
                return Err(Error::new(INVALID_SHAPE, msg));
            }
        }
        if self.device == Device::Cpu {
            let _ = work;
            for (&(start, end), pool) in spans.iter().zip(pools.iter_mut()) {
                self.cpu.relu_peak_into(&states[start * h..end * h], pool)?;
            }
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            self.run_cuda(states, spans, pools, work)
        }
        #[cfg(not(feature = "cuda"))]
        {
            unreachable!("no non-CPU MLM backend is enabled without cuda")
        }
    }

    #[cfg(feature = "cuda")]
    fn run_cuda(
        &self,
        states: &[f32],
        spans: &[(usize, usize)],
        pools: &mut [&mut MaxLogPool],
        work: &mut Work,
    ) -> Result<()> {
        let (h, v) = (self.hidden(), self.vocab());
        let Some(min_start) = spans.iter().filter(|&&(s, e)| s < e).map(|&(s, _)| s).min() else {
            return Ok(());
        };
        let max_end = spans.iter().filter(|&&(s, e)| s < e).map(|&(_, e)| e).max().unwrap();
        let rows = max_end - min_start;

        work.spans.clear();
        work.spans.reserve(spans.len() * 2);
        let mut covered_end = 0usize;
        let mut contiguous = true;
        for &(s, e) in spans {
            if s == e {
                work.spans.extend_from_slice(&[0, 0]);
                continue;
            }
            let (rs, re) = (s - min_start, e - min_start);
            if rs > covered_end {
                contiguous = false;
            }
            covered_end = covered_end.max(re);
            let rs_i = i32::try_from(rs).map_err(|_| Error::new(INVALID_ARGUMENT, "mlm: span offset exceeds i32"))?;
            let re_i = i32::try_from(re).map_err(|_| Error::new(INVALID_ARGUMENT, "mlm: span offset exceeds i32"))?;
            work.spans.extend_from_slice(&[rs_i, re_i]);
        }
        if covered_end < rows {
            contiguous = false;
        }
        let active = if contiguous {
            None
        } else {
            work.active.clear();
            work.active.resize(rows, 0);
            for &(s, e) in spans {
                if s < e {
                    work.active[s - min_start..e - min_start].fill(1);
                }
            }
            (!work.active.iter().all(|&b| b == 1)).then_some(work.active.as_slice())
        };

        let needed_peaks = spans
            .len()
            .checked_mul(v)
            .ok_or_else(|| Error::new(INVALID_SHAPE, "mlm: [spans, vocab] peak buffer overflows usize"))?;
        if work.peaks.len() < needed_peaks {
            work.peaks.resize(needed_peaks, 0.0);
        }
        let cuda = self.cuda.as_ref().expect("a CUDA MLM head holds device weights");
        let req =
            super::cuda_mlm::Run { states: &states[min_start * h..max_end * h], active, spans: &work.spans, rows };
        cuda.run(req, &mut work.peaks[..needed_peaks], &mut work.cuda)?;
        for (idx, (&(s, e), pool)) in spans.iter().zip(pools.iter_mut()).enumerate() {
            if s < e {
                pool.observe(&work.peaks[idx * v..(idx + 1) * v])?;
            }
        }
        Ok(())
    }
}
