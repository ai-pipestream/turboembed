//! Device placement and execution for GLiREL heads: word BiLSTM via
//! [`turbo::device::lstm::Lstm`] across all GPU backends and full head
//! pipeline via [`turbo::device::glirel::GlirelHead`] on CUDA and Level Zero.

use turbo::device::glirel::{GlirelHead, GlirelWeights, Work as GlirelWork};
use turbo::device::lstm::{Lstm, Weights as LstmWeights};
use turbo::device::{Device, Precision};

use super::Heads;
use crate::projection::{WorkPool, linear_as_weights};

pub(super) struct RawBiLstm {
    pub wf: Vec<f32>,
    pub uf: Vec<f32>,
    pub bf: Vec<f32>,
    pub wr: Vec<f32>,
    pub ur: Vec<f32>,
    pub br: Vec<f32>,
}

impl RawBiLstm {
    pub fn dirs(&self) -> [LstmWeights<'_>; 2] {
        [
            LstmWeights { w: &self.wf, u: &self.uf, b: &self.bf, reverse: false },
            LstmWeights { w: &self.wr, u: &self.ur, b: &self.br, reverse: true },
        ]
    }
}

fn pairs_to_i32(what: &str, items: &[(usize, usize)]) -> Result<Vec<i32>, String> {
    let cap = items.len().checked_mul(2).ok_or_else(|| format!("GLiREL {what}: pair count overflows"))?;
    let mut out = Vec::with_capacity(cap);
    for &(a, b) in items {
        let ai = i32::try_from(a).map_err(|_| format!("GLiREL {what}: index {a} exceeds i32"))?;
        let bi = i32::try_from(b).map_err(|_| format!("GLiREL {what}: index {b} exceeds i32"))?;
        out.push(ai);
        out.push(bi);
    }
    Ok(out)
}

pub(crate) type PassTensors = (Vec<f32>, Vec<f32>);

impl Heads {
    /// Where the word-level BiLSTM runs: on the device head's accelerator when
    /// fused, or on [`turbo::device::lstm::Lstm`]'s target device.
    pub fn recurrent_device(&self) -> Device {
        if let Some((head, _)) = &self.cuda { head.device() } else { self.lstm.device() }
    }

    /// Where projection, entity representation, and pair scoring run.
    pub fn heads_device(&self) -> Device {
        self.cuda.as_ref().map_or(Device::Cpu, |(head, _)| head.device())
    }

    pub(crate) fn has_cuda(&self) -> bool {
        self.cuda.is_some()
    }

    pub(crate) fn lstm_target(&self) -> (Device, Precision) {
        (self.lstm.device(), self.lstm.precision())
    }

    /// Places the BiLSTM onto `lstm_target` and, when `heads_device` is a
    /// supported GPU (`Device::Cuda` or `Device::LevelZero`), uploads all
    /// GLiREL head weights onto it.
    pub fn place_on(&mut self, lstm_target: (Device, Precision), heads_device: Device) -> Result<(), String> {
        let new_lstm = if self.lstm_target() != lstm_target {
            let h = self.width;
            Some(
                Lstm::new_at(lstm_target.0, lstm_target.1, h, h / 2, &self.raw_lstm.dirs())
                    .map_err(|e| format!("GLiREL recurrent: {}", e.message))?,
            )
        } else {
            None
        };
        enum HeadUpdate {
            Keep,
            Clear,
            Set(Box<GlirelHead>),
        }
        let head_update = if heads_device == Device::Cpu {
            HeadUpdate::Clear
        } else if self.cuda.as_ref().is_some_and(|(h, _)| h.device() == heads_device) {
            HeadUpdate::Keep
        } else {
            let [lstm_fwd, lstm_rev] = self.raw_lstm.dirs();
            let weights = GlirelWeights {
                enc_width: self.encoder_width,
                width: self.width,
                projection: self.projection.as_weights(),
                lstm_fwd,
                lstm_rev,
                prompt: [self.prompt[0].as_weights(), self.prompt[1].as_weights()],
                start: [self.start[0].as_weights(), self.start[1].as_weights()],
                end: [self.end[0].as_weights(), self.end[1].as_weights()],
                entity_first: linear_as_weights(&self.raw_entity_first),
                entity_last: self.entity_last.as_weights(),
                pair_first: linear_as_weights(&self.raw_pair_first),
                pair_last: linear_as_weights(&self.pair_last),
            };
            HeadUpdate::Set(Box::new(GlirelHead::new(heads_device, &weights).map_err(|e| e.message)?))
        };
        if let Some(lstm) = new_lstm {
            self.lstm = lstm;
            self.lstm_pool.clear();
        }
        match head_update {
            HeadUpdate::Keep => {}
            HeadUpdate::Clear => self.cuda = None,
            HeadUpdate::Set(head) => self.cuda = Some((*head, WorkPool::<GlirelWork>::default())),
        }
        Ok(())
    }

    pub(crate) fn try_run_pass(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
    ) -> Result<Option<PassTensors>, String> {
        let Some((head, pool)) = &self.cuda else {
            return Ok(None);
        };
        let lstm_len = n_words.checked_mul(self.width).ok_or_else(|| "GLiREL LSTM buffer overflow".to_string())?;
        let types_len = n_labels.checked_mul(self.width).ok_or_else(|| "GLiREL types buffer overflow".to_string())?;
        let mut out_lstm = vec![0.0f32; lstm_len];
        let mut out_types = vec![0.0f32; types_len];
        pool.with(|w| head.run_pass(rows, n_words, n_labels, &mut out_lstm, &mut out_types, w))
            .map_err(|e| e.message)?;
        Ok(Some((out_lstm, out_types)))
    }

    pub(crate) fn try_run_pairs(
        &self,
        lstm: &[f32],
        types: &[f32],
        entities: &[(usize, usize)],
        pairs: &[(usize, usize)],
    ) -> Result<Option<Vec<f32>>, String> {
        let Some((head, pool)) = &self.cuda else {
            return Ok(None);
        };
        let n_labels = types.len() / self.width;
        let ent_i32 = pairs_to_i32("entity", entities)?;
        let pair_i32 = pairs_to_i32("pair", pairs)?;
        let out_len = pairs.len().checked_mul(n_labels).ok_or_else(|| "GLiREL logits buffer overflow".to_string())?;
        let mut out_logits = vec![0.0f32; out_len];
        pool.with(|w| head.run_pairs(lstm, types, &ent_i32, &pair_i32, &mut out_logits, w)).map_err(|e| e.message)?;
        Ok(Some(out_logits))
    }

    pub(crate) fn try_run_full(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        entities: &[(usize, usize)],
        pairs: &[(usize, usize)],
    ) -> Result<Option<Vec<f32>>, String> {
        let Some((head, pool)) = &self.cuda else {
            return Ok(None);
        };
        let ent_i32 = pairs_to_i32("entity", entities)?;
        let pair_i32 = pairs_to_i32("pair", pairs)?;
        let out_len = pairs.len().checked_mul(n_labels).ok_or_else(|| "GLiREL logits buffer overflow".to_string())?;
        let mut out_logits = vec![0.0f32; out_len];
        pool.with(|w| head.run_full(rows, n_words, n_labels, &ent_i32, &pair_i32, &mut out_logits, w))
            .map_err(|e| e.message)?;
        Ok(Some(out_logits))
    }
}
