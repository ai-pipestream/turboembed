//! Device placement and batched multi-task execution for GLiNER2 heads via
//! [`turbo::device::gliner2::Gliner2Head`].

use turbo::device::Device;
use turbo::device::gliner2::{
    Gliner2Head, Gliner2Weights, TaskOutput, TaskSpec, TransformerLayerWeights, Work as Gliner2Work,
};

use super::{Heads, Layer};
use crate::projection::{WorkPool, linear_as_weights};

fn as_layer_weights(l: &Layer) -> TransformerLayerWeights<'_> {
    TransformerLayerWeights {
        in_proj: linear_as_weights(&l.in_proj),
        out_proj: linear_as_weights(&l.out_proj),
        linear1: linear_as_weights(&l.linear1),
        linear2: linear_as_weights(&l.linear2),
        norm1_weight: &l.norm1.weight,
        norm1_bias: &l.norm1.bias,
        norm2_weight: &l.norm2.weight,
        norm2_bias: &l.norm2.bias,
    }
}

impl Heads {
    /// Where `count_pred`, `count_lstm_v2` GRU + transformer query generation,
    /// and span representation/scoring run.
    pub fn heads_device(&self) -> Device {
        self.cuda.as_ref().map_or(Device::Cpu, |(head, _)| head.device())
    }

    /// Uploads all GLiNER2 head weights onto `device` when `device` is a
    /// supported GPU (`Device::Cuda` or `Device::LevelZero`), or clears device
    /// state on `Device::Cpu`.
    pub fn place_on(&mut self, device: Device) -> Result<(), String> {
        if device == Device::Cpu {
            self.cuda = None;
            return Ok(());
        }
        if self.cuda.as_ref().is_some_and(|(h, _)| h.device() == device) {
            return Ok(());
        }
        let weights = Gliner2Weights {
            width: self.width,
            max_width: self.max_width,
            count_pred: [linear_as_weights(&self.count_pred.0[0]), linear_as_weights(&self.count_pred.0[1])],
            positions: &self.positions,
            gru_ih: linear_as_weights(&self.gru_ih),
            gru_hh: linear_as_weights(&self.gru_hh),
            in_projector: linear_as_weights(&self.in_projector),
            layers: [as_layer_weights(&self.layers[0]), as_layer_weights(&self.layers[1])],
            out_projector: [
                self.out_projector[0].as_weights(),
                self.out_projector[1].as_weights(),
                self.out_projector[2].as_weights(),
            ],
            start: [self.start[0].as_weights(), self.start[1].as_weights()],
            end: [self.end[0].as_weights(), self.end[1].as_weights()],
            span_first: linear_as_weights(&self.raw_span_first),
            span_last: linear_as_weights(&self.last),
        };
        let head = Gliner2Head::new(device, &weights).map_err(|e| e.message)?;
        self.cuda = Some((head, WorkPool::<Gliner2Work>::default()));
        Ok(())
    }

    /// Runs all span `tasks` in one batched device call when these heads are
    /// placed on an accelerator, returning `Ok(None)` on CPU.
    pub fn try_run_tasks(
        &self,
        words: &[f32],
        n_words: usize,
        tasks: &[TaskSpec<'_>],
    ) -> Result<Option<Vec<TaskOutput>>, String> {
        let Some((head, pool)) = &self.cuda else {
            return Ok(None);
        };
        pool.with(|w| head.run(words, n_words, tasks, w)).map(Some).map_err(|e| e.message)
    }
}
