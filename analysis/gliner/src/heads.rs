//! The markerV0 heads on the encoder's hidden states, batched over rows:
//! every linear layer is one packed product (turbo::cpu::Matrix) over all
//! the rows it applies to. The BiLSTM is turbo::device::lstm (#859, #2610):
//! on a GPU session it runs on that accelerator, and on the CPU through the
//! packed CPU kernels. out_project's first layer runs once a word, not once
//! a span (PairLayer), and its last once a label (LastLayer). A span is then
//! one sum of two rows and its product with the labels, in blocks of SPANS
//! rows. All buffers come from one workspace retained across windows and
//! documents.
use std::sync::{Mutex, PoisonError};

use crate::{Candidate, Config};
use turbo::{
    cpu::{Matrix, MatrixWorkers, Mode},
    device::{
        Device, Precision,
        lstm::{self, Lstm, Weights},
    },
    safetensors::{Dtype, File},
};

/// Spans per scoring block.
pub(crate) const SPANS: usize = 128;

pub(crate) use turbo::head::sigmoid;
pub(crate) fn finite(y: &[f32], what: &str) -> Result<(), String> {
    // Blocks without a branch inside, which the compiler can vectorize.
    let block = |c: &[f32]| c.iter().fold(true, |ok, v| ok & v.is_finite());
    if y.chunks(64).all(block) { Ok(()) } else { Err(format!("gliner non-finite {what}")) }
}
pub(crate) fn memory(bytes: usize) -> String {
    format!("gliner head allocation failed ({bytes} bytes)")
}
/// rows * n zeros in y, reusing its memory.
pub(crate) fn size(y: &mut Vec<f32>, rows: usize, n: usize) -> &mut [f32] {
    y.clear();
    y.resize(rows * n, 0.0);
    y
}

/// One linear layer, W [n, k] packed, y = x W^T + b over any rows.
pub(crate) struct Dense {
    pub(crate) w: Matrix,
    pub(crate) raw: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) n: usize,
    pub(crate) k: usize,
}
impl Dense {
    pub(crate) fn new(w: &[f32], b: Vec<f32>, n: usize, k: usize) -> Result<Self, String> {
        if w.len() != n * k || b.len() != n {
            return Err("gliner head shape mismatch".into());
        }
        Ok(Self { w: Matrix::from_rows(&[w], k).map_err(memory)?, raw: w.to_vec(), b, n, k })
    }
    /// Large products are split over the workers, small ones stay here.
    pub(crate) fn run(
        &self,
        x: &[f32],
        rows: usize,
        y: &mut Vec<f32>,
        workers: &mut MatrixWorkers,
    ) -> Result<(), String> {
        let y = size(y, rows, self.n);
        workers.apply(&self.w, x, self.k, rows, &self.b, y, self.n);
        finite(y, "head activation")
    }
}
pub(crate) struct Mlp {
    pub(crate) first: Dense,
    pub(crate) last: Dense,
}
impl Mlp {
    pub(crate) fn run(
        &self,
        x: &[f32],
        rows: usize,
        mid: &mut Vec<f32>,
        y: &mut Vec<f32>,
        workers: &mut MatrixWorkers,
    ) -> Result<(), String> {
        self.first.run(x, rows, mid, workers)?;
        mid.iter_mut().for_each(|v| *v = v.max(0.0));
        self.last.run(mid, rows, y, workers)
    }
}

/// out_project's first layer. A span's input is the boundary rows of its
/// first and last word side by side, so the product is the sum of one over
/// each: `run` takes both once a word, and `add` gives a span the sum of
/// its two rows. A product over the spans' own rows would take every word
/// up to 2 * max_width times.
pub(crate) struct PairLayer {
    start: Matrix,
    end: Matrix,
    /// The bias, which the start rows carry, and the end rows' zeros.
    pub(crate) b: Vec<f32>,
    zeros: Vec<f32>,
    /// The whole weight [n, 2 d], for a head on an accelerator.
    pub(crate) raw: Vec<f32>,
    pub(crate) n: usize,
    pub(crate) d: usize,
}
impl PairLayer {
    pub(crate) fn new(raw: Vec<f32>, b: Vec<f32>, n: usize, d: usize) -> Result<Self, String> {
        if n == 0 || d == 0 || raw.len() != n * 2 * d || b.len() != n {
            return Err("gliner head shape mismatch".into());
        }
        let half = |at: usize| {
            let rows: Vec<&[f32]> = raw.chunks_exact(2 * d).map(|row| &row[at..at + d]).collect();
            Matrix::from_rows(&rows, d).map_err(memory)
        };
        Ok(Self { start: half(0)?, end: half(d)?, zeros: vec![0.0; n], raw, b, n, d })
    }
    pub(crate) fn run(
        &self,
        (starts, ends): (&[f32], &[f32]),
        words: usize,
        firsts: &mut Vec<f32>,
        lasts: &mut Vec<f32>,
        workers: &mut MatrixWorkers,
    ) -> Result<(), String> {
        let (firsts, lasts) = (size(firsts, words, self.n), size(lasts, words, self.n));
        workers.apply(&self.start, starts, self.d, words, &self.b, firsts, self.n);
        workers.apply(&self.end, ends, self.d, words, &self.zeros, lasts, self.n);
        finite(firsts, "head activation")?;
        finite(lasts, "head activation")
    }
    /// Each span's row in `y`, its values under `floor` raised to it.
    fn add(
        &self,
        spans: &[(usize, usize)],
        (firsts, lasts): (&[f32], &[f32]),
        floor: f32,
        y: &mut Vec<f32>,
    ) -> Result<(), String> {
        let n = self.n;
        // Two finite rows can still add up to an infinity, which `floor` would hide.
        let mut sound = true;
        for (&(i, j), row) in spans.iter().zip(size(y, spans.len(), n).chunks_exact_mut(n)) {
            let (first, last) = (&firsts[i * n..(i + 1) * n], &lasts[j * n..(j + 1) * n]);
            for ((y, a), b) in row.iter_mut().zip(first).zip(last) {
                let sum = a + b;
                sound &= sum.is_finite();
                *y = if sum > floor { sum } else { floor };
            }
        }
        if sound { Ok(()) } else { Err("gliner non-finite head activation".into()) }
    }
}

/// out_project's last layer, y = W x + b, W [n, k], for the labels to go
/// through. A label p scores a span p . y = (p W) . x + p . b, and there are
/// thousands of spans in a window and few labels, so no y is ever computed.
pub(crate) struct LastLayer {
    /// W packed by its columns: rows p to rows p W.
    back: Matrix,
    pub(crate) raw: Vec<f32>,
    pub(crate) b: Vec<f32>,
    pub(crate) n: usize,
    pub(crate) k: usize,
}
impl LastLayer {
    pub(crate) fn new(raw: Vec<f32>, b: Vec<f32>, n: usize, k: usize) -> Result<Self, String> {
        if n == 0 || k == 0 || raw.len() != n * k || b.len() != n {
            return Err("gliner head shape mismatch".into());
        }
        let mut back = Matrix::from_rows(&[], n).map_err(memory)?;
        back.pack_cols(&raw, k, k, n).map_err(memory)?;
        Ok(Self { back, raw, b, n, k })
    }
}

/// out_project: one layer, or an MLP.
pub(crate) struct OutputHead {
    pub(crate) first: PairLayer,
    pub(crate) last: Option<LastLayer>,
}
/// What scores a span's row of `OutputHead::first` with every label.
pub(crate) struct Scorer {
    rows: Matrix,
    bias: Vec<f32>,
}
impl OutputHead {
    /// The scorer of `prompts`, one row a label, for the spans of a window.
    pub(crate) fn scorer(&self, prompts: &[f32]) -> Result<Scorer, String> {
        // A prompt row is as wide as out_project's output; a remainder would be dropped.
        if !prompts.len().is_multiple_of(self.last.as_ref().map_or(self.first.n, |last| last.n)) {
            return Err("gliner head shape mismatch".into());
        }
        let Some(last) = &self.last else {
            let rows = Matrix::from_rows(&[prompts], self.first.n).map_err(memory)?;
            return Ok(Scorer { rows, bias: vec![0.0; prompts.len() / self.first.n] });
        };
        let labels = prompts.len() / last.n;
        let mut rows = vec![0.0; labels * last.k];
        last.back.apply(prompts, last.n, labels, None, &mut rows, last.k, Mode::Plain);
        let bias = prompts.chunks_exact(last.n).map(|p| p.iter().zip(&last.b).map(|(p, b)| p * b).sum()).collect();
        Ok(Scorer { rows: Matrix::from_rows(&[&rows], last.k).map_err(memory)?, bias })
    }
    /// The scores of `spans`, each its first and last word, with every label
    /// of `scorer`, from the rows `first.run` made of the words.
    pub(crate) fn run(
        &self,
        spans: &[(usize, usize)],
        words: (&[f32], &[f32]),
        scorer: &Scorer,
        mid: &mut Vec<f32>,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        // An MLP has a ReLU between its layers, one layer has none.
        let floor = if self.last.is_some() { 0.0 } else { f32::NEG_INFINITY };
        self.first.add(spans, words, floor, mid)?;
        let labels = scorer.bias.len();
        let logits = size(logits, spans.len(), labels);
        scorer.rows.apply(mid, self.first.n, spans.len(), Some(&scorer.bias), logits, labels, Mode::Plain);
        finite(logits, "span score")
    }
}

pub(crate) enum PromptHead {
    Mlp(Box<Mlp>),
    Identity,
}

impl PromptHead {
    fn run(
        &self,
        x: &[f32],
        rows: usize,
        mid: &mut Vec<f32>,
        y: &mut Vec<f32>,
        workers: &mut MatrixWorkers,
    ) -> Result<(), String> {
        match self {
            Self::Mlp(head) => head.run(x, rows, mid, y, workers),
            Self::Identity => {
                y.clear();
                y.extend_from_slice(x);
                Ok(())
            }
        }
    }
}

/// Every span of `pairs` with every label of w.prompts, in blocks of SPANS,
/// from the words' rows in w.firsts and w.lasts.
pub(crate) fn span_scores(
    span: &OutputHead,
    pairs: &[(usize, usize)],
    labels: usize,
    w: &mut Work,
) -> Result<Vec<Candidate>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(pairs.len() * labels).map_err(|_| memory(pairs.len() * labels * size_of::<Candidate>()))?;
    let scorer = span.scorer(&w.prompts)?;
    for block in pairs.chunks(SPANS) {
        span.run(block, (&w.firsts, &w.lasts), &scorer, &mut w.mid, &mut w.logits)?;
        for (&(i, j), row) in block.iter().zip(w.logits.chunks_exact(labels)) {
            for (label, &logit) in row.iter().enumerate() {
                out.push(Candidate { start: i, end: j + 1, label, logit, score: sigmoid(logit) });
            }
        }
    }
    Ok(out)
}

pub(crate) enum SpanHead {
    Marker { start: Box<Mlp>, end: Box<Mlp>, span: OutputHead },
    Token { proj_token: Dense, proj_label: Dense, out: Box<Mlp> },
}

/// The buffers of one call.
#[derive(Default)]
pub(crate) struct Work {
    pub(crate) workers: MatrixWorkers,
    pub(crate) x: Vec<f32>,
    pub(crate) projected: Vec<f32>,
    pub(crate) prompts: Vec<f32>,
    pub(crate) mid: Vec<f32>,
    pub(crate) lstm: lstm::Work,
    pub(crate) words: Vec<f32>,
    pub(crate) starts: Vec<f32>,
    pub(crate) ends: Vec<f32>,
    /// PairLayer's rows of the words.
    pub(crate) firsts: Vec<f32>,
    pub(crate) lasts: Vec<f32>,
    pub(crate) spans: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) pairs_i32: Vec<i32>,
}
pub(crate) struct Heads {
    pub(crate) projection: Dense,
    pub(crate) prompt: PromptHead,
    pub(crate) head: SpanHead,
    /// The forward and reverse directions over projected words, h =
    /// hidden / 2 each, bias_ih and bias_hh summed.
    pub(crate) lstm: Lstm,
    pub(crate) raw_lstm: device_support::RawBiLstm,
    pub(crate) spare: Mutex<Vec<lstm::Work>>,
    pub(crate) device_head: Option<turbo::device::gliner::GlinerHead>,
    pub(crate) device_pool: Mutex<Vec<turbo::device::gliner::Work>>,
    pub(crate) heads_device: Device,
    pub(crate) hidden: usize,
}
impl Heads {
    #[cfg(test)]
    pub fn load(c: &Config, ec: &turbo::deberta::Config, bytes: &[u8]) -> Result<Self, String> {
        Self::load_on(c, ec, bytes, Device::Cpu, Precision::Model, Device::Cpu)
    }

    pub fn load_on(
        c: &Config,
        ec: &turbo::deberta::Config,
        bytes: &[u8],
        device: Device,
        precision: Precision,
        heads_device: Device,
    ) -> Result<Self, String> {
        let f = File::parse("gliner heads", bytes).map_err(|e| e.message)?;
        for (name, shape) in c.tensor_shapes(ec)? {
            let t = f.get(&name, Dtype::F32, shape.len()).map_err(|e| e.message)?;
            if t.shape != shape || t.data.as_chunks::<4>().0.iter().any(|v| !f32::from_le_bytes(*v).is_finite()) {
                return Err(format!("gliner {name}: shape or finite-weight validation failed"));
            }
        }
        // Weights are rank 2, biases rank 1; shapes are checked above.
        let tensor = |name: &str| -> Result<(Vec<f32>, Vec<usize>), String> {
            let t = f.get(name, Dtype::F32, if name.contains("bias") { 1 } else { 2 }).map_err(|e| e.message)?;
            Ok((t.f32s(), t.shape.iter().map(|&d| d as usize).collect()))
        };
        let linear = |s: &str| -> Result<Dense, String> {
            let ((w, shape), (b, _)) = (tensor(&format!("{s}.weight"))?, tensor(&format!("{s}.bias"))?);
            Dense::new(&w, b, shape[0], shape[1])
        };
        let last = |s: &str| -> Result<LastLayer, String> {
            let ((w, shape), (b, _)) = (tensor(&format!("{s}.weight"))?, tensor(&format!("{s}.bias"))?);
            LastLayer::new(w, b, shape[0], shape[1])
        };
        let mlp = |s: &str| -> Result<Mlp, String> {
            Ok(Mlp { first: linear(&format!("{s}.0"))?, last: linear(&format!("{s}.3"))? })
        };
        let lstm = |name: &str, suffix: &str| tensor(&format!("rnn.lstm.{name}_l0{suffix}"));
        let direction = |suffix: &str| -> Result<_, String> {
            let ((w, shape), (u, _)) = (lstm("weight_ih", suffix)?, lstm("weight_hh", suffix)?);
            let ((bi, _), (bh, _)) = (lstm("bias_ih", suffix)?, lstm("bias_hh", suffix)?);
            if bi.len() != bh.len() {
                return Err("gliner recurrent shape mismatch".into());
            }
            Ok((w, u, bi.iter().zip(&bh).map(|(a, b)| a + b).collect::<Vec<f32>>(), shape[1]))
        };
        let ((wf, uf, bf, k), (wr, ur, br, _)) = (direction("")?, direction("_reverse")?);
        let dirs =
            [Weights { w: &wf, u: &uf, b: &bf, reverse: false }, Weights { w: &wr, u: &ur, b: &br, reverse: true }];
        let lstm = Lstm::new_at(device, precision, k, c.hidden / 2, &dirs)
            .map_err(|e| format!("gliner recurrent: {}", e.message))?;
        let head = if c.token_level {
            SpanHead::Token {
                proj_token: linear("scorer.proj_token")?,
                proj_label: linear("scorer.proj_label")?,
                out: Box::new(mlp("scorer.out_mlp")?),
            }
        } else {
            let pair = |s: &str| -> Result<PairLayer, String> {
                let ((w, shape), (b, _)) = (tensor(&format!("{s}.weight"))?, tensor(&format!("{s}.bias"))?);
                PairLayer::new(w, b, shape[0], shape[1] / 2)
            };
            let out = "span_rep_layer.span_rep_layer.out_project";
            SpanHead::Marker {
                start: Box::new(mlp("span_rep_layer.span_rep_layer.project_start")?),
                end: Box::new(mlp("span_rep_layer.span_rep_layer.project_end")?),
                span: if c.out_project_mlp {
                    OutputHead { first: pair(&format!("{out}.0"))?, last: Some(last(&format!("{out}.3"))?) }
                } else {
                    OutputHead { first: pair(out)?, last: None }
                },
            }
        };
        let mut loaded = Self {
            projection: linear("token_rep_layer.projection")?,
            prompt: if c.prompt_projection {
                PromptHead::Mlp(Box::new(mlp("prompt_rep_layer")?))
            } else {
                PromptHead::Identity
            },
            head,
            lstm,
            raw_lstm: device_support::RawBiLstm { wf, uf, bf, wr, ur, br },
            spare: Mutex::new(Vec::new()),
            device_head: None,
            device_pool: Mutex::new(Vec::new()),
            heads_device,
            hidden: c.hidden,
        };
        loaded.rebuild_device_head()?;
        Ok(loaded)
    }

    pub(crate) fn apply_hailo_projection(&mut self, bytes: &[u8]) -> Result<(), String> {
        let file = File::parse("GLiNER Hailo projection", bytes).map_err(|e| e.message)?;
        let weight = file.get("weight", Dtype::F32, 2).map_err(|e| e.message)?;
        let bias = file.get("bias", Dtype::F32, 1).map_err(|e| e.message)?;
        let (n, k) = (self.projection.n, self.projection.k);
        if file.iter().count() != 2 || weight.shape != [n as u64, k as u64] || bias.shape != [n as u64] {
            return Err("unexpected calibrated GLiNER projection shape or tensors".into());
        }
        let (w, b) = (weight.f32s(), bias.f32s());
        finite(&w, "calibrated projection weight")?;
        finite(&b, "calibrated projection bias")?;
        self.projection = Dense::new(&w, b, n, k)?;
        self.rebuild_device_head()
    }

    pub(crate) fn lstm_device(&self) -> Device {
        self.lstm.device()
    }

    pub(crate) fn lstm_precision(&self) -> Precision {
        self.lstm.precision()
    }
    /// Every span of at most `max_width` words with every label, in start,
    /// width, label order. `states` holds rows of `width` floats; `prompts`
    /// and `words` index them. The model scores through score_with_work.
    #[cfg(test)]
    pub fn score(
        &self,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
    ) -> Result<Vec<Candidate>, String> {
        self.score_with_work(states, width, prompts, words, max_width, &mut Work::default())
    }

    #[cfg(test)]
    pub(crate) fn score_with_work(
        &self,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
        w: &mut Work,
    ) -> Result<Vec<Candidate>, String> {
        self.score_for(states, width, prompts, words, max_width, None, w)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_for(
        &self,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
        threshold: Option<f32>,
        w: &mut Work,
    ) -> Result<Vec<Candidate>, String> {
        if let Some(dev_head) = &self.device_head {
            return self.score_device(dev_head, states, width, prompts, words, max_width, threshold, w);
        }
        if width != self.projection.k || prompts.iter().chain(words).any(|&i| (i + 1) * width > states.len()) {
            return Err("gliner hidden state layout mismatch".into());
        }
        let (d, labels, n) = (self.hidden, prompts.len(), words.len());
        w.x.clear();
        for &i in prompts.iter().chain(words) {
            w.x.extend_from_slice(&states[i * width..(i + 1) * width]);
        }
        self.projection.run(&w.x, labels + n, &mut w.projected, &mut w.workers)?;
        self.prompt.run(&w.projected[..labels * d], labels, &mut w.mid, &mut w.prompts, &mut w.workers)?;
        let projected = std::mem::take(&mut w.projected);
        let result = self.words(&projected[labels * d..], n, w);
        w.projected = projected;
        result?;
        if matches!(self.head, SpanHead::Token { .. }) {
            let words = std::mem::take(&mut w.words);
            let prompts = std::mem::take(&mut w.prompts);
            return self.score_token(&words, &prompts, max_width, w);
        }
        let SpanHead::Marker { start, end, span } = &self.head else { unreachable!() };
        start.run(&w.words, n, &mut w.mid, &mut w.starts, &mut w.workers)?;
        end.run(&w.words, n, &mut w.mid, &mut w.ends, &mut w.workers)?;
        // out_project reads relu([start, end]).
        w.starts.iter_mut().chain(w.ends.iter_mut()).for_each(|v| *v = v.max(0.0));
        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n.min(i + max_width)).map(move |j| (i, j))).collect();
        span.first.run((&w.starts, &w.ends), n, &mut w.firsts, &mut w.lasts, &mut w.workers)?;
        span_scores(span, &pairs, labels, w)
    }
    pub(crate) fn score_token(
        &self,
        words: &[f32],
        prompts: &[f32],
        max_width: usize,
        w: &mut Work,
    ) -> Result<Vec<Candidate>, String> {
        let SpanHead::Token { proj_token, proj_label, out: output } = &self.head else { unreachable!() };
        let (d, labels, n) = (self.hidden, prompts.len() / self.hidden, words.len() / self.hidden);
        proj_token.run(words, n, &mut w.starts, &mut w.workers)?;
        proj_label.run(prompts, labels, &mut w.ends, &mut w.workers)?;
        w.x.clear();
        for i in 0..n {
            let token = &w.starts[i * 2 * d..(i + 1) * 2 * d];
            for label in 0..labels {
                let prompt = &w.ends[label * 2 * d..(label + 1) * 2 * d];
                w.x.extend_from_slice(&token[..d]);
                w.x.extend_from_slice(&prompt[..d]);
                w.x.extend(token[d..].iter().zip(&prompt[d..]).map(|(a, b)| a * b));
            }
        }
        output.run(&w.x, n * labels, &mut w.mid, &mut w.logits, &mut w.workers)?;
        finite(&w.logits, "token score")?;
        let pair_count = (0..n).map(|start| n.min(start + max_width) - start).sum::<usize>();
        let mut out = Vec::new();
        out.try_reserve_exact(pair_count * labels).map_err(|_| memory(pair_count * labels * size_of::<Candidate>()))?;
        w.spans.clear();
        w.spans.resize(labels, f32::INFINITY);
        for start in 0..n {
            w.spans.fill(f32::INFINITY);
            for end in start..n.min(start + max_width) {
                for label in 0..labels {
                    let start_score = w.logits[(start * labels + label) * 3];
                    let end_score = w.logits[(end * labels + label) * 3 + 1];
                    let inside = &mut w.spans[label];
                    *inside = inside.min(w.logits[(end * labels + label) * 3 + 2]);
                    let logit = start_score.min(end_score).min(*inside);
                    out.push(Candidate { start, end: end + 1, label, logit, score: sigmoid(logit) });
                }
            }
        }
        Ok(out)
    }

    /// The BiLSTM over `n` projected words into w.words [n, hidden]: forward
    /// states in the first half of each row, reverse in the second.
    pub(crate) fn words(&self, x: &[f32], n: usize, w: &mut Work) -> Result<(), String> {
        size(&mut w.words, n, self.hidden);
        if n == 0 {
            return Ok(());
        }
        if self.lstm.device() == Device::Cpu {
            return self
                .lstm
                .run(x, &[n], &mut w.words, &mut w.lstm)
                .map_err(|e| format!("gliner recurrent: {}", e.message));
        }
        let mut lw = self.spare.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        let r = self.lstm.run(x, &[n], &mut w.words, &mut lw).map_err(|e| format!("gliner recurrent: {}", e.message));
        let mut guard = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() < device_support::WORK_POOL_CAP {
            guard.push(lw);
        }
        drop(guard);
        r
    }
}

#[path = "heads_device.rs"]
mod device_support;

#[path = "heads_train.rs"]
mod train_support;

#[cfg(test)]
#[path = "heads_tests.rs"]
mod lstm_tests;

#[cfg(test)]
impl Work {
    pub(crate) fn allocations(&self) -> [(usize, usize); 10] {
        [
            &self.x,
            &self.projected,
            &self.prompts,
            &self.mid,
            &self.words,
            &self.starts,
            &self.ends,
            &self.firsts,
            &self.lasts,
            &self.logits,
        ]
        .map(|v| (v.as_ptr() as usize, v.capacity()))
    }
}
