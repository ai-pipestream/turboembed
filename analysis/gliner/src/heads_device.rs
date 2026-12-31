//! Device-head construction, lock-free pooled workspace leasing, and scoring
//! for [`super::Heads`] through [`turbo::device::gliner::GlinerHead`].

use std::sync::PoisonError;

use turbo::device::Device;
use turbo::device::gliner::{GlinerHead, GlinerWeights, LinearWeights, PromptWeights, SpanWeights, Work as DeviceWork};
use turbo::device::lstm::Weights as LstmWeights;

use super::{Candidate, Dense, Heads, PromptHead, SpanHead, Work, memory, size};

/// Maximum idle device workspaces retained per loaded model, matching the
/// server's `MAX_SESSIONS_PER_MODEL` concurrency ceiling.
pub(crate) const WORK_POOL_CAP: usize = 32;

pub(crate) struct RawBiLstm {
    pub(crate) wf: Vec<f32>,
    pub(crate) uf: Vec<f32>,
    pub(crate) bf: Vec<f32>,
    pub(crate) wr: Vec<f32>,
    pub(crate) ur: Vec<f32>,
    pub(crate) br: Vec<f32>,
}

fn as_linear(d: &Dense) -> LinearWeights<'_> {
    LinearWeights { weight: &d.raw, bias: &d.b, out_dim: d.n, in_dim: d.k }
}

fn fill_span_pairs(pairs_i32: &mut Vec<i32>, n_words: usize, max_width: usize) -> usize {
    pairs_i32.clear();
    for i in 0..n_words {
        for j in i..n_words.min(i.saturating_add(max_width)) {
            pairs_i32.push(i as i32);
            pairs_i32.push(j as i32);
        }
    }
    pairs_i32.len() / 2
}

fn contiguous_rows(prompts: &[usize], words: &[usize]) -> bool {
    prompts.iter().copied().eq(0..prompts.len()) && words.iter().copied().eq(prompts.len()..prompts.len() + words.len())
}

impl Heads {
    pub(crate) fn heads_device(&self) -> Device {
        if self.device_head.is_some() { self.heads_device } else { Device::Cpu }
    }

    pub(crate) fn rebuild_device_head(&mut self) -> Result<(), String> {
        self.device_pool.lock().unwrap_or_else(PoisonError::into_inner).clear();
        if self.heads_device == Device::Cpu {
            self.device_head = None;
            return Ok(());
        }
        let prompt = match &self.prompt {
            PromptHead::Mlp(m) => PromptWeights::Mlp { first: as_linear(&m.first), last: as_linear(&m.last) },
            PromptHead::Identity => PromptWeights::Identity,
        };
        let span = match &self.head {
            SpanHead::Marker { start, end, span } => {
                let pair = &span.first;
                let out_first = LinearWeights { weight: &pair.raw, bias: &pair.b, out_dim: pair.n, in_dim: 2 * pair.d };
                let out_last = span.last.as_ref();
                SpanWeights::Marker {
                    start_first: as_linear(&start.first),
                    start_last: as_linear(&start.last),
                    end_first: as_linear(&end.first),
                    end_last: as_linear(&end.last),
                    out_first,
                    out_last: out_last.map(|l| LinearWeights { weight: &l.raw, bias: &l.b, out_dim: l.n, in_dim: l.k }),
                }
            }
            SpanHead::Token { proj_token, proj_label, out } => SpanWeights::Token {
                proj_token: as_linear(proj_token),
                proj_label: as_linear(proj_label),
                out_first: as_linear(&out.first),
                out_last: as_linear(&out.last),
            },
        };
        let weights = GlinerWeights {
            enc_hidden: self.projection.k,
            hidden: self.hidden,
            projection: as_linear(&self.projection),
            prompt,
            lstm_fwd: LstmWeights { w: &self.raw_lstm.wf, u: &self.raw_lstm.uf, b: &self.raw_lstm.bf, reverse: false },
            lstm_rev: LstmWeights { w: &self.raw_lstm.wr, u: &self.raw_lstm.ur, b: &self.raw_lstm.br, reverse: true },
            span,
        };
        let head =
            GlinerHead::new(self.heads_device, &weights).map_err(|e| format!("gliner device head: {}", e.message))?;
        self.device_head = Some(head);
        Ok(())
    }

    fn with_device_work<R>(&self, f: impl FnOnce(&mut DeviceWork) -> R) -> R {
        let mut dw = self.device_pool.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default();
        let out = f(&mut dw);
        let mut guard = self.device_pool.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.len() < WORK_POOL_CAP {
            guard.push(dw);
        }
        drop(guard);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_device(
        &self,
        dev_head: &GlinerHead,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
        threshold: Option<f32>,
        w: &mut Work,
    ) -> Result<Vec<Candidate>, String> {
        if width != self.projection.k
            || prompts
                .iter()
                .chain(words)
                .any(|&i| i.checked_add(1).and_then(|n| n.checked_mul(width)).is_none_or(|end| end > states.len()))
        {
            return Err("gliner hidden state layout mismatch".into());
        }
        let (labels, n) = (prompts.len(), words.len());
        let rows = labels.checked_add(n).ok_or_else(|| "gliner row count overflow".to_string())?;
        let need = rows.checked_mul(width).ok_or_else(|| "gliner state float count overflow".to_string())?;
        let input_states: &[f32] = if contiguous_rows(prompts, words) && states.len() >= need {
            &states[..need]
        } else {
            w.x.clear();
            w.x.reserve(need);
            for &i in prompts.iter().chain(words) {
                w.x.extend_from_slice(&states[i * width..(i + 1) * width]);
            }
            &w.x
        };
        let num_spans = fill_span_pairs(&mut w.pairs_i32, n, max_width);
        if let Some(thr) = threshold {
            return self.with_device_work(|dw| {
                let compact =
                    dev_head.score_threshold(input_states, labels, n, &w.pairs_i32, thr, dw).map_err(|e| e.message)?;
                let mut ordered = compact.to_vec();
                ordered.sort_unstable_by_key(|c| (c.span_idx, c.label));
                let mut out = Vec::with_capacity(ordered.len());
                for c in ordered {
                    let s_idx = c.span_idx as usize;
                    let start = w.pairs_i32[s_idx * 2] as usize;
                    let end = w.pairs_i32[s_idx * 2 + 1] as usize + 1;
                    out.push(Candidate { start, end, label: c.label as usize, logit: c.logit, score: c.score });
                }
                Ok(out)
            });
        }

        let total = num_spans.checked_mul(labels).ok_or_else(|| "gliner [spans, labels] overflow".to_string())?;
        size(&mut w.logits, num_spans, labels);
        size(&mut w.spans, num_spans, labels);
        self.with_device_work(|dw| {
            dev_head
                .score_all(input_states, labels, n, &w.pairs_i32, &mut w.logits, &mut w.spans, dw)
                .map_err(|e| e.message)
        })?;
        let mut out = Vec::new();
        out.try_reserve_exact(total).map_err(|_| memory(total.saturating_mul(size_of::<Candidate>())))?;
        if labels == 0 {
            return Ok(out);
        }
        for ((&[s, e], l_row), s_row) in
            w.pairs_i32.as_chunks::<2>().0.iter().zip(w.logits.chunks_exact(labels)).zip(w.spans.chunks_exact(labels))
        {
            let (start, end) = (s as usize, e as usize + 1);
            for (label, (&logit, &score)) in l_row.iter().zip(s_row).enumerate() {
                out.push(Candidate { start, end, label, logit, score });
            }
        }
        Ok(out)
    }
}
