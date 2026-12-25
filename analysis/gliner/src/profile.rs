//! Stage-by-stage timing of one packed GLiNER window, for profiling host
//! versus device head placement across encoder backends.

use std::time::Instant;

use turbo::cpu::{Matrix, Mode};

use crate::heads::{OutputHead, PromptHead, SPANS, SpanHead, Work, finite, memory, sigmoid, size};
use crate::{Backend, Candidate, ExtractionSchema, Model, PackedInput, decode};

/// Milliseconds spent in each stage of [`Model::profile_packed`].
///
/// When all head stages execute inside one fused device head op, their combined
/// device execution and logit copy time is reported in `device_heads_ms` while
/// the host stage fields remain `0.0`.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageProfile {
    pub encoder_d2h_ms: f64,
    pub projection_ms: f64,
    pub bilstm_ms: f64,
    pub boundary_mlp_ms: f64,
    pub span_rep_ms: f64,
    pub span_score_ms: f64,
    pub device_heads_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

fn elapsed_ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

impl Model {
    /// Runs and decodes one packed window while timing each stage.
    pub fn profile_packed(
        &self,
        p: &PackedInput,
        schema: &ExtractionSchema,
    ) -> Result<(Vec<Candidate>, StageProfile), String> {
        let total_t = Instant::now();
        p.check(&self.config, self.encoder.config(), schema.labels().len())?;
        let width = self.encoder.config().hidden;

        let enc_t = Instant::now();
        let mut states = Vec::new();
        let (prompts, words): (Vec<usize>, Vec<usize>) = match &self.encoder {
            Backend::Cpu(e) => {
                let h = e.encode(&p.ids, &vec![true; p.ids.len()]).map_err(|e| e.message)?;
                states.extend_from_slice(h.data());
                (p.prompts.clone(), p.words.clone())
            }
            Backend::Table(t, _) => {
                t.states(&[p], &mut states).map_err(|failure| failure.detail)?;
                let (np, nw) = (p.prompts.len(), p.words.len());
                ((0..np).collect(), (np..np + nw).collect())
            }
        };
        let encoder_d2h_ms = elapsed_ms(enc_t);

        let mut prof = StageProfile { encoder_d2h_ms, ..StageProfile::default() };
        let mut w = Work::default();
        let candidates =
            self.heads.score_profiled(&states, width, &prompts, &words, self.config.max_width, &mut w, &mut prof)?;

        let dec_t = Instant::now();
        let decoded = decode(candidates, schema);
        prof.decode_ms = elapsed_ms(dec_t);
        prof.total_ms = elapsed_ms(total_t);
        Ok((decoded, prof))
    }
}

impl crate::heads::Heads {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_profiled(
        &self,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
        w: &mut Work,
        prof: &mut StageProfile,
    ) -> Result<Vec<Candidate>, String> {
        if let Some(candidates) = self.try_score_device_profiled(states, width, prompts, words, max_width, w, prof)? {
            return Ok(candidates);
        }
        if width != self.projection.k || prompts.iter().chain(words).any(|&i| (i + 1) * width > states.len()) {
            return Err("gliner hidden state layout mismatch".into());
        }
        let (d, labels, n) = (self.hidden, prompts.len(), words.len());

        let t = Instant::now();
        w.x.clear();
        for &i in prompts.iter().chain(words) {
            w.x.extend_from_slice(&states[i * width..(i + 1) * width]);
        }
        self.projection.run(&w.x, labels + n, &mut w.projected)?;
        match &self.prompt {
            PromptHead::Mlp(head) => head.run(&w.projected[..labels * d], labels, &mut w.mid, &mut w.prompts)?,
            PromptHead::Identity => {
                w.prompts.clear();
                w.prompts.extend_from_slice(&w.projected[..labels * d]);
            }
        }
        let scorer = Matrix::from_rows(&[&w.prompts], d).map_err(memory)?;
        prof.projection_ms = elapsed_ms(t);

        let t = Instant::now();
        let projected = std::mem::take(&mut w.projected);
        let result = self.words(&projected[labels * d..], n, w);
        w.projected = projected;
        result?;
        prof.bilstm_ms = elapsed_ms(t);

        if matches!(self.head, SpanHead::Token { .. }) {
            let t = Instant::now();
            let words_buf = std::mem::take(&mut w.words);
            let prompts_buf = std::mem::take(&mut w.prompts);
            let out = self.score_token(&words_buf, &prompts_buf, max_width, w)?;
            prof.span_score_ms = elapsed_ms(t);
            return Ok(out);
        }

        let SpanHead::Marker { start, end, span } = &self.head else { unreachable!() };
        let t = Instant::now();
        start.run(&w.words, n, &mut w.mid, &mut w.starts)?;
        end.run(&w.words, n, &mut w.mid, &mut w.ends)?;
        w.starts.iter_mut().chain(w.ends.iter_mut()).for_each(|v| *v = v.max(0.0));
        prof.boundary_mlp_ms = elapsed_ms(t);

        let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i..n.min(i + max_width)).map(move |j| (i, j))).collect();
        let mut out = Vec::new();
        out.try_reserve_exact(pairs.len() * labels)
            .map_err(|_| memory(pairs.len() * labels * size_of::<Candidate>()))?;
        for block in pairs.chunks(SPANS) {
            let t_rep = Instant::now();
            w.x.clear();
            for &(i, j) in block {
                w.x.extend_from_slice(&w.starts[i * d..(i + 1) * d]);
                w.x.extend_from_slice(&w.ends[j * d..(j + 1) * d]);
            }
            match span {
                OutputHead::Mlp(head) => {
                    head.first.run_with_workers(&w.x, block.len(), &mut w.mid, &mut w.workers)?;
                    w.mid.iter_mut().for_each(|v| *v = v.max(0.0));
                    head.last.run_with_workers(&w.mid, block.len(), &mut w.spans, &mut w.workers)?;
                }
                OutputHead::Linear(head) => head.run_with_workers(&w.x, block.len(), &mut w.spans, &mut w.workers)?,
            }
            prof.span_rep_ms += elapsed_ms(t_rep);

            let t_sc = Instant::now();
            let logits = size(&mut w.logits, block.len(), labels);
            scorer.apply(&w.spans, d, block.len(), None, logits, labels, Mode::Plain);
            finite(logits, "span score")?;
            for (&(i, j), row) in block.iter().zip(logits.chunks_exact(labels)) {
                for (label, &logit) in row.iter().enumerate() {
                    out.push(Candidate { start: i, end: j + 1, label, logit, score: sigmoid(logit) });
                }
            }
            prof.span_score_ms += elapsed_ms(t_sc);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_score_device_profiled(
        &self,
        states: &[f32],
        width: usize,
        prompts: &[usize],
        words: &[usize],
        max_width: usize,
        w: &mut Work,
        prof: &mut StageProfile,
    ) -> Result<Option<Vec<Candidate>>, String> {
        let Some(dev_head) = &self.device_head else {
            return Ok(None);
        };
        let t = Instant::now();
        let out = self.score_device(dev_head, states, width, prompts, words, max_width, None, w)?;
        prof.device_heads_ms = elapsed_ms(t);
        Ok(Some(out))
    }
}
