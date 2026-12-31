//! GLiNER's encoder through the backend table (#883): a core bundle of the
//! DeBERTa-v2 family, on the device `EncoderOptions` names, cpu, cuda or
//! levelzero. Only the rows the heads read come back: a one-token range at
//! each entity marker and each word's first subword, through the range
//! write, as SaT reads its tokens. A range of one token is that token's
//! state, unnormalized.
//!
//! The bundle is loaded once and may carry several sessions, a run each
//! (`sessions`): calls at the same time take a session each, and a call
//! waits only when every session is taken. That wait has no limit unless
//! the host sets a run gate, which then decides how long a call waits and
//! when it is refused. A session takes up to `max_batch` rows a run, so
//! the windows of a long document go through the encoder together.

use turbo::bundle::{BundleSnapshot, VerifiedWeights};
use turbo::manifest::Family;
use turbo::turbo_token_range;
use turbo_analysis_embed::encoder::{RANGE_PER_TOKEN, RunFailure, RunGate, SessionRunStatus, SessionRuns};
use turbo_analysis_embed::{Encoder, EncoderOptions, Rows, SessionPlacement};

use crate::{
    PackedInput,
    schema::{MAX_LABELS, MAX_TOKENS},
};

/// The sessions on the bundle, each with its rows and ranges kept between
/// calls.
pub(crate) struct Table {
    runs: SessionRuns<Run>,
    width: usize,
    /// Rows a session takes in one run.
    max_batch: usize,
    pub(crate) artifact_sha256: String,
    /// Model/package declared max sequence length before session overrides.
    pub(crate) model_max_seq: usize,
    /// Backend, device and precision the session runs at.
    pub(crate) execution: turbo_analysis::Execution,
    /// Runtime and session placement read back from the open session.
    pub(crate) placement: SessionPlacement,
    /// Session compute dtype, `TURBO_DTYPE_*`.
    pub(crate) compute_dtype: u32,
    /// Placement and precision for the word-level BiLSTM beside this session.
    pub(crate) lstm_target: (turbo::device::Device, turbo::device::Precision),
    /// Placement for the GLiNER projection, boundary, and span-scoring heads.
    pub(crate) heads_target: turbo::device::Device,
    /// Test only: how many more runs succeed before every later one fails
    /// with a status.
    #[cfg(any(test, feature = "_test-session-run"))]
    fault: std::sync::Mutex<Option<(usize, i32)>>,
}

struct Run {
    encoder: Encoder,
    rows: Rows,
    ranges: Vec<turbo_token_range>,
}

impl Table {
    #[cfg(feature = "_test-session-run")]
    pub(crate) fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        self.runs.with_admitted_run(|_, _| execute()).expect("leave to take a run");
    }

    /// Every encoder run from now on fails with `code`, or runs again.
    #[cfg(feature = "_test-session-run")]
    pub(crate) fn fail_encoder_for_test(&self, code: Option<i32>) {
        *self.fault.lock().unwrap() = code.map(|code| (0, code));
    }

    /// `gate` in front of every call's run from now on (`RunGate`).
    pub(crate) fn set_run_gate(&mut self, gate: std::sync::Arc<dyn RunGate>) {
        self.runs.set_gate(gate);
    }

    pub(crate) fn session_status(&self) -> SessionRunStatus {
        self.runs.status()
    }

    pub(crate) fn session_statuses(&self) -> Vec<SessionRunStatus> {
        self.runs.statuses().collect()
    }

    /// Rows a session takes in one run: the windows one call encodes
    /// together.
    pub(crate) fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Sessions on the bundle, so that `sessions` calls encode at the same
    /// time: each one more is a session on the loaded model, made as the
    /// first was. A failure leaves the sessions made so far.
    pub(crate) fn open_sessions(&mut self, sessions: u32) -> Result<(), turbo::status::Error> {
        while self.runs.len() < sessions as usize {
            let encoder = self.runs.with_run(|run| run.encoder.sibling())?;
            let rows = Rows::new(encoder.info().max_seq, 0);
            self.runs.push(Run { encoder, rows, ranges: Vec::new() });
        }
        Ok(())
    }

    /// The captured bundle on the device `o` names, a run of up to
    /// `o.max_batch` rows (0 is one row) of up to `o.max_seq` tokens (0 is
    /// the loaded artifact's), and the encoder's shape as the CPU encoder
    /// takes it, its longest sequence the session's. The core refuses a
    /// `max_batch` or `max_seq` over the artifact's.
    pub(crate) fn open(
        snapshot: &BundleSnapshot,
        o: &EncoderOptions,
        verified: Option<VerifiedWeights>,
    ) -> Result<(Table, turbo::deberta::Config), turbo::status::Error> {
        use turbo::status::{Error, invalid};
        let bundle = snapshot.bundle();
        let a =
            bundle.manifest.architecture.as_ref().ok_or_else(|| invalid("gliner encoder bundle: no architecture"))?;
        let relative = a.relative.as_ref().filter(|_| a.family == Family::DebertaV2);
        let Some(r) = relative else {
            return Err(invalid("gliner encoder bundle: the family is not FAMILY_DEBERTA_V2"));
        };
        let mut eo = o.clone();
        eo.max_batch = o.max_batch.max(1);
        // A range a prompt or word, each a token of its row: at most the
        // row's tokens, for each row of a run. With no max_seq asked for
        // the window is the artifact's, and a HEF's is shorter than the
        // bundle's.
        eo.max_ranges = match o.max_seq {
            0 => RANGE_PER_TOKEN,
            seq => ((MAX_LABELS + MAX_TOKENS) as u32).min(seq).saturating_mul(eo.max_batch),
        };
        let encoder = Encoder::open_package_from_bundle(snapshot, &eo, verified)?;
        let info = encoder.info().clone();
        let artifact_sha256 = turbo::backend::cstr(&encoder.model_info().artifact_sha256);
        let config = turbo::deberta::Config {
            hidden: a.hidden as usize,
            intermediate: a.intermediate as usize,
            heads: a.heads as usize,
            layers: a.layers as usize,
            vocabulary: a.vocab_size as usize,
            max_sequence: info.max_seq.min(a.max_positions) as usize,
            position_buckets: r.position_buckets as usize,
            max_relative_positions: r.max_relative_positions as usize,
            layer_norm_eps: a.layer_norm_eps,
        };
        if info.dim as usize != config.hidden {
            return Err(Error::new(
                turbo::status::BUNDLE_INVALID,
                format!("gliner encoder bundle: vectors of {}, hidden {}", info.dim, config.hidden),
            ));
        }
        let rows = Rows::new(info.max_seq, 0);
        let lstm_target = encoder.device_lstm_target();
        let heads_target = encoder.device_heads_target();
        let run = Run { encoder, rows, ranges: Vec::new() };
        let execution = info.execution;
        let placement = info.placement;
        let compute_dtype = info.compute_dtype;
        let model_max_seq = info.model_max_seq.min(a.max_positions) as usize;
        Ok((
            Table {
                runs: SessionRuns::new(run),
                artifact_sha256,
                width: config.hidden,
                max_batch: info.max_batch.max(1) as usize,
                model_max_seq,
                execution,
                placement,
                compute_dtype,
                lstm_target,
                heads_target,
                #[cfg(any(test, feature = "_test-session-run"))]
                fault: Default::default(),
            },
            config,
        ))
    }

    /// The states of each of `packed`'s prompts then its words into `out`,
    /// one input after another, [prompts + words, hidden] each, from one
    /// run of a row an input. At most `max_batch` inputs. A row longer
    /// than the session stride is an error before this call changes the
    /// run or `out`, and so is a run gate's refusal, which says whether
    /// it was only for now.
    pub(crate) fn states(&self, packed: &[&PackedInput], out: &mut Vec<f32>) -> Result<(), RunFailure> {
        if packed.len() > self.max_batch {
            let over = format!("gliner encoder bundle: {} rows over max_batch {}", packed.len(), self.max_batch);
            return Err(over.into());
        }
        let ran = self.runs.with_admitted_run(|run, ran| {
            fill(run, packed)?;
            let encoded = self.encode(run, out);
            ran(encoded.is_ok());
            encoded.map_err(|e| e.message)?;
            if out.len() != run.ranges.len() * self.width {
                return Err(String::from("gliner encoder bundle: the run returned the wrong number of states"));
            }
            Ok(())
        });
        Ok(ran.map_err(|refused| RunFailure::refused("gliner encoder bundle", &refused))??)
    }

    /// The states of `p`'s prompts then its words, as [`states`](Self::states)
    /// gives them, from one run of `p` on every session, each session
    /// once in every frame it has, a failed run keeping the core's status:
    /// what a session sets up on its first run happens here, before any
    /// call takes it.
    pub(crate) fn warm(&self, p: &PackedInput) -> Result<Vec<f32>, turbo::status::Error> {
        use turbo::status::{Error, INTERNAL};
        let mut out = Vec::new();
        self.runs.with_every_run(|run| {
            fill(run, &[p]).map_err(|m| Error::new(INTERNAL, m))?;
            for width in run.encoder.warm_widths(run.rows.seq())? {
                run.rows.widen(width);
                self.encode(run, &mut out)?;
            }
            if out.len() != run.ranges.len() * self.width {
                return Err(Error::new(INTERNAL, "gliner encoder bundle: the run returned the wrong number of states"));
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// `run`'s rows and ranges through its session into `out`.
    fn encode(&self, run: &mut Run, out: &mut Vec<f32>) -> Result<(), turbo::status::Error> {
        #[cfg(any(test, feature = "_test-session-run"))]
        if let Some((left, code)) = self.fault.lock().unwrap().as_mut() {
            if *left == 0 {
                return Err(turbo::status::Error::new(*code, "an injected run failure"));
            }
            *left -= 1;
        }
        run.encoder.run_ranges(&run.rows, &run.ranges, out)
    }
}

/// `packed` as the rows and ranges of `run`, a row each: the prompts' and
/// words' one-token ranges. A row longer than the session stride is an
/// error before `run` changes.
fn fill(run: &mut Run, packed: &[&PackedInput]) -> Result<(), String> {
    // `Rows::push` panics only when a row is longer than its stride, so a
    // row of exactly that length is accepted.
    let stride = run.encoder.info().max_seq as usize;
    for p in packed {
        if p.ids.len() > stride {
            return Err(format!("gliner encoder bundle: {} tokens over max_seq {stride}", p.ids.len()));
        }
    }
    run.rows.clear();
    run.ranges.clear();
    let mut ids: Vec<i32> = Vec::new();
    for p in packed {
        ids.clear();
        ids.extend(p.ids.iter().map(|&i| i as i32));
        let row = run.rows.push(&[&ids]);
        for &at in p.prompts.iter().chain(&p.words) {
            run.ranges.push(turbo_token_range { row, start: at as u32, end: at as u32 + 1 });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "device_tests.rs"]
mod tests;
