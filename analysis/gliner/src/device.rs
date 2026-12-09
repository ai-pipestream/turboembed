//! GLiNER's encoder through the backend table (#883): a core bundle of the
//! DeBERTa-v2 family, on the device `EncoderOptions` names, cpu, cuda or
//! levelzero. Only the rows the heads read come back: a one-token range at
//! each entity marker and each word's first subword, through the range
//! write, as SaT reads its tokens. A range of one token is that token's
//! state, unnormalized.

use turbo::bundle::{BundleSnapshot, VerifiedWeights};
use turbo::manifest::Family;
use turbo::turbo_token_range;
use turbo_analysis_embed::encoder::{SessionRun, SessionRunStatus};
use turbo_analysis_embed::{Encoder, EncoderOptions, Rows, SessionPlacement};

use crate::{
    PackedInput,
    schema::{MAX_LABELS, MAX_TOKENS},
};

/// One session on the bundle, its row and ranges kept between calls.
pub(crate) struct Table {
    run: SessionRun<Run>,
    width: usize,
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
}

struct Run {
    encoder: Encoder,
    rows: Rows,
    ranges: Vec<turbo_token_range>,
}

impl Table {
    #[cfg(feature = "_test-session-run")]
    pub(crate) fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        self.run.with_run(|_| execute());
    }

    pub(crate) fn session_status(&self) -> SessionRunStatus {
        self.run.status()
    }

    /// The captured bundle on the device `o` names, one row a run of up to
    /// the bundle's max_seq tokens, and the encoder's shape as the CPU
    /// encoder takes it, its longest sequence the session's.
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
        eo.max_batch = 1;
        // A range a prompt or word, each a token of the one row: at most
        // the row's tokens.
        let seq = match (o.max_seq, &bundle.manifest.embed) {
            (0, Some(e)) => e.max_seq,
            (s, _) => s,
        };
        eo.max_ranges = ((MAX_LABELS + MAX_TOKENS) as u32).min(seq.max(1));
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
        let run = Run { encoder, rows, ranges: Vec::new() };
        let execution = info.execution;
        let placement = info.placement;
        let compute_dtype = info.compute_dtype;
        let model_max_seq = info.model_max_seq.min(a.max_positions) as usize;
        Ok((
            Table {
                run: SessionRun::new(run),
                artifact_sha256,
                width: config.hidden,
                model_max_seq,
                execution,
                placement,
                compute_dtype,
                lstm_target,
            },
            config,
        ))
    }

    /// The states of `p`'s prompts then its words into `out`, [prompts +
    /// words, hidden], in that order.
    pub(crate) fn states(&self, p: &PackedInput, out: &mut Vec<f32>) -> Result<(), String> {
        self.run.with_run(|run| {
            let ids: Vec<i32> = p.ids.iter().map(|&i| i as i32).collect();
            run.rows.clear();
            let row = run.rows.push(&[&ids]);
            run.ranges.clear();
            for &at in p.prompts.iter().chain(&p.words) {
                run.ranges.push(turbo_token_range { row, start: at as u32, end: at as u32 + 1 });
            }
            run.encoder.run_ranges(&run.rows, &run.ranges, out).map_err(|e| e.message)?;
            if out.len() != run.ranges.len() * self.width {
                return Err("gliner encoder bundle: the run returned the wrong number of states".into());
            }
            Ok(())
        })
    }
}
