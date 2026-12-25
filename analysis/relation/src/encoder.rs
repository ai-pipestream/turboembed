//! The DeBERTa-v3 encoder that the GLiNER2 and GLiREL heads read (#920).
//! It is either the CPU encoder itself (`turbo::deberta::Encoder`) or a
//! core bundle of the DeBERTa-v2 family on the device that
//! `EncoderOptions` names (cpu, cuda, levelzero), run through the backend
//! table as GLiNER's is (#883).
//!
//! The heads read the encoder's output at a few positions only: each
//! word's first subword and the label markers. [`EncoderStates::states`]
//! gives those rows and nothing else. On a device they are one-token
//! ranges of the range write, so only the rows the heads read come back
//! to the host.
//!
//! A core bundle is loaded once and may carry several sessions
//! ([`DebertaEncoder::open_sessions`]): calls at the same time take a
//! session each, and a call waits only when every session is taken. That
//! wait has no limit unless the host sets a run gate
//! ([`DebertaEncoder::set_run_gate`]), which then decides how long a call
//! waits and when it is refused.

use std::path::Path;

use turbo::bundle::{Bundle, BundleSnapshot, VerifiedWeights};
use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, prepare_core_bundle};
use turbo::deberta::{Config, Encoder};
use turbo::manifest::Family;
use turbo::status::{Error, invalid};
use turbo::turbo_token_range;
use turbo_analysis_embed::Rows;
pub use turbo_analysis_embed::encoder::{Admitted, RunFailure, RunGate};
use turbo_analysis_embed::encoder::{SessionRunStatus, SessionRuns};
pub use turbo_analysis_embed::{Device, EncoderOptions, Precision, SessionPlacement};

mod warm;
pub(crate) use warm::EverySession;

/// An encoder the heads read: its shape, and its output at positions.
pub trait EncoderStates {
    fn config(&self) -> &Config;

    /// The encoder's output over `ids` at each of `at`, in order, into
    /// `out` [at, hidden]. Every position is inside `ids`. A failure says
    /// whether the run was only refused for now (a run gate's `BUSY`).
    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), RunFailure>;
}

impl EncoderStates for Encoder {
    fn config(&self) -> &Config {
        Encoder::config(self)
    }

    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), RunFailure> {
        let hidden = self.encode(ids, &vec![true; ids.len()]).map_err(|e| e.message)?;
        let (data, d) = (hidden.data(), hidden.width());
        out.clear();
        out.extend(at.iter().flat_map(|&p| data[p * d..(p + 1) * d].iter().copied()));
        Ok(())
    }
}

/// The CPU encoder, or a core bundle on a device.
pub enum DebertaEncoder {
    Cpu(Box<Encoder>),
    Table(Box<Table>),
}

impl From<Encoder> for DebertaEncoder {
    fn from(e: Encoder) -> Self {
        DebertaEncoder::Cpu(Box::new(e))
    }
}

/// The sessions on a core bundle, each with its row and ranges kept
/// between calls.
pub struct Table {
    runs: SessionRuns<Run>,
    config: Config,
    model_max_seq: usize,
    execution: turbo_analysis::Execution,
    placement: SessionPlacement,
    compute_dtype: u32,
    lstm_target: (turbo::device::Device, turbo::device::Precision),
    heads_target: turbo::device::Device,
    #[cfg(any(test, feature = "_test-session-run"))]
    fault: warm::Fault,
}

struct Run {
    encoder: turbo_analysis_embed::Encoder,
    rows: Rows,
    ranges: Vec<turbo_token_range>,
}

impl Run {
    /// `ids` as the run's one row and `at` as its one-token ranges. The
    /// caller has checked `ids` against the session's longest sequence.
    fn fill(&mut self, ids: &[u32], at: &[usize]) {
        let ids: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        self.rows.clear();
        let row = self.rows.push(&[&ids]);
        self.ranges.clear();
        self.ranges.extend(at.iter().map(|&p| turbo_token_range { row, start: p as u32, end: p as u32 + 1 }));
    }
}

impl DebertaEncoder {
    /// The FAMILY_DEBERTA_V2 core bundle at `dir` on the device `o` names,
    /// returning structured status errors.
    pub fn open_status(dir: &Path, o: &EncoderOptions) -> Result<DebertaEncoder, Error> {
        Self::open_bundle(&BundleSnapshot::open(dir)?, None, o)
    }

    fn open_bundle(
        snapshot: &BundleSnapshot,
        verified: Option<VerifiedWeights>,
        o: &EncoderOptions,
    ) -> Result<DebertaEncoder, Error> {
        let bundle = snapshot.bundle();
        let model_max_seq = shape(bundle, None).map_err(invalid)?.max_sequence;
        let seq = match (o.max_seq, &bundle.manifest.embed) {
            (0, Some(e)) => e.max_seq,
            (s, _) => s,
        };
        let mut eo = o.clone();
        eo.max_batch = 1;
        eo.max_ranges = seq.max(1);
        let encoder = turbo_analysis_embed::Encoder::open_package_from_bundle(snapshot, &eo, verified)?;
        let info = encoder.info().clone();
        let config = shape(bundle, Some(info.max_seq)).map_err(invalid)?;
        if info.dim as usize != config.hidden {
            return Err(invalid(format!("DeBERTa encoder bundle: vectors of {}, hidden {}", info.dim, config.hidden)));
        }
        let lstm_target = encoder.device_lstm_target();
        let heads_target = encoder.device_heads_target();
        let run = Run { encoder, rows: Rows::new(info.max_seq, 0), ranges: Vec::new() };
        let execution = info.execution;
        let placement = info.placement;
        let compute_dtype = info.compute_dtype;
        Ok(DebertaEncoder::Table(Box::new(Table {
            runs: SessionRuns::new(run),
            config,
            model_max_seq,
            execution,
            placement,
            compute_dtype,
            lstm_target,
            heads_target,
            #[cfg(any(test, feature = "_test-session-run"))]
            fault: warm::Fault::default(),
        })))
    }

    /// Sessions on the core bundle, so that `sessions` calls encode at
    /// the same time; each one more is a session on the loaded bundle, its
    /// weights loaded once. The CPU encoder itself holds no session and
    /// runs any number of calls at once, so nothing changes for it. A
    /// failure leaves the sessions made so far.
    pub fn open_sessions(&mut self, sessions: u32) -> Result<(), Error> {
        let DebertaEncoder::Table(t) = self else { return Ok(()) };
        while t.runs.len() < sessions as usize {
            let encoder = t.runs.with_run(|run| run.encoder.sibling())?;
            let rows = Rows::new(encoder.info().max_seq, 0);
            t.runs.push(Run { encoder, rows, ranges: Vec::new() });
        }
        Ok(())
    }

    /// `gate` in front of every call's run on the core bundle from now
    /// on: a call asks it for leave before it takes a session, and its
    /// refusal is the call's error. The warming pass asks no gate. The
    /// CPU encoder itself holds no session, so nothing changes for it.
    pub fn set_run_gate(&mut self, gate: std::sync::Arc<dyn RunGate>) {
        if let DebertaEncoder::Table(t) = self {
            t.runs.set_gate(gate);
        }
    }

    /// The FAMILY_DEBERTA_V2 core bundle at `dir` on the device `o` names.
    /// A run is one row of up to the session's max_seq tokens, and a range
    /// is one token, so up to that many come back. The encoder's shape is
    /// given as the CPU encoder takes it, with the session's longest
    /// sequence.
    pub fn open(dir: &Path, o: &EncoderOptions) -> Result<DebertaEncoder, String> {
        Self::open_status(dir, o).map_err(|e| e.to_string())
    }

    /// [`open_status`](Self::open_status), bound to `package` and optionally `seal`.
    pub fn open_bound_status(
        package: &Path,
        dir: &Path,
        seal: Option<&Path>,
        o: &EncoderOptions,
    ) -> Result<DebertaEncoder, Error> {
        let (_, bundle, verified) = prepare_core_bundle(package, dir, seal)?;
        Self::open_bundle(&bundle, verified, o)
    }

    /// [`open`](Self::open), bound to the DeBERTa package a checkpoint's
    /// heads were converted with (`turbo-bundle deberta-convert`): the
    /// package is checked as `PackageManifest::load` checks it, and the
    /// bundle's weights must be the package's, tensor for tensor, so the
    /// heads read the encoder they were trained over.
    pub fn open_bound(package: &Path, dir: &Path, o: &EncoderOptions) -> Result<DebertaEncoder, String> {
        Self::open_bound_status(package, dir, None, o).map_err(|e| e.to_string())
    }

    /// Open the embedded sealed core encoder bundle (`encoder-bundle/`) inside
    /// `package_root`, bound to `encoder/` and `encoder-seal.json`.
    pub fn open_package_on(package_root: &Path, o: &EncoderOptions) -> Result<DebertaEncoder, Error> {
        Self::open_bound_status(
            &package_root.join(ENCODER_SUBDIR),
            &package_root.join(CORE_BUNDLE_SUBDIR),
            Some(&package_root.join(ENCODER_SEAL_FILE)),
            o,
        )
    }

    /// The CPU encoder itself on the same bundle's safetensors weights, its
    /// longest sequence the bundle's max_seq: the path the device is held
    /// to, from the one bundle.
    pub fn open_cpu(dir: &Path) -> Result<DebertaEncoder, String> {
        let bundle = Bundle::open(dir).map_err(|e| e.message)?;
        let config = shape(&bundle, None)?;
        let a = bundle.manifest.artifacts.iter().find(|a| a.format == turbo::manifest::Format::Safetensors);
        let file = a.and_then(|a| a.files.first()).ok_or("DeBERTa encoder bundle: no safetensors artifact")?;
        let bytes = bundle.read_verified(file).map_err(|e| e.message)?;
        Encoder::from_safetensors(config, &bytes).map(DebertaEncoder::from).map_err(|e| e.message)
    }

    /// Where the encoder runs: None for the CPU encoder itself, else the
    /// backend, device and precision of its session.
    pub fn execution(&self) -> Option<&turbo_analysis::Execution> {
        match self {
            DebertaEncoder::Cpu(_) => None,
            DebertaEncoder::Table(t) => Some(&t.execution),
        }
    }

    /// Session compute dtype (`TURBO_DTYPE_*`), or None for the CPU encoder.
    pub fn compute_dtype(&self) -> Option<u32> {
        match self {
            DebertaEncoder::Cpu(_) => None,
            DebertaEncoder::Table(t) => Some(t.compute_dtype),
        }
    }

    #[cfg(feature = "_test-session-run")]
    pub(crate) fn with_encoder_run_for_test(&self, execute: impl FnOnce()) {
        match self {
            Self::Table(table) => table.runs.with_admitted_run(|_, _| execute()).expect("leave to take a run"),
            Self::Cpu(_) => panic!("test requires a core encoder session"),
        }
    }

    /// Every encoder run from now on fails with `code`, or runs again.
    #[cfg(feature = "_test-session-run")]
    pub(crate) fn fail_encoder_for_test(&self, code: Option<i32>) {
        match self {
            Self::Table(table) => table.fault.set(code.map(|code| (0, code))),
            Self::Cpu(_) => panic!("test requires a core encoder session"),
        }
    }

    /// Activity and poison state of the core encoder sessions as one:
    /// active when any session runs, poisoned when any is. A native CPU
    /// encoder returns `None`.
    pub fn session_status(&self) -> Option<SessionRunStatus> {
        match self {
            Self::Cpu(_) => None,
            Self::Table(t) => Some(t.runs.status()),
        }
    }

    /// Activity and poison state of each core encoder session; none for a
    /// native CPU encoder.
    pub fn session_statuses(&self) -> Vec<SessionRunStatus> {
        match self {
            Self::Cpu(_) => Vec::new(),
            Self::Table(t) => t.runs.statuses().collect(),
        }
    }

    /// The model/package's declared maximum sequence length before session overrides.
    pub fn model_max_seq(&self) -> usize {
        match self {
            DebertaEncoder::Cpu(e) => e.config().max_sequence,
            DebertaEncoder::Table(t) => t.model_max_seq,
        }
    }

    /// Full runtime and session placement read back after opening the encoder.
    pub fn session_placement(&self) -> Option<&SessionPlacement> {
        match self {
            DebertaEncoder::Cpu(_) => None,
            DebertaEncoder::Table(t) => Some(&t.placement),
        }
    }

    /// Placement and precision for a word-level BiLSTM beside this encoder.
    pub fn lstm_target(&self) -> (turbo::device::Device, turbo::device::Precision) {
        match self {
            DebertaEncoder::Cpu(_) => (turbo::device::Device::Cpu, turbo::device::Precision::Model),
            DebertaEncoder::Table(t) => t.lstm_target,
        }
    }

    /// Placement for a span or relation device head op beside this encoder.
    pub fn heads_target(&self) -> turbo::device::Device {
        match self {
            DebertaEncoder::Cpu(_) => turbo::device::Device::Cpu,
            DebertaEncoder::Table(t) => t.heads_target,
        }
    }
}

/// A FAMILY_DEBERTA_V2 bundle's shape as the CPU encoder takes it, its
/// longest sequence `max_seq` (else the bundle's) within its positions.
fn shape(bundle: &Bundle, max_seq: Option<u32>) -> Result<Config, String> {
    let a = bundle.manifest.architecture.as_ref().ok_or("DeBERTa encoder bundle: no architecture")?;
    let Some(r) = a.relative.as_ref().filter(|_| a.family == Family::DebertaV2) else {
        return Err("DeBERTa encoder bundle: the family is not FAMILY_DEBERTA_V2".into());
    };
    let seq = max_seq.or(bundle.manifest.embed.as_ref().map(|e| e.max_seq)).unwrap_or(a.max_positions);
    Ok(Config {
        hidden: a.hidden as usize,
        intermediate: a.intermediate as usize,
        heads: a.heads as usize,
        layers: a.layers as usize,
        vocabulary: a.vocab_size as usize,
        max_sequence: seq.min(a.max_positions) as usize,
        position_buckets: r.position_buckets as usize,
        max_relative_positions: r.max_relative_positions as usize,
        layer_norm_eps: a.layer_norm_eps,
    })
}

impl EncoderStates for DebertaEncoder {
    fn config(&self) -> &Config {
        match self {
            DebertaEncoder::Cpu(e) => e.config(),
            DebertaEncoder::Table(t) => &t.config,
        }
    }

    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), RunFailure> {
        let t = match self {
            DebertaEncoder::Cpu(e) => return EncoderStates::states(&**e, ids, at, out),
            DebertaEncoder::Table(t) => t,
        };
        if ids.len() > t.config.max_sequence {
            let over = format!("DeBERTa encoder bundle: {} tokens over max_seq {}", ids.len(), t.config.max_sequence);
            return Err(over.into());
        }
        if at.is_empty() {
            out.clear();
            return Ok(());
        }
        let ran = t.runs.with_admitted_run(|run, ran| {
            run.fill(ids, at);
            let encoded = t.encode(run, out);
            ran(encoded.is_ok());
            encoded.map_err(|e| e.message)?;
            if out.len() != at.len() * t.config.hidden {
                return Err(String::from("DeBERTa encoder bundle: the run returned the wrong number of states"));
            }
            Ok(())
        });
        Ok(ran.map_err(|refused| RunFailure::refused("DeBERTa encoder bundle", &refused))??)
    }
}

#[cfg(test)]
#[path = "encoder_tests.rs"]
mod tests;
