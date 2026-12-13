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
//! session each, and a call waits only when every session is taken.

use std::path::Path;

use turbo::bundle::{Bundle, BundleSnapshot, VerifiedWeights};
use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SEAL_FILE, ENCODER_SUBDIR, prepare_core_bundle};
use turbo::deberta::{Config, Encoder};
use turbo::manifest::Family;
use turbo::status::{Error, invalid};
use turbo::turbo_token_range;
use turbo_analysis_embed::Rows;
use turbo_analysis_embed::encoder::{SessionRunStatus, SessionRuns};
pub use turbo_analysis_embed::{Device, EncoderOptions, Precision, SessionPlacement};

/// An encoder the heads read: its shape, and its output at positions.
pub trait EncoderStates {
    fn config(&self) -> &Config;

    /// The encoder's output over `ids` at each of `at`, in order, into
    /// `out` [at, hidden]. Every position is inside `ids`.
    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), String>;
}

impl EncoderStates for Encoder {
    fn config(&self) -> &Config {
        Encoder::config(self)
    }

    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), String> {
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
            Self::Table(table) => table.runs.with_run(|_| execute()),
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

    /// One run of `ids`, its first token's state, on every session of a
    /// core bundle, each session once, a failed run keeping the core's
    /// status: what a session sets up on its first run happens here,
    /// before any call takes it. Nothing for the CPU encoder itself, which
    /// holds no session.
    pub fn warm(&self, ids: &[u32]) -> Result<(), Error> {
        let DebertaEncoder::Table(t) = self else { return Ok(()) };
        if ids.is_empty() || ids.len() > t.config.max_sequence {
            let msg = format!("DeBERTa encoder warm: {} tokens, 1..={}", ids.len(), t.config.max_sequence);
            return Err(Error::new(turbo::status::INTERNAL, msg));
        }
        let mut out = Vec::new();
        t.runs.with_every_run(|run| {
            run.fill(ids, &[0]);
            run.encoder.run_ranges(&run.rows, &run.ranges, &mut out)
        })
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

    fn states(&self, ids: &[u32], at: &[usize], out: &mut Vec<f32>) -> Result<(), String> {
        let t = match self {
            DebertaEncoder::Cpu(e) => return EncoderStates::states(&**e, ids, at, out),
            DebertaEncoder::Table(t) => t,
        };
        if ids.len() > t.config.max_sequence {
            return Err(format!("DeBERTa encoder bundle: {} tokens over max_seq {}", ids.len(), t.config.max_sequence));
        }
        if at.is_empty() {
            out.clear();
            return Ok(());
        }
        t.runs.with_run(|run| {
            run.fill(ids, at);
            run.encoder.run_ranges(&run.rows, &run.ranges, out).map_err(|e| e.message)?;
            if out.len() != at.len() * t.config.hidden {
                return Err("DeBERTa encoder bundle: the run returned the wrong number of states".into());
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use turbo_scratch::Scratch;

    #[test]
    fn checked_relation_encoder_uses_verified_snapshot() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
        let scratch = Scratch::at(std::env::temp_dir().join(format!("turbo-relation-snapshot-{}", std::process::id())));
        let dir = scratch.join("bundle");
        let fixture = Bundle::open(&source).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        for file in &fixture.manifest.files {
            let destination = dir.join(&file.path);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::copy(source.join(&file.path), destination).unwrap();
        }
        std::fs::copy(source.join("manifest.json"), dir.join("manifest.json")).unwrap();
        let options = EncoderOptions { device: Device::Cpu, ..Default::default() };
        let reference = DebertaEncoder::open_status(&dir, &options).unwrap();
        let native = scratch.join("encoder");
        let weights = std::fs::read(dir.join("weights/model.safetensors")).unwrap();
        let provenance = ("turboembed/tiny-deberta", "1".repeat(40), "Apache-2.0");
        turbo_bundle::deberta::write_package(
            reference.config().clone(),
            &weights,
            "",
            (provenance.0, &provenance.1, provenance.2),
            &native,
        )
        .unwrap();
        let (_, bundle, verified) = prepare_core_bundle(&native, &dir, None).unwrap();
        assert!(verified.is_some());
        std::fs::remove_file(dir.join("manifest.json")).unwrap();
        std::fs::remove_file(dir.join("weights/model.safetensors")).unwrap();
        let loaded = DebertaEncoder::open_bundle(&bundle, verified, &options).unwrap();
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        reference.states(&[1, 2], &[0, 1], &mut expected).unwrap();
        loaded.states(&[1, 2], &[0, 1], &mut actual).unwrap();
        assert!(!expected.is_empty());
        assert_eq!(actual, expected);
    }

    /// Two sessions on one core bundle (#2915): a call encodes while the
    /// first session is held, and reads what the first session reads.
    #[test]
    fn a_second_session_encodes_while_the_first_is_held() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
        let options = EncoderOptions { device: Device::Cpu, cpu_threads: 1, ..Default::default() };
        let mut encoder = DebertaEncoder::open_status(&dir, &options).unwrap();
        let (ids, at) = ([101u32, 2023, 2003, 102], [0usize, 2]);
        let mut alone = Vec::new();
        encoder.states(&ids, &at, &mut alone).unwrap();
        assert_eq!(encoder.session_statuses().len(), 1);
        encoder.open_sessions(2).unwrap();
        assert_eq!(encoder.session_statuses().len(), 2);

        let DebertaEncoder::Table(table) = &encoder else { panic!("a core bundle") };
        let (inside, is_inside) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let beside = std::thread::scope(|scope| {
            scope.spawn(move || {
                table.runs.with_run(|_| {
                    inside.send(()).unwrap();
                    released.recv().unwrap();
                })
            });
            is_inside.recv().unwrap();
            assert_eq!(encoder.session_status(), Some(SessionRunStatus { active: true, poisoned: false }));
            let (done, is_done) = std::sync::mpsc::channel();
            let encoder = &encoder;
            scope.spawn(move || {
                let mut beside = Vec::new();
                encoder.states(&ids, &at, &mut beside).unwrap();
                done.send(beside).unwrap();
            });
            // A call that waits for the held session fails here, not hangs.
            let beside = is_done.recv_timeout(std::time::Duration::from_secs(120));
            release.send(()).unwrap();
            beside.expect("the second session is idle")
        });
        assert_eq!(beside, alone);
        assert!(encoder.session_statuses().iter().all(|s| !s.active && !s.poisoned));
    }

    /// `max_seq` below the bundle's is the session's longest row. Over the
    /// bundle's is refused. A relation session stays one row when
    /// `max_batch` is larger: the server refuses that request before load.
    #[test]
    fn a_lower_max_seq_is_the_session_and_over_the_bundle_is_refused() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
        let over = EncoderOptions { max_seq: 129, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
        let Err(e) = DebertaEncoder::open_status(&dir, &over) else { panic!("max_seq over the bundle") };
        assert_eq!((e.code, e.field), (turbo::status::UNSUPPORTED_OPTION, 2), "{e}");
        assert!(e.message.contains("max_seq 129 is over the model's 128"), "{e}");

        let lower =
            EncoderOptions { max_batch: 4, max_seq: 16, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
        let mut encoder = DebertaEncoder::open_status(&dir, &lower).unwrap();
        assert_eq!(encoder.config().max_sequence, 16);
        assert_eq!(encoder.model_max_seq(), 128);
        encoder.open_sessions(2).unwrap();
        assert_eq!(encoder.session_statuses().len(), 2);
        let mut out = Vec::new();
        encoder.states(&[101, 2003, 102], &[0, 2], &mut out).unwrap();
        assert_eq!(out.len(), 2 * encoder.config().hidden);
        let too_long = vec![101u32; 17];
        let err = encoder.states(&too_long, &[0], &mut out).unwrap_err();
        assert!(err.contains("17 tokens over max_seq 16"), "{err}");
    }

    /// A row of exactly `max_sequence` is accepted. One token past it is
    /// refused before the empty-position return, so that input is not a
    /// success and the caller's buffer stays. The CPU encoder refuses the
    /// same input through its own sequence check.
    #[test]
    fn over_long_ids_with_no_positions_are_refused() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/tiny-deberta-bundle");
        let options = EncoderOptions { max_seq: 16, device: Device::Cpu, cpu_threads: 1, ..Default::default() };
        let encoder = DebertaEncoder::open_status(&dir, &options).unwrap();
        let exact = vec![101u32; 16];
        let mut out = Vec::new();
        encoder.states(&exact, &[15], &mut out).unwrap();
        assert_eq!(out.len(), encoder.config().hidden);
        let before = match &encoder {
            DebertaEncoder::Table(t) => t.runs.with_run(|run| (run.rows.len(), run.ranges.clone())),
            DebertaEncoder::Cpu(_) => panic!("a core bundle"),
        };

        let mut kept = vec![3.5f32, 4.5];
        let too_long = vec![101u32; 17];
        let err = encoder.states(&too_long, &[], &mut kept).unwrap_err();
        assert!(err.contains("17 tokens over max_seq 16"), "{err}");
        assert_eq!(kept, vec![3.5, 4.5], "a refusal leaves the caller's buffer");
        let after = match &encoder {
            DebertaEncoder::Table(t) => t.runs.with_run(|run| (run.rows.len(), run.ranges.clone())),
            DebertaEncoder::Cpu(_) => panic!("a core bundle"),
        };
        assert_eq!(after, before, "the run stays");

        let mut again = Vec::new();
        encoder.states(&[101, 2003, 102], &[0, 2], &mut again).unwrap();
        let fresh = DebertaEncoder::open_status(&dir, &options).unwrap();
        let mut alone = Vec::new();
        fresh.states(&[101, 2003, 102], &[0, 2], &mut alone).unwrap();
        assert_eq!(again, alone, "a valid call after a refusal matches a fresh encoder");

        let cpu = DebertaEncoder::open_cpu(&dir).unwrap();
        let limit = cpu.config().max_sequence;
        assert_eq!(limit, 128);
        let mut cpu_kept = vec![1.0f32];
        let cpu_long = vec![101u32; limit + 1];
        let cpu_err = cpu.states(&cpu_long, &[], &mut cpu_kept).unwrap_err();
        assert!(cpu_err.contains("max_sequence"), "{cpu_err}");
        assert_eq!(cpu_kept, vec![1.0], "the CPU refusal leaves the caller's buffer");
        let cpu_exact = vec![101u32; limit];
        cpu.states(&cpu_exact, &[], &mut cpu_kept).unwrap();
        assert!(cpu_kept.is_empty(), "a full CPU row with no positions yields no states");
    }
}
