//! `turbo-bench sessions`: documents per second and latency of the gRPC
//! server's `AnalyzeDocumentProgressive` with a `turbo:gliner` step under
//! 1, 2 and 4 concurrent streams, the GLiNER package served once with one
//! encoder session and once with several (docs/gliner.md, "Sessions and
//! limits in the server"), recorded with the provenance of every record
//! this tool writes (docs/benchmarks.md, "Session records").
//!
//! One server runs in the tool's process with the package loaded twice on
//! one device, under a name for each session count, so both sides see the
//! same library, device and build. A stream is a closed loop over its own
//! connection: one document a call, the next call when the stream of the
//! one before has ended.

mod documents;
#[cfg(feature = "serving")]
mod measure;
pub use documents::documents;
#[cfg(feature = "serving")]
pub use measure::{Measured, Plan, measure};

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use turbo::bundle::sha256_hex;
use turbo::record::{self, BundleId, Device, Library, Machine, slug};

use crate::Result;
use crate::serving::Latency;
use crate::throughput::CargoBuild;

/// The version of `SessionsRecord`.
pub const SESSIONS_RECORD_VERSION: u32 = 1;

/// Where session records go, under the repository: a directory of
/// benchmarks/records/ the embed records' readers do not descend into,
/// like records/serving.
pub const SESSIONS_DIR: &str = "benchmarks/records/sessions/";

/// The record's `mode`.
pub const MODE: &str = "gliner-sessions";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionsRecord {
    pub record_version: u32,
    pub recorded_at: String,
    pub machine: Machine,
    pub device: Device,
    pub library: Library,
    pub cargo_build: CargoBuild,
    /// How the tool ran: the server, the streams and the windows.
    pub procedure: String,
    /// The command that made the record, with paths as placeholders.
    pub command: String,
    /// `gliner-sessions`.
    pub mode: String,
    pub package: Package,
    /// The encoder sessions' precision, as the library names it.
    pub precision: String,
    /// The sessions' `max_batch`: the most windows one encoder run takes.
    pub max_batch: u32,
    /// The sessions' `max_seq`: the package's context limit as served.
    pub max_seq: u32,
    /// The steps every call names, in order.
    pub steps: Vec<String>,
    /// The labels every call asks `turbo:gliner` for.
    pub labels: Vec<String>,
    pub workload: Workload,
    pub host: Host,
    /// Timed rounds per run; a run's figures are its median round's, by
    /// documents per second.
    pub rounds: u32,
    /// The package as each side serves it, fewest sessions first.
    pub sides: Vec<Side>,
    /// For each stream count, one run of each side in the order of `sides`.
    pub runs: Vec<Run>,
}

/// The GLiNER package and the core encoder bundle inside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Package {
    pub model_id: String,
    pub revision: String,
    /// The SHA-256 of the package's own manifest, `gliner.json`, which
    /// binds its files: the package's pin in analysis/pins/models.txt.
    pub package_sha256: String,
    /// The digest the server's ModelMetadata gives the package as
    /// served: of the package manifest and the encoder bundle together.
    pub served_sha256: String,
    /// The sealed `encoder-bundle/` the sessions run.
    pub encoder: BundleId,
}

/// What the streams send.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    /// Where the documents come from, as a repository-relative description.
    pub source: String,
    /// Distinct documents the streams cycle through.
    pub documents: u64,
    /// Their bytes in all.
    pub bytes: u64,
    /// The SHA-256 of the documents joined by form feeds.
    pub sha256: String,
}

/// What else the machine was doing: its 1, 5 and 15 minute load averages
/// read before the first round and after the last, and the logical CPUs
/// they are a share of. Both readings are absent where the host has no
/// `/proc/loadavg`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Host {
    pub logical_cpus: u32,
    pub load_before: Option<[f64; 3]>,
    pub load_after: Option<[f64; 3]>,
}

/// One session count, and the device memory its load took: the memory in
/// use on the device, by every process, read before a server with only
/// this side loaded it and again once it was loaded. Absent where the
/// backend does not report free memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Side {
    pub sessions: u32,
    pub device_memory_used_before_load: Option<u64>,
    pub device_memory_used_loaded: Option<u64>,
}

/// One stream count on one side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub streams: u32,
    pub sessions: u32,
    /// Documents whose call began and whose stream completed inside the
    /// timed window.
    pub documents: u64,
    /// Calls of the window that were refused or whose step failed.
    pub failed: u64,
    /// The timed window, as measured.
    pub seconds: f64,
    /// `documents / seconds`.
    pub documents_per_second: f64,
    /// A document's time from the call to the end of its stream.
    pub latency_ms: Latency,
}

/// The record's file name: machine, backend, mode, the sessions'
/// `max_batch`, model and commit, so records of one package at two batch
/// limits lie side by side. The machine is named as an embed record
/// names it, and the graph as a range record names it.
pub fn file_name(r: &SessionsRecord) -> String {
    let mut machine = slug(&r.machine.arch);
    if r.device.kind == "DEVICE_CPU" {
        machine = format!("{machine}-{}", &sha256_hex(r.device.name.as_bytes())[..8]);
    }
    let mut model = slug(r.package.model_id.rsplit('/').next().unwrap_or(""));
    model.truncate(32);
    format!(
        "{machine}.{}{}.sessions.{}.b{}.{}-{}.{}.json",
        slug(&r.device.backend),
        crate::measure::graph_suffix(&r.library.settings),
        slug(&r.mode),
        r.max_batch,
        model.trim_end_matches('-'),
        r.package.package_sha256.get(..8).unwrap_or(""),
        r.library.commit.get(..12).unwrap_or("")
    )
}

/// What a committed session record must be: made from a pushed commit by
/// an optimized build, two or more session counts in ascending order,
/// every stream count measured on every side with no failed call, rates
/// the quotients of their counts, every figure finite and positive, and
/// no path of the machine that made it.
pub fn check(r: &SessionsRecord) -> Result<()> {
    r.cargo_build.check()?;
    if r.record_version != SESSIONS_RECORD_VERSION {
        return Err(format!("record_version {}, expected {SESSIONS_RECORD_VERSION}", r.record_version));
    }
    let hex = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !hex(&r.library.commit, 40) {
        return Err(format!("library.commit {} is not 40 hex", r.library.commit));
    }
    if r.library.pushed_to.is_empty() {
        return Err("library.pushed_to is empty: made from a commit on no branch of origin".into());
    }
    if r.mode != MODE {
        return Err(format!("mode {:?} is not {MODE}", r.mode));
    }
    let package = [&r.package.package_sha256, &r.package.served_sha256, &r.package.encoder.manifest_sha256];
    if !hex(&r.workload.sha256, 64) || package.iter().any(|digest| !hex(digest, 64)) {
        return Err("workload.sha256 and the package's digests must be SHA-256 hex".into());
    }
    if r.workload.documents == 0 || r.workload.bytes == 0 {
        return Err("the workload sends nothing".into());
    }
    if r.steps.is_empty() || r.labels.is_empty() || r.max_batch == 0 || r.max_seq == 0 {
        return Err("no steps, no labels, or a session that takes nothing".into());
    }
    if r.host.logical_cpus == 0 {
        return Err("host.logical_cpus is 0".into());
    }
    let load = |l: &Option<[f64; 3]>| l.is_none_or(|l| l.iter().all(|x| x.is_finite() && *x >= 0.0));
    if !load(&r.host.load_before) || !load(&r.host.load_after) {
        return Err("a host load average that is not finite and at least 0".into());
    }
    if r.sides.len() < 2 || r.sides[0].sessions == 0 || !r.sides.is_sorted_by(|a, b| a.sessions < b.sessions) {
        return Err("sides: two or more session counts, each above 0, ascending".into());
    }
    for side in &r.sides {
        if let (Some(before), Some(loaded)) = (side.device_memory_used_before_load, side.device_memory_used_loaded)
            && (before == 0 || loaded == 0)
        {
            return Err(format!("{} sessions: a device memory reading of 0", side.sessions));
        }
    }
    if r.rounds == 0 || r.runs.is_empty() || !r.runs.len().is_multiple_of(r.sides.len()) {
        return Err("no timed run, or a stream count not measured on every side".into());
    }
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let mut last = 0;
    for group in r.runs.chunks(r.sides.len()) {
        let streams = group[0].streams;
        if streams <= last
            || group.iter().zip(&r.sides).any(|(run, side)| run.streams != streams || run.sessions != side.sessions)
        {
            return Err(format!("runs for {streams} streams: each count once, ascending, one run a side in order"));
        }
        last = streams;
        for run in group {
            let who = format!("{} streams, {} sessions", run.streams, run.sessions);
            if run.documents == 0 {
                return Err(format!("{who}: no document completed"));
            }
            if run.failed != 0 {
                return Err(format!("{who}: {} calls failed; a record measures completed documents", run.failed));
            }
            let rate = run.documents_per_second;
            if !positive(run.seconds)
                || !positive(rate)
                || (rate - run.documents as f64 / run.seconds).abs() > 1e-12 * rate
            {
                return Err(format!("{who}: documents_per_second is not documents over seconds"));
            }
            let l = &run.latency_ms;
            if !positive(l.mean) || !positive(l.p50) || !positive(l.p99) || l.p50 > l.p99 {
                return Err(format!("{who}: latency that is not finite, positive and ordered"));
            }
        }
    }
    let text = serde_json::to_string(r).map_err(|e| e.to_string())?.replace("\\\\", "\\");
    if let Some(home) = record::HOST_PATHS.iter().find(|h| text.contains(*h)) {
        return Err(format!("the record holds a host path ({home}...)"));
    }
    Ok(())
}

/// Writes a checked record under `dir` by its name; a record of that
/// name is never replaced.
pub fn write(r: &SessionsRecord, dir: &Path) -> Result<PathBuf> {
    check(r)?;
    crate::create_new(dir, &file_name(r), &crate::record_bytes(r)?)
}

/// `turbo-bench sessions`, with its arguments after the subcommand.
#[cfg(feature = "serving")]
pub fn cmd(args: &[String]) -> Result<()> {
    CargoBuild::current().check().map_err(|e| {
        format!("{e}: cargo run --release -p turbo-bench --features serving -- sessions ... (with a nonzero opt-level)")
    })?;
    measure::cmd(args)
}

/// Without the feature the tool has no server to measure.
#[cfg(not(feature = "serving"))]
pub fn cmd(_: &[String]) -> Result<()> {
    Err("this turbo-bench was built without the serving feature: cargo run --release -p turbo-bench \
         --features serving -- sessions ..."
        .into())
}

#[cfg(test)]
mod tests;
