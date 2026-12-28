//! `turbo-bench serving`: calls per second and latency of the gRPC
//! server's `ModelInfer` under 1, 8 and 64 concurrent clients, with
//! request batching off and on (docs/grpc.md, Request batching), recorded
//! with the provenance of every record this tool writes
//! (docs/benchmarks.md, "Serving records").
//!
//! One server runs in the tool's process with the bundle loaded twice on
//! one device, as a model that batches and one that does not, so both
//! sides see the same library, device and build. Clients are closed
//! loops over their own connections, one text a call, in the bulk lane
//! so the unbatched side queues for a session as a real caller would.

#[cfg(feature = "serving")]
mod measure;
#[cfg(feature = "serving")]
pub(crate) use measure::device as device_of;
#[cfg(feature = "serving")]
pub use measure::{Measured, Plan, measure, texts};

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use turbo::bundle::sha256_hex;
use turbo::record::{self, BundleId, Device, Library, Machine, slug};

use crate::Result;
use crate::throughput::CargoBuild;

/// The version of `ServingRecord`.
pub const SERVING_RECORD_VERSION: u32 = 1;

/// Where serving records go, under the repository: a directory of
/// benchmarks/records/ the embed records' readers do not descend into,
/// like records/throughput.
pub const SERVING_DIR: &str = "benchmarks/records/serving/";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServingRecord {
    pub record_version: u32,
    pub recorded_at: String,
    pub machine: Machine,
    pub device: Device,
    pub library: Library,
    pub cargo_build: CargoBuild,
    /// How the tool ran: the server, the clients and the lane.
    pub procedure: String,
    /// The command that made the record, with paths as placeholders.
    pub command: String,
    /// `batching`.
    pub mode: String,
    pub bundle: BundleId,
    /// The session's precision, as the server's metadata names it.
    pub precision: String,
    /// Sessions of each served model.
    pub sessions: u32,
    /// The session's `max_batch`: the most rows one forward pass takes.
    pub max_batch: u32,
    pub batching: Batching,
    pub workload: Workload,
    /// Timed rounds per run; a run's figures are its median round's, by
    /// calls per second.
    pub rounds: u32,
    /// For each client count, the unbatched run and then the batched one.
    pub runs: Vec<Run>,
}

/// The `--batching` settings of the batched side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batching {
    pub max_queue_delay_us: u32,
    pub preferred_batch_sizes: Vec<u32>,
    pub max_queued_rows: u32,
}

/// What the clients send.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    /// Where the texts come from, as a repository-relative description.
    pub source: String,
    /// Distinct texts the clients cycle through.
    pub texts: u64,
    /// Their bytes in all.
    pub bytes: u64,
    /// The SHA-256 of the texts joined by line feeds.
    pub sha256: String,
    /// Text rows per `ModelInfer` call.
    pub rows_per_call: u32,
    /// The `x-turbo-priority` every call carries.
    pub priority: String,
}

/// One client count on one side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Run {
    pub clients: u32,
    pub batching: bool,
    /// Calls that began and were answered inside the timed window.
    pub calls: u64,
    /// Calls of the window that were refused or failed.
    pub failed: u64,
    /// The timed window, as measured.
    pub seconds: f64,
    /// `calls / seconds`.
    pub calls_per_second: f64,
    pub latency_ms: Latency,
    /// Forward passes the model ran in the window, from the server's
    /// `turbo_kserve_batch_size_count`.
    pub forward_passes: u64,
    /// Rows those passes held, from `turbo_kserve_batch_size_sum`.
    pub rows: u64,
    /// `rows / forward_passes`.
    pub rows_per_pass: f64,
}

/// A call's time from send to answer, as its client saw it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Latency {
    pub mean: f64,
    pub p50: f64,
    pub p99: f64,
}

/// Every embedding pass has at least one row. The server renders the
/// batch histogram's count and sum under one model lock. A pass can
/// finish between rendering the device and batch histograms.
#[cfg(any(feature = "serving", test))]
fn counters(page: &str, model: &str) -> Result<(u64, u64)> {
    let read = |stat: &str| -> Result<u64> {
        let series = format!("turbo_kserve_batch_size_{stat}{{model=\"{model}\"}} ");
        let value =
            page.lines().find_map(|line| line.strip_prefix(&series)).ok_or_else(|| format!("missing {series}"))?;
        value.parse().map_err(|e| format!("{series}{value}: {e}"))
    };
    Ok((read("count")?, read("sum")?))
}

/// The record's file name: machine, backend, mode, model and commit.
/// The machine is named as an embed record names it, and the graph as a
/// range record names it.
pub fn file_name(r: &ServingRecord) -> String {
    let mut machine = slug(&r.machine.arch);
    if r.device.kind == "DEVICE_CPU" {
        machine = format!("{machine}-{}", &sha256_hex(r.device.name.as_bytes())[..8]);
    }
    let mut model = slug(r.bundle.model_id.rsplit('/').next().unwrap_or(""));
    model.truncate(32);
    format!(
        "{machine}.{}{}.serving.{}.{}-{}.{}.json",
        slug(&r.device.backend),
        crate::measure::graph_suffix(&r.library.settings),
        slug(&r.mode),
        model.trim_end_matches('-'),
        r.bundle.manifest_sha256.get(..8).unwrap_or(""),
        r.library.commit.get(..12).unwrap_or("")
    )
}

/// What a committed serving record must be: made from a pushed commit
/// by an optimized build, every client count measured on both sides
/// with no failed call, rates the quotients of their counts, every
/// figure finite and positive, and no path of the machine that made it.
pub fn check(r: &ServingRecord) -> Result<()> {
    r.cargo_build.check()?;
    if r.record_version != SERVING_RECORD_VERSION {
        return Err(format!("record_version {}, expected {SERVING_RECORD_VERSION}", r.record_version));
    }
    let hex = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !hex(&r.library.commit, 40) {
        return Err(format!("library.commit {} is not 40 hex", r.library.commit));
    }
    if r.library.pushed_to.is_empty() {
        return Err("library.pushed_to is empty: made from a commit on no branch of origin".into());
    }
    if r.mode != "batching" {
        return Err(format!("mode {:?} is not batching", r.mode));
    }
    if !hex(&r.workload.sha256, 64) || !hex(&r.bundle.manifest_sha256, 64) {
        return Err("workload.sha256 and bundle.manifest_sha256 must be SHA-256 hex".into());
    }
    if r.workload.texts == 0 || r.workload.bytes == 0 || r.workload.rows_per_call == 0 {
        return Err("the workload sends nothing".into());
    }
    if r.batching.max_queue_delay_us == 0 {
        return Err("max_queue_delay_us is 0: the batched side would not batch".into());
    }
    if r.sessions == 0 || r.max_batch < 2 {
        return Err(format!("{} sessions of {} rows: nothing to batch", r.sessions, r.max_batch));
    }
    if r.rounds == 0 || r.runs.is_empty() || !r.runs.len().is_multiple_of(2) {
        return Err("no timed run, or a client count measured on one side only".into());
    }
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let quotient = |q: f64, n: u64, d: f64| positive(q) && (q - n as f64 / d).abs() <= 1e-12 * q;
    let mut last = 0;
    for pair in r.runs.chunks(2) {
        let (plain, batched) = (&pair[0], &pair[1]);
        if plain.clients != batched.clients || plain.batching || !batched.batching || plain.clients <= last {
            return Err(format!(
                "runs for {} and {} clients: each count once, ascending, unbatched then batched",
                plain.clients, batched.clients
            ));
        }
        last = plain.clients;
        for run in pair {
            let who = format!("{} clients, batching {}", run.clients, run.batching);
            if run.calls == 0 || run.forward_passes == 0 || run.rows < run.forward_passes {
                return Err(format!("{who}: no calls, or fewer rows than forward passes"));
            }
            if run.failed != 0 {
                return Err(format!("{who}: {} calls failed; a record measures answered calls", run.failed));
            }
            if !positive(run.seconds) || !quotient(run.calls_per_second, run.calls, run.seconds) {
                return Err(format!("{who}: calls_per_second is not calls over seconds"));
            }
            if !quotient(run.rows_per_pass, run.rows, run.forward_passes as f64) {
                return Err(format!("{who}: rows_per_pass is not rows over forward_passes"));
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
pub fn write(r: &ServingRecord, dir: &Path) -> Result<PathBuf> {
    check(r)?;
    crate::create_new(dir, &file_name(r), &crate::record_bytes(r)?)
}

/// `turbo-bench serving`, with its arguments after the subcommand.
#[cfg(feature = "serving")]
pub fn cmd(args: &[String]) -> Result<()> {
    CargoBuild::current().check().map_err(|e| {
        format!("{e}: cargo run --release -p turbo-bench --features serving -- serving ... (with a nonzero opt-level)")
    })?;
    measure::cmd(args)
}

/// Without the feature the tool has no server to measure.
#[cfg(not(feature = "serving"))]
pub fn cmd(_: &[String]) -> Result<()> {
    Err("this turbo-bench was built without the serving feature: cargo run --release -p turbo-bench \
         --features serving -- serving ..."
        .into())
}

#[cfg(test)]
mod tests;
