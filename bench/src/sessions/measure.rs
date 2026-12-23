//! The measurement behind `turbo-bench sessions`, built with the
//! `serving` feature: one `turbo-kserve` server in this process, the
//! GLiNER package loaded once for each session count on one device, and
//! closed-loop `AnalyzeDocumentProgressive` streams timed against each.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant, SystemTime};

use tonic::transport::Channel;
use turbo::bundle::{Bundle, sha256_hex};
use turbo::record::{self, BundleId, Device, Library, Machine, utc};
use turbo_kserve::config::{DEFAULT_MAX_MESSAGE_BYTES, Device as ServedOn, ModelConfig};
use turbo_kserve::proto::ModelMetadataRequest;
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::result::analysis_service_client::AnalysisServiceClient;
use turbo_kserve::proto::result::analyze_progressive_event::Event;
use turbo_kserve::proto::result::{AnalyzePipelineRequest, OpenSpanSchema};
use turbo_kserve::{Serve, Server};

use super::documents::documents;
use super::{Host, MODE, Package, Run, SESSIONS_DIR, SESSIONS_RECORD_VERSION, SessionsRecord, Side, write};
use crate::api::{Runtime, field};
use crate::gpu_clock::Window;
use crate::measure::{library_settings, loaded_artifact, percentile};
use crate::serving::Latency;
use crate::throughput::CargoBuild;
use crate::{BUILD_CHANGES, BUILD_COMMIT, Result, check_build, check_not_testdata, git};

const USAGE: &str = "turbo-bench sessions --package <dir> [--device <backend|index>] [--sessions <n,n,...>] \
                     [--max-batch <n>] [--max-seq <n>] [--streams <n,n,...>] [--labels <a,b,...>] [--seconds <n>] \
                     [--warm-seconds <n>] [--rounds <n>] [--repo <dir>] [--out <dir>]";

const VALUED: [&str; 12] = [
    "--package",
    "--device",
    "--sessions",
    "--max-batch",
    "--max-seq",
    "--streams",
    "--labels",
    "--seconds",
    "--warm-seconds",
    "--rounds",
    "--repo",
    "--out",
];

/// The steps of every call: sentences, tokens and subwords for the
/// `turbo:gliner` step that follows them.
const STEPS: [&str; 4] = ["turbo-sentdetect:rules", "turbo-tokenize:uax29-untyped", "turbo:subwords", "turbo:gliner"];

const WARM: u8 = 0;
const TIMED: u8 = 1;
const DONE: u8 = 2;

/// What one measurement serves and how its streams run.
#[derive(Debug, Clone)]
pub struct Plan {
    pub package: PathBuf,
    /// A backend name or a runtime device index.
    pub device: String,
    /// Session counts, ascending: one side each.
    pub sessions: Vec<u32>,
    /// The sessions' `max_batch`; 0 is one window a run, as the server
    /// reads it for a GLiNER package.
    pub max_batch: u32,
    /// The sessions' `max_seq`; 0 is the encoder bundle's own.
    pub max_seq: u32,
    /// Stream counts, ascending.
    pub streams: Vec<u32>,
    pub labels: Vec<String>,
    pub warm: Duration,
    pub window: Duration,
    pub rounds: u32,
}

/// What a measurement found: the device and package it ran, and for each
/// stream count one run of each side.
pub struct Measured {
    pub machine: Machine,
    pub device: Device,
    pub settings: Vec<String>,
    pub package: Package,
    pub precision: String,
    pub max_batch: u32,
    pub max_seq: u32,
    pub host: Host,
    pub sides: Vec<Side>,
    pub runs: Vec<Run>,
}

/// The device and the package's encoder bundle as the library names
/// them, read before any server starts: a session made as the server
/// makes the package's own.
struct Subject {
    index: u32,
    d: turbo::turbo_device_info,
    host_cpu: String,
    settings: Vec<String>,
    encoder: BundleId,
    precision: String,
}

fn subject(plan: &Plan) -> Result<Subject> {
    let rt = Runtime::create()?;
    let index = rt.find(&plan.device)?;
    let d = rt.device_info(index)?;
    let host_cpu = rt.cpu()?.map(|c| field(&c.name)).unwrap_or_default();
    let bundle = plan.package.join("encoder-bundle");
    if !bundle.join("manifest.json").is_file() {
        return Err(format!(
            "--package {}: no encoder-bundle/, so the package has no sessions to count (docs/gliner.md)",
            plan.package.display()
        ));
    }
    let model = rt.context(index)?.load(&bundle)?;
    let mi = model.info()?;
    let si = model.session(plan.max_batch.max(1), plan.max_seq, 0)?.info()?;
    let manifest = Bundle::open(&bundle).map_err(|e| e.message)?.manifest;
    let graph_input = loaded_artifact(&manifest, &field(&mi.artifact_sha256))?.graph_input;
    Ok(Subject {
        index,
        host_cpu,
        settings: library_settings(&field(&d.backend), &si, graph_input),
        d,
        encoder: BundleId {
            model_id: field(&mi.model_id),
            revision: field(&mi.revision),
            manifest_sha256: field(&mi.manifest_sha256),
            artifact_sha256: field(&mi.artifact_sha256),
            tokenizer_sha256: field(&mi.tokenizer_sha256),
        },
        precision: record::precision_name(si.precision).ok_or("precision is not a TURBO_PRECISION_* value")?.into(),
    })
}

/// The memory in use on device `index`, by every process; None where the
/// backend does not report what is free.
fn memory_used(index: u32) -> Result<Option<u64>> {
    let d = Runtime::create()?.device_info(index)?;
    Ok((d.memory_total > 0 && d.memory_free > 0).then(|| d.memory_total.saturating_sub(d.memory_free)))
}

/// The host's 1, 5 and 15 minute load averages; None off Linux.
fn load() -> Option<[f64; 3]> {
    let text = std::fs::read_to_string("/proc/loadavg").ok()?;
    let mut fields = text.split_ascii_whitespace().map(str::parse::<f64>);
    Some([fields.next()?.ok()?, fields.next()?.ok()?, fields.next()?.ok()?])
}

fn served_name(sessions: u32) -> String {
    format!("sessions-{sessions}")
}

/// Serves the package once for each of `sessions`, loaded.
async fn serve(plan: &Plan, device: u32, sessions: &[u32]) -> Result<Server> {
    let package = plan.package.to_str().ok_or("--package is not UTF-8")?;
    let models = sessions
        .iter()
        .map(|&sessions| ModelConfig {
            bundle: package.to_owned(),
            name: Some(served_name(sessions)),
            device: ServedOn::Index(device),
            precision: 0,
            max_batch: plan.max_batch,
            max_seq: plan.max_seq,
            sessions,
        })
        .collect();
    let listen = std::net::SocketAddr::from(([127, 0, 0, 1], 0));
    let server = Server::start(listen, models, DEFAULT_MAX_MESSAGE_BYTES, Serve::default()).await?;
    if let Err(e) = server.load().await {
        server.stop().await;
        return Err(e);
    }
    Ok(server)
}

async fn channel(server: &Server) -> Result<Channel> {
    Channel::from_shared(format!("http://{}", server.local_addr()))
        .map_err(|e| e.to_string())?
        .connect()
        .await
        .map_err(|e| format!("connect to the server: {e}"))
}

/// The package and its sessions' limits, as the server's ModelMetadata
/// gives them for the first side.
async fn metadata(server: &Server, plan: &Plan, encoder: BundleId) -> Result<(Package, u32, u32)> {
    let name = served_name(plan.sessions[0]);
    let mut k = GrpcInferenceServiceClient::new(channel(server).await?);
    let request = ModelMetadataRequest { name: name.clone(), version: String::new() };
    let answer = k.model_metadata(request).await.map_err(|e| format!("ModelMetadata {name}: {e}"))?.into_inner();
    let property = |key: &str| answer.properties.get(key).cloned().ok_or_else(|| format!("ModelMetadata: no {key}"));
    if property("model_info.task")? != "TASK_OPEN_SPAN" {
        return Err(format!("--package {}: not a GLiNER package", plan.package.display()));
    }
    let number = |key: &str| -> Result<u32> { property(key)?.parse().map_err(|e| format!("ModelMetadata {key}: {e}")) };
    let manifest = plan.package.join("gliner.json");
    let manifest = std::fs::read(&manifest).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let package = Package {
        model_id: property("model_info.model_id")?,
        revision: property("model_info.revision")?,
        package_sha256: sha256_hex(&manifest),
        served_sha256: property("model_info.manifest_sha256")?,
        encoder,
    };
    Ok((package, number("session_info.max_batch")?, number("session_info.max_seq")?))
}

/// What one stream saw of the timed window.
#[derive(Default)]
struct Tally {
    latencies_ms: Vec<f64>,
    failed: u64,
    error: Option<String>,
}

/// One document through the steps: Ok when its stream completed with no
/// failed step.
async fn document(
    k: &mut AnalysisServiceClient<Channel>,
    model: &str,
    text: &str,
    labels: &[String],
) -> std::result::Result<(), String> {
    let request = AnalyzePipelineRequest {
        doc_id: "sessions".into(),
        text: text.into(),
        model: model.into(),
        steps: STEPS.iter().map(|s| (*s).to_owned()).collect(),
        open_span: Some(OpenSpanSchema { labels: labels.to_vec(), ..Default::default() }),
        ..Default::default()
    };
    let mut stream = k.analyze_document_progressive(request).await.map_err(|e| e.to_string())?.into_inner();
    let mut completed = false;
    while let Some(event) = stream.message().await.map_err(|e| e.to_string())? {
        match event.event {
            Some(Event::StepFailed(failure)) => return Err(format!("{failure:?}")),
            Some(Event::Complete(_)) => completed = true,
            _ => {}
        }
    }
    if completed { Ok(()) } else { Err("the stream ended with no Complete event".into()) }
}

/// One closed loop: a document, the end of its stream, the next
/// document, from document `next` on, until the round is done. A
/// document counts when its call began and its stream completed inside
/// the timed window.
async fn stream(
    mut k: AnalysisServiceClient<Channel>,
    model: String,
    documents: Arc<Vec<String>>,
    labels: Arc<Vec<String>>,
    mut next: usize,
    phase: Arc<AtomicU8>,
) -> Tally {
    let mut tally = Tally::default();
    loop {
        let began = phase.load(Ordering::Acquire);
        if began == DONE {
            return tally;
        }
        let text = &documents[next % documents.len()];
        next += 1;
        let sent = Instant::now();
        let out = document(&mut k, &model, text, &labels).await;
        let ms = sent.elapsed().as_secs_f64() * 1e3;
        let timed = began == TIMED && phase.load(Ordering::Acquire) == TIMED;
        match out {
            Ok(()) if timed => tally.latencies_ms.push(ms),
            Ok(()) => {}
            Err(e) => {
                tally.failed += u64::from(timed);
                tally.error.get_or_insert(e);
                tokio::task::yield_now().await;
            }
        }
    }
}

/// One warm phase and one timed window of `streams` streams on the side
/// with `sessions` sessions.
async fn round(
    server: &Server,
    sessions: u32,
    streams: u32,
    documents: &Arc<Vec<String>>,
    plan: &Plan,
    clock: &mut Window,
) -> Result<Run> {
    let phase = Arc::new(AtomicU8::new(WARM));
    let labels = Arc::new(plan.labels.clone());
    let mut tasks = Vec::new();
    for s in 0..streams as usize {
        let k = AnalysisServiceClient::new(channel(server).await?);
        // Each stream starts elsewhere in the documents, so the streams
        // of a round do not send the same one at the same time.
        let first = s * documents.len() / streams as usize;
        tasks.push(tokio::spawn(stream(
            k,
            served_name(sessions),
            documents.clone(),
            labels.clone(),
            first,
            phase.clone(),
        )));
    }
    tokio::time::sleep(plan.warm).await;
    clock.before_timed();
    phase.store(TIMED, Ordering::Release);
    let started = Instant::now();
    tokio::time::sleep(plan.window).await;
    phase.store(DONE, Ordering::Release);
    let seconds = started.elapsed().as_secs_f64();
    clock.after_timed();

    let who = format!("{streams} streams, {sessions} sessions");
    let mut latencies = Vec::new();
    let mut failed = 0;
    for task in tasks {
        let tally = task.await.map_err(|e| format!("a stream stopped: {e}"))?;
        if let Some(e) = &tally.error {
            eprintln!("{who}: a call failed: {e}");
        }
        latencies.extend(tally.latencies_ms);
        failed += tally.failed;
    }
    if latencies.is_empty() {
        return Err(format!("{who}: no document completed in {seconds:.3} s; a longer --seconds may be needed"));
    }
    latencies.sort_by(f64::total_cmp);
    let n = latencies.len() as u64;
    Ok(Run {
        streams,
        sessions,
        documents: n,
        failed,
        seconds,
        documents_per_second: n as f64 / seconds,
        latency_ms: Latency {
            mean: latencies.iter().sum::<f64>() / n as f64,
            p50: percentile(&latencies, 50.0),
            p99: percentile(&latencies, 99.0),
        },
    })
}

/// Each side loaded alone, for the device memory its load takes.
async fn sides(plan: &Plan, device: u32) -> Result<Vec<Side>> {
    let mut out = Vec::new();
    for &sessions in &plan.sessions {
        let before = memory_used(device)?;
        let server = serve(plan, device, &[sessions]).await?;
        let loaded = memory_used(device)?;
        server.stop().await;
        out.push(Side { sessions, device_memory_used_before_load: before, device_memory_used_loaded: loaded });
    }
    Ok(out)
}

/// What the timed part found.
struct Timed {
    package: Package,
    max_batch: u32,
    max_seq: u32,
    sides: Vec<Side>,
    runs: Vec<Run>,
}

/// For each stream count, `rounds` rounds of each side, the side that
/// goes first rotating; a side's run is its median round by documents
/// per second.
async fn rounds(plan: &Plan, s: &Subject, documents: Vec<String>, clock: &mut Window) -> Result<Timed> {
    let sides = sides(plan, s.index).await?;
    let server = serve(plan, s.index, &plan.sessions).await?;
    let (package, max_batch, max_seq) = metadata(&server, plan, s.encoder.clone()).await?;
    let documents = Arc::new(documents);
    let mut runs = Vec::new();
    for &streams in &plan.streams {
        let mut by_side: Vec<Vec<Run>> = vec![Vec::new(); plan.sessions.len()];
        for r in 0..plan.rounds as usize {
            for turn in 0..plan.sessions.len() {
                let side = (turn + r) % plan.sessions.len();
                let run = round(&server, plan.sessions[side], streams, &documents, plan, clock).await?;
                eprintln!(
                    "{streams} streams, {} sessions: {:.2} documents/s, p50 {:.1} ms, p99 {:.1} ms",
                    run.sessions, run.documents_per_second, run.latency_ms.p50, run.latency_ms.p99
                );
                by_side[side].push(run);
            }
        }
        for mut side in by_side {
            side.sort_by(|a, b| a.documents_per_second.total_cmp(&b.documents_per_second));
            runs.push(side.swap_remove(side.len() / 2));
        }
    }
    server.stop().await;
    Ok(Timed { package, max_batch, max_seq, sides, runs })
}

/// Runs `plan` with the streams sending `documents`.
pub fn measure(plan: &Plan, documents: Vec<String>) -> Result<Measured> {
    let ascending = |v: &[u32]| !v.is_empty() && !v.contains(&0) && v.is_sorted_by(|a, b| a < b);
    if !ascending(&plan.streams) || !ascending(&plan.sessions) || plan.sessions.len() < 2 {
        return Err("--streams and --sessions: counts above 0, ascending, and two or more session counts".into());
    }
    if plan.rounds == 0 || plan.window.is_zero() || plan.labels.is_empty() {
        return Err("--rounds and --seconds must each be above 0, and --labels must name a label".into());
    }
    let s = subject(plan)?;
    let backend = field(&s.d.backend);
    let mut clock = Window::new(backend.clone(), plan.streams.len() * plan.rounds as usize * plan.sessions.len());
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    let load_before = load();
    let timed = rt.block_on(rounds(plan, &s, documents, &mut clock))?;
    let load_after = load();
    let logical_cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    Ok(Measured {
        machine: Machine { arch: field(&s.d.arch), host_cpu: s.host_cpu, os: std::env::consts::OS.into() },
        device: crate::serving::device_of(&s.d, backend, clock.finish()),
        settings: s.settings,
        package: timed.package,
        precision: s.precision,
        max_batch: timed.max_batch,
        max_seq: timed.max_seq,
        host: Host { logical_cpus, load_before, load_after },
        sides: timed.sides,
        runs: timed.runs,
    })
}

/// A comma-separated list of counts.
fn counts(name: &str, value: &str) -> Result<Vec<u32>> {
    value.split(',').map(|c| c.parse().map_err(|e| format!("{name} {c}: {e}"))).collect()
}

/// The command line's plan, its repository and its out directory.
pub(super) fn parse(args: &[String]) -> Result<(Plan, PathBuf, Option<PathBuf>)> {
    let mut given: BTreeMap<&str, &str> = BTreeMap::new();
    let mut it = args.iter();
    while let Some(name) = it.next() {
        if !VALUED.contains(&name.as_str()) {
            return Err(format!("{name}: not an option\n{USAGE}"));
        }
        let value = it.next().ok_or_else(|| format!("{name}: no value\n{USAGE}"))?;
        if given.insert(name, value).is_some() {
            return Err(format!("{name} given twice"));
        }
    }
    let number = |name: &str, default: u32| -> Result<u32> {
        given.get(name).map_or(Ok(default), |v| v.parse().map_err(|e| format!("{name} {v}: {e}")))
    };
    let labels = given.get("--labels").copied().unwrap_or("person,animal,place");
    let plan = Plan {
        package: PathBuf::from(given.get("--package").ok_or_else(|| format!("--package is required\n{USAGE}"))?),
        device: given.get("--device").copied().unwrap_or("cpu").to_owned(),
        sessions: counts("--sessions", given.get("--sessions").copied().unwrap_or("1,4"))?,
        max_batch: number("--max-batch", 0)?,
        max_seq: number("--max-seq", 0)?,
        streams: counts("--streams", given.get("--streams").copied().unwrap_or("1,2,4"))?,
        labels: labels.split(',').map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect(),
        warm: Duration::from_secs(u64::from(number("--warm-seconds", 5)?)),
        window: Duration::from_secs(u64::from(number("--seconds", 30)?)),
        rounds: number("--rounds", 3)?,
    };
    let repo =
        given.get("--repo").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".."), |r| PathBuf::from(*r));
    Ok((plan, repo, given.get("--out").map(|o| PathBuf::from(*o))))
}

/// The command a record names, with paths as placeholders.
pub(super) fn command(plan: &Plan) -> String {
    let list = |v: &[u32]| v.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    format!(
        "turbo-bench sessions --package <package> --device {} --sessions {} --max-batch {} --max-seq {} --streams \
         {} --labels {} --seconds {} --warm-seconds {} --rounds {} --repo <repo> --out <dir>",
        plan.device,
        list(&plan.sessions),
        plan.max_batch,
        plan.max_seq,
        list(&plan.streams),
        plan.labels.join(","),
        plan.window.as_secs(),
        plan.warm.as_secs(),
        plan.rounds,
    )
}

pub(super) fn cmd(args: &[String]) -> Result<()> {
    let (plan, repo, out) = parse(args)?;
    // Refused before anything is measured, and checked again after.
    let before = git::provenance(&repo)?;
    check_build(&before.commit, BUILD_COMMIT, BUILD_CHANGES)?;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    check_not_testdata(&plan.package, &[workspace.join("testdata"), repo.join("testdata")])?;
    let recorded_at = utc(SystemTime::now());
    let (texts, workload) = documents(Path::new(&before.top))?;
    let m = measure(&plan, texts)?;
    let after = git::provenance(&repo)?;
    if after != before {
        return Err(format!("the working tree moved from {} to {} during the run", before.commit, after.commit));
    }
    let r = SessionsRecord {
        record_version: SESSIONS_RECORD_VERSION,
        recorded_at,
        machine: m.machine,
        device: m.device,
        library: Library {
            version: crate::api::version().split(' ').next().unwrap_or("").into(),
            build: crate::api::version(),
            commit: after.commit.clone(),
            pushed_to: after.pushed_to.clone(),
            settings: m.settings,
        },
        cargo_build: CargoBuild::current(),
        procedure: format!(
            "each side first loaded alone in a turbo-kserve server in the tool's process, for the device memory \
             read before and after its load; then one server on a loopback port with the package loaded once for \
             each session count; closed-loop AnalyzeDocumentProgressive streams in the same process, each on its \
             own connection, one document a call and the next call when the stream of the one before has ended; \
             per stream count and round the sides in turn, the side that goes first rotating; {} s warm, then a \
             {} s window; a document counts when its call began and its stream completed inside the window",
            plan.warm.as_secs(),
            plan.window.as_secs()
        ),
        command: command(&plan),
        mode: MODE.into(),
        package: m.package,
        precision: m.precision,
        max_batch: m.max_batch,
        max_seq: m.max_seq,
        steps: STEPS.iter().map(|s| (*s).to_owned()).collect(),
        labels: plan.labels.clone(),
        workload,
        host: m.host,
        rounds: plan.rounds,
        sides: m.sides,
        runs: m.runs,
    };
    let path = write(&r, &out.unwrap_or_else(|| Path::new(&after.top).join(SESSIONS_DIR)))?;
    println!("{}", path.display());
    Ok(())
}

#[cfg(test)]
#[path = "measure_tests.rs"]
mod tests;
