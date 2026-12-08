//! The measurement behind `turbo-bench serving`, built with the `serving`
//! feature: one `turbo-kserve` server in this process, the bundle loaded
//! twice on one device, and closed-loop clients timed against the model
//! that batches and the one that does not.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant, SystemTime};

use tonic::Request;
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use turbo::bundle::sha256_hex;
use turbo::record::{self, BundleId, Device, GpuClock, Library, Machine, utc};
use turbo_kserve::config::{
    BatchingConfig, DEFAULT_MAX_MESSAGE_BYTES, DEFAULT_MAX_QUEUED_ROWS, Device as ServedOn, ModelConfig,
};
use turbo_kserve::proto::grpc_inference_service_client::GrpcInferenceServiceClient;
use turbo_kserve::proto::model_infer_request::InferInputTensor;
use turbo_kserve::proto::{InferTensorContents, ModelInferRequest};
use turbo_kserve::{PRIORITY_HEADER, Serve, Server};

use super::{Batching, Latency, Run, SERVING_DIR, SERVING_RECORD_VERSION, ServingRecord, Workload, write};
use crate::api::{Runtime, field};
use crate::gpu_clock::Window;
use crate::measure::{library_settings, percentile};
use crate::throughput::CargoBuild;
use crate::{BUILD_CHANGES, BUILD_COMMIT, Result, check_build, check_not_testdata, git};

const USAGE: &str = "turbo-bench serving --bundle <dir> [--device <backend|index>] [--sessions <n>] \
                     [--max-batch <n>] [--clients <n,n,...>] [--seconds <n>] [--warm-seconds <n>] [--rounds <n>] \
                     [--max-queue-delay-us <n>] [--preferred-batch-sizes <a:b:c>] [--max-queued-rows <n>] \
                     [--repo <dir>] [--out <dir>]";

const VALUED: [&str; 13] = [
    "--bundle",
    "--device",
    "--sessions",
    "--max-batch",
    "--clients",
    "--seconds",
    "--warm-seconds",
    "--rounds",
    "--max-queue-delay-us",
    "--preferred-batch-sizes",
    "--max-queued-rows",
    "--repo",
    "--out",
];

/// The goldens input sets the clients' texts are the lines of.
const SETS: [&str; 2] = ["en", "multi"];

/// The served names of the two sides.
const PLAIN: &str = "plain";
const BATCHED: &str = "batched";

/// The lane every call asks for: the one in which a call waits for a
/// session on a model that does not batch.
const LANE: &str = "bulk";

const WARM: u8 = 0;
const TIMED: u8 = 1;
const DONE: u8 = 2;

/// What one measurement serves and how its clients run.
#[derive(Debug, Clone)]
pub struct Plan {
    pub bundle: PathBuf,
    /// A backend name or a runtime device index.
    pub device: String,
    pub sessions: u32,
    /// The sessions' `max_batch`; 0 is the bundle's own.
    pub max_batch: u32,
    /// Client counts, ascending.
    pub clients: Vec<u32>,
    pub warm: Duration,
    pub window: Duration,
    pub rounds: u32,
    /// The batched side's settings, for the model `batched`.
    pub batching: BatchingConfig,
}

/// What a measurement found: the device and bundle it ran, and for each
/// client count the unbatched run and then the batched one.
pub struct Measured {
    pub machine: Machine,
    pub device: Device,
    pub settings: Vec<String>,
    pub bundle: BundleId,
    pub precision: String,
    pub max_batch: u32,
    pub runs: Vec<Run>,
}

/// The device and bundle as the library names them, read before the
/// server starts: a session made as the server makes its own.
struct Subject {
    index: u32,
    d: turbo::turbo_device_info,
    host_cpu: String,
    settings: Vec<String>,
    bundle: BundleId,
    precision: String,
    max_batch: u32,
}

fn subject(plan: &Plan) -> Result<Subject> {
    let rt = Runtime::create()?;
    let index = rt.find(&plan.device)?;
    let d = rt.device_info(index)?;
    let host_cpu = rt.cpu()?.map(|c| field(&c.name)).unwrap_or_default();
    let context = rt.context(index)?;
    let model = context.load(&plan.bundle)?;
    let mi = model.info()?;
    if mi.task != turbo::TURBO_TASK_EMBED {
        return Err(format!("--bundle {}: not an embedding bundle", plan.bundle.display()));
    }
    let si = model.session(plan.max_batch, 0, 0)?.info()?;
    if si.max_batch < 2 {
        return Err(format!("a session of this bundle takes {} row: nothing to batch", si.max_batch));
    }
    Ok(Subject {
        index,
        host_cpu,
        settings: library_settings(&field(&d.backend), &si),
        d,
        bundle: BundleId {
            model_id: field(&mi.model_id),
            revision: field(&mi.revision),
            manifest_sha256: field(&mi.manifest_sha256),
            artifact_sha256: field(&mi.artifact_sha256),
            tokenizer_sha256: field(&mi.tokenizer_sha256),
        },
        precision: record::precision_name(si.precision).ok_or("precision is not a TURBO_PRECISION_* value")?.into(),
        max_batch: si.max_batch,
    })
}

/// The non-empty lines of the goldens inputs of `SETS` under the
/// repository at `top`, set by set and file by file in name order: the
/// same texts on every machine. With them, what a record says of them.
pub fn texts(top: &Path) -> Result<(Vec<String>, Workload)> {
    let mut lines = Vec::new();
    for set in SETS {
        let dir = top.join("analysis/goldens/data/inputs").join(set);
        let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        names.retain(|p| p.extension().is_some_and(|x| x == "txt"));
        names.sort();
        for p in &names {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            lines.extend(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned));
        }
    }
    if lines.is_empty() {
        return Err(format!("{}: no text under analysis/goldens/data/inputs", top.display()));
    }
    let workload = Workload {
        source: format!("the non-empty lines of analysis/goldens/data/inputs/{{{}}} in name order", SETS.join(",")),
        texts: lines.len() as u64,
        bytes: lines.iter().map(|l| l.len() as u64).sum(),
        sha256: sha256_hex(lines.join("\n").as_bytes()),
        rows_per_call: 1,
        priority: LANE.into(),
    };
    Ok((lines, workload))
}

/// Serves the bundle as both sides, loaded.
async fn serve(plan: &Plan, device: u32) -> Result<Server> {
    let bundle = plan.bundle.to_str().ok_or("--bundle is not UTF-8")?;
    let model = |name: &str| ModelConfig {
        bundle: bundle.to_owned(),
        name: Some(name.into()),
        device: ServedOn::Index(device),
        precision: 0,
        max_batch: plan.max_batch,
        max_seq: 0,
        sessions: plan.sessions,
    };
    let batching = BatchingConfig { model: Some(BATCHED.into()), ..plan.batching.clone() };
    let serve = Serve { batching: vec![batching], ..Serve::default() };
    let listen = std::net::SocketAddr::from(([127, 0, 0, 1], 0));
    let server = Server::start(listen, vec![model(PLAIN), model(BATCHED)], DEFAULT_MAX_MESSAGE_BYTES, serve).await?;
    server.load().await?;
    Ok(server)
}

fn request(model: &str, text: &str) -> ModelInferRequest {
    ModelInferRequest {
        model_name: model.into(),
        inputs: vec![InferInputTensor {
            name: "texts".into(),
            datatype: "BYTES".into(),
            shape: vec![1],
            contents: Some(InferTensorContents {
                bytes_contents: vec![text.as_bytes().to_vec()],
                ..Default::default()
            }),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// What one client saw of the timed window.
#[derive(Default)]
struct Tally {
    latencies_ms: Vec<f64>,
    failed: u64,
    error: Option<String>,
}

/// One closed loop: a call, its answer, the next call, from text `next`
/// on, until the round is done. A call counts when it began and was
/// answered inside the timed window.
async fn client(
    mut k: GrpcInferenceServiceClient<Channel>,
    model: &'static str,
    texts: Arc<Vec<String>>,
    mut next: usize,
    phase: Arc<AtomicU8>,
) -> Tally {
    let mut tally = Tally::default();
    loop {
        let began = phase.load(Ordering::Acquire);
        if began == DONE {
            return tally;
        }
        let mut req = Request::new(request(model, &texts[next % texts.len()]));
        req.metadata_mut().insert(PRIORITY_HEADER, MetadataValue::from_static(LANE));
        next += 1;
        let sent = Instant::now();
        let out = k.model_infer(req).await;
        let ms = sent.elapsed().as_secs_f64() * 1e3;
        let timed = began == TIMED && phase.load(Ordering::Acquire) == TIMED;
        match out {
            Ok(_) if timed => tally.latencies_ms.push(ms),
            Ok(_) => {}
            Err(e) => {
                tally.failed += u64::from(timed);
                tally.error.get_or_insert_with(|| e.to_string());
                tokio::task::yield_now().await;
            }
        }
    }
}

/// Forward passes `model` has run and the rows they held, off the
/// server's metrics page.
fn counters(server: &Server, model: &str) -> Result<(u64, u64)> {
    let page = server.metrics();
    let read = |family: &str| -> Result<u64> {
        let series = format!("{family}{{model=\"{model}\"}} ");
        match page.lines().find_map(|l| l.strip_prefix(series.as_str())) {
            Some(v) => v.parse::<f64>().map(|v| v as u64).map_err(|e| format!("{series}{v}: {e}")),
            None => Ok(0),
        }
    };
    Ok((read("turbo_kserve_model_device_seconds_count")?, read("turbo_kserve_batch_size_sum")?))
}

/// One warm phase and one timed window of `clients` clients on `model`.
async fn round(
    server: &Server,
    model: &'static str,
    clients: u32,
    texts: &Arc<Vec<String>>,
    plan: &Plan,
    clock: &mut Window,
) -> Result<Run> {
    let phase = Arc::new(AtomicU8::new(WARM));
    let mut tasks = Vec::new();
    for c in 0..clients as usize {
        let channel = Channel::from_shared(format!("http://{}", server.local_addr()))
            .map_err(|e| e.to_string())?
            .connect()
            .await
            .map_err(|e| format!("connect to the server: {e}"))?;
        let k = GrpcInferenceServiceClient::new(channel);
        tasks.push(tokio::spawn(client(k, model, texts.clone(), c * 7, phase.clone())));
    }
    tokio::time::sleep(plan.warm).await;
    clock.before_timed();
    let before = counters(server, model)?;
    phase.store(TIMED, Ordering::Release);
    let started = Instant::now();
    tokio::time::sleep(plan.window).await;
    phase.store(DONE, Ordering::Release);
    let seconds = started.elapsed().as_secs_f64();
    let after = counters(server, model)?;
    clock.after_timed();

    let mut latencies = Vec::new();
    let mut failed = 0;
    for task in tasks {
        let tally = task.await.map_err(|e| format!("a client stopped: {e}"))?;
        if let Some(e) = &tally.error {
            eprintln!("{model}, {clients} clients: a call failed: {e}");
        }
        latencies.extend(tally.latencies_ms);
        failed += tally.failed;
    }
    if latencies.is_empty() {
        return Err(format!("{model}, {clients} clients: no call was answered in {seconds:.3} s"));
    }
    latencies.sort_by(f64::total_cmp);
    let calls = latencies.len() as u64;
    let (forward_passes, rows) = (after.0 - before.0, after.1 - before.1);
    Ok(Run {
        clients,
        batching: model == BATCHED,
        calls,
        failed,
        seconds,
        calls_per_second: calls as f64 / seconds,
        latency_ms: Latency {
            mean: latencies.iter().sum::<f64>() / calls as f64,
            p50: percentile(&latencies, 50.0),
            p99: percentile(&latencies, 99.0),
        },
        forward_passes,
        rows,
        rows_per_pass: if forward_passes == 0 { 0.0 } else { rows as f64 / forward_passes as f64 },
    })
}

/// For each client count, `rounds` rounds of each side, the side that
/// goes first alternating; a side's run is its median round by calls
/// per second.
async fn rounds(plan: &Plan, device: u32, texts: Vec<String>, clock: &mut Window) -> Result<Vec<Run>> {
    let server = serve(plan, device).await?;
    let texts = Arc::new(texts);
    let mut runs = Vec::new();
    for &clients in &plan.clients {
        let mut sides: [Vec<Run>; 2] = [Vec::new(), Vec::new()];
        for r in 0..plan.rounds {
            for side in if r % 2 == 0 { [0, 1] } else { [1, 0] } {
                let run = round(&server, [PLAIN, BATCHED][side], clients, &texts, plan, clock).await?;
                eprintln!(
                    "{clients} clients, {}: {:.1} calls/s, p50 {:.2} ms, p99 {:.2} ms, {:.2} rows a pass",
                    [PLAIN, BATCHED][side],
                    run.calls_per_second,
                    run.latency_ms.p50,
                    run.latency_ms.p99,
                    run.rows_per_pass
                );
                sides[side].push(run);
            }
        }
        for mut side in sides {
            side.sort_by(|a, b| a.calls_per_second.total_cmp(&b.calls_per_second));
            runs.push(side.swap_remove(side.len() / 2));
        }
    }
    server.stop().await;
    Ok(runs)
}

/// Runs `plan` with the clients sending `texts`.
pub fn measure(plan: &Plan, texts: Vec<String>) -> Result<Measured> {
    if plan.rounds == 0 {
        return Err("--rounds 0: nothing would be timed".into());
    }
    if plan.clients.is_empty() || plan.clients.contains(&0) || !plan.clients.is_sorted_by(|a, b| a < b) {
        return Err("--clients: one or more client counts, each above 0, ascending".into());
    }
    if plan.sessions == 0 || plan.batching.max_queue_delay_us == 0 || plan.window.is_zero() {
        return Err("--sessions, --max-queue-delay-us and --seconds must each be above 0".into());
    }
    let s = subject(plan)?;
    let backend = field(&s.d.backend);
    let mut clock = Window::new(backend.clone(), plan.clients.len() * plan.rounds as usize * 2);
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    let runs = rt.block_on(rounds(plan, s.index, texts, &mut clock))?;
    Ok(Measured {
        machine: Machine { arch: field(&s.d.arch), host_cpu: s.host_cpu, os: std::env::consts::OS.into() },
        device: device(&s.d, backend, clock.finish()),
        settings: s.settings,
        bundle: s.bundle,
        precision: s.precision,
        max_batch: s.max_batch,
        runs,
    })
}

fn device(d: &turbo::turbo_device_info, backend: String, clock: Option<GpuClock>) -> Device {
    Device {
        backend,
        kind: crate::kind_name(d.kind).into(),
        name: field(&d.name),
        vendor: field(&d.vendor),
        driver_version: field(&d.driver_version),
        runtime_version: field(&d.runtime_version),
        memory_total: d.memory_total,
        clock,
    }
}

/// The command line's plan, its repository and its out directory.
fn parse(args: &[String]) -> Result<(Plan, PathBuf, Option<PathBuf>)> {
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
    let rounds = number("--rounds", 3)?;
    if rounds == 0 {
        return Err("--rounds 0: nothing would be timed".into());
    }
    let clients = given.get("--clients").copied().unwrap_or("1,8,64");
    let clients: Vec<u32> =
        clients.split(',').map(|c| c.parse().map_err(|e| format!("--clients {c}: {e}"))).collect::<Result<_>>()?;
    // The server's own reading of the flag, so the tool refuses what it would.
    let mut batching = format!("max_queue_delay_us={}", number("--max-queue-delay-us", 2000)?);
    for (name, key) in [("--preferred-batch-sizes", "preferred_batch_sizes"), ("--max-queued-rows", "max_queued_rows")]
    {
        if let Some(v) = given.get(name) {
            batching.push_str(&format!(",{key}={v}"));
        }
    }
    let mut batching = BatchingConfig::parse(&batching)?;
    if batching.max_queued_rows == 0 {
        batching.max_queued_rows = DEFAULT_MAX_QUEUED_ROWS;
    }
    let plan = Plan {
        bundle: PathBuf::from(given.get("--bundle").ok_or_else(|| format!("--bundle is required\n{USAGE}"))?),
        device: given.get("--device").copied().unwrap_or("cpu").to_owned(),
        sessions: number("--sessions", 1)?,
        max_batch: number("--max-batch", 0)?,
        clients,
        warm: Duration::from_secs(u64::from(number("--warm-seconds", 2)?)),
        window: Duration::from_secs(u64::from(number("--seconds", 10)?)),
        rounds,
        batching,
    };
    let repo =
        given.get("--repo").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".."), |r| PathBuf::from(*r));
    Ok((plan, repo, given.get("--out").map(|o| PathBuf::from(*o))))
}

/// The command a record names, with paths as placeholders.
fn command(plan: &Plan) -> String {
    let clients: Vec<String> = plan.clients.iter().map(u32::to_string).collect();
    let preferred: Vec<String> = plan.batching.preferred_batch_sizes.iter().map(u32::to_string).collect();
    let preferred =
        if preferred.is_empty() { String::new() } else { format!(" --preferred-batch-sizes {}", preferred.join(":")) };
    format!(
        "turbo-bench serving --bundle <bundle> --device {} --sessions {} --max-batch {} --clients {} --seconds {} \
         --warm-seconds {} --rounds {} --max-queue-delay-us {}{preferred} --max-queued-rows {} --repo <repo> \
         --out <dir>",
        plan.device,
        plan.sessions,
        plan.max_batch,
        clients.join(","),
        plan.window.as_secs(),
        plan.warm.as_secs(),
        plan.rounds,
        plan.batching.max_queue_delay_us,
        plan.batching.max_queued_rows,
    )
}

pub(super) fn cmd(args: &[String]) -> Result<()> {
    let (plan, repo, out) = parse(args)?;
    // Refused before anything is measured, and checked again after.
    let before = git::provenance(&repo)?;
    check_build(&before.commit, BUILD_COMMIT, BUILD_CHANGES)?;
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    check_not_testdata(&plan.bundle, &[workspace.join("testdata"), repo.join("testdata")])?;
    let recorded_at = utc(SystemTime::now());
    let (lines, workload) = texts(Path::new(&before.top))?;
    let m = measure(&plan, lines)?;
    let after = git::provenance(&repo)?;
    if after != before {
        return Err(format!("the working tree moved from {} to {} during the run", before.commit, after.commit));
    }
    let r = ServingRecord {
        record_version: SERVING_RECORD_VERSION,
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
            "one turbo-kserve server in the tool's process on a loopback port, the bundle loaded twice on the \
             device, as a model with request batching and one without, {} session(s) each; closed-loop clients \
             in the same process, each on its own connection, one text a call with {PRIORITY_HEADER}: {LANE}; \
             per client count and round the two sides in turn, the side that goes first alternating; {} s warm, \
             then a {} s window; a call counts when it began and was answered inside the window",
            plan.sessions,
            plan.warm.as_secs(),
            plan.window.as_secs()
        ),
        command: command(&plan),
        mode: "batching".into(),
        bundle: m.bundle,
        precision: m.precision,
        sessions: plan.sessions,
        max_batch: m.max_batch,
        batching: Batching {
            max_queue_delay_us: plan.batching.max_queue_delay_us,
            preferred_batch_sizes: plan.batching.preferred_batch_sizes.clone(),
            max_queued_rows: plan.batching.max_queued_rows,
        },
        workload,
        rounds: plan.rounds,
        runs: m.runs,
    };
    let path = write(&r, &out.unwrap_or_else(|| Path::new(&after.top).join(SERVING_DIR)))?;
    println!("{}", path.display());
    Ok(())
}
