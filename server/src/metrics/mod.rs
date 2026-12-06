//! Prometheus metrics collection, Tower gRPC instrumentation middleware, and
//! HTTP `/metrics` exposition endpoint (issue `#1300`).

mod http;
mod outcomes;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use tokio_stream::Stream;
use tonic::Code;

use crate::state::{Served, State};

#[derive(Clone)]
pub(crate) struct DeviceQueue {
    metrics: Arc<Metrics>,
    label: DeviceLabel,
}

impl DeviceQueue {
    pub(crate) fn for_package(state: &State, served: &Served) -> Option<Self> {
        served.placement.get().map(|p| Self { metrics: Arc::clone(&state.metrics), label: p.label })
    }

    pub(crate) fn enter(&self, count: usize) -> DeviceQueueGuard<'_> {
        self.metrics.add_device_queue(self.label, count);
        DeviceQueueGuard { queue: self, count }
    }
}

pub(crate) struct DeviceQueueGuard<'a> {
    queue: &'a DeviceQueue,
    count: usize,
}

impl Drop for DeviceQueueGuard<'_> {
    fn drop(&mut self) {
        self.queue.metrics.sub_device_queue(self.queue.label, self.count);
    }
}

pub(crate) use self::http::{MetricsLayer, start_http_listener};
pub(crate) use self::outcomes::{StepOutcome, StepTally, failure_code};

const LATENCY_BUCKETS: [f64; 14] =
    [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];

const BATCH_BUCKETS: [u64; 9] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

#[derive(Default)]
struct LatencyHist {
    buckets: [u64; LATENCY_BUCKETS.len()],
    sum: f64,
    count: u64,
}

impl LatencyHist {
    fn observe(&mut self, secs: f64) {
        for (b, &bound) in self.buckets.iter_mut().zip(&LATENCY_BUCKETS) {
            if secs <= bound {
                *b += 1;
            }
        }
        self.sum += secs;
        self.count += 1;
    }
}

#[derive(Default)]
struct BatchHist {
    buckets: [u64; BATCH_BUCKETS.len()],
    sum: u64,
    count: u64,
}

impl BatchHist {
    fn observe(&mut self, n: usize) {
        let v = n as u64;
        for (b, &bound) in self.buckets.iter_mut().zip(&BATCH_BUCKETS) {
            if v <= bound {
                *b += 1;
            }
        }
        self.sum += v;
        self.count += 1;
    }
}

/// Identifies one runtime device in Prometheus series (`#2515`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceLabel {
    pub device: u32,
    pub backend: &'static str,
    pub kind: &'static str,
}

/// Server-wide Prometheus metrics registry.
#[derive(Default)]
pub struct Metrics {
    rpc_counts: Mutex<BTreeMap<(String, String, &'static str), u64>>,
    rpc_durations: Mutex<BTreeMap<(String, String), LatencyHist>>,
    inflight_streams: AtomicUsize,
    inflight_documents: AtomicUsize,
    batch_sizes: Mutex<BatchHist>,
    device_queued: Mutex<BTreeMap<DeviceLabel, usize>>,
    bundle_loads_ok: AtomicU64,
    bundle_loads_err: AtomicU64,
    bundle_unloads: AtomicU64,
    cancelled_before_exec: AtomicU64,
    outcomes: outcomes::Outcomes,
    /// The forwarder to the downstream sink, when the server has one:
    /// its counts are part of every scrape (issue #2513).
    sink: std::sync::OnceLock<Arc<crate::sink::SinkForwarder>>,
}

impl Metrics {
    /// Creates an empty [`Metrics`] registry.
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Makes the sink forwarder's counts part of every scrape.
    pub(crate) fn bind_sink(&self, sink: Arc<crate::sink::SinkForwarder>) {
        let _ = self.sink.set(sink);
    }

    /// Records completion of one gRPC call.
    pub fn record_rpc(&self, service: &str, method: &str, code: Code, elapsed: Duration) {
        let code_str = http::code_name(code);
        {
            let mut counts = self.rpc_counts.lock().unwrap_or_else(|e| e.into_inner());
            *counts.entry((service.to_owned(), method.to_owned(), code_str)).or_insert(0) += 1;
        }
        {
            let mut durs = self.rpc_durations.lock().unwrap_or_else(|e| e.into_inner());
            durs.entry((service.to_owned(), method.to_owned())).or_default().observe(elapsed.as_secs_f64());
        }
    }

    /// Records the size of one executed inference batch.
    pub fn record_batch_size(&self, batch_size: usize) {
        if batch_size == 0 {
            return;
        }
        self.batch_sizes.lock().unwrap_or_else(|e| e.into_inner()).observe(batch_size);
    }

    /// Records a bundle load attempt (`ok = true` on success, `false` on failure).
    pub fn record_bundle_load(&self, ok: bool) {
        if ok {
            self.bundle_loads_ok.fetch_add(1, Ordering::Relaxed);
        } else {
            self.bundle_loads_err.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Records a bundle unload (`UnloadBundle`).
    pub fn record_bundle_unload(&self) {
        self.bundle_unloads.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a call ended before device execution: cancelled, expired, or
    /// a stream that ended with documents no session was given, whatever
    /// ended it (`#2346`, `#2722`).
    pub fn record_cancelled_before_exec(&self) {
        self.cancelled_before_exec.fetch_add(1, Ordering::Relaxed);
    }

    /// Records one document answered inside a streaming call: `None` for
    /// a result, the turbo status for a failure (#2517 F11).
    pub(crate) fn record_document(&self, method: &'static str, turbo_code: Option<i32>) {
        self.outcomes.document(method, turbo_code);
    }

    /// Records one progressive step's outcome (#2517 F11).
    pub(crate) fn record_step(&self, step: &str, outcome: StepOutcome, turbo_code: i32) {
        self.outcomes.step(step, outcome, turbo_code);
    }

    /// Total requests aborted before device execution (`#2346`).
    pub fn cancelled_before_exec(&self) -> u64 {
        self.cancelled_before_exec.load(Ordering::Relaxed)
    }

    /// Increments the in-flight stream gauge until the returned guard is dropped.
    pub fn track_stream(self: &Arc<Self>) -> StreamGuard {
        self.inflight_streams.fetch_add(1, Ordering::Relaxed);
        StreamGuard { metrics: Arc::clone(self) }
    }

    /// Increments the in-flight document gauge (and optional device queue depth)
    /// until the returned guard is dropped.
    pub fn track_docs(self: &Arc<Self>, count: usize, device: Option<DeviceLabel>) -> DocGuard {
        self.inflight_documents.fetch_add(count, Ordering::Relaxed);
        if let Some(d) = device {
            self.add_device_queue(d, count);
        }
        DocGuard { metrics: Arc::clone(self), count, device }
    }

    pub(crate) fn add_device_queue(&self, device: DeviceLabel, count: usize) {
        let mut map = self.device_queued.lock().unwrap_or_else(|e| e.into_inner());
        *map.entry(device).or_insert(0) += count;
    }

    pub(crate) fn sub_device_queue(&self, device: DeviceLabel, count: usize) {
        let mut map = self.device_queued.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = map.get_mut(&device) {
            *v = v.saturating_sub(count);
        }
    }

    /// Renders all metrics in Prometheus text exposition format (`0.0.4`).
    pub(crate) fn render(&self, state: &State) -> String {
        let mut out = String::with_capacity(4096);

        let _ = writeln!(
            out,
            "# HELP turbo_kserve_rpc_requests_total Total gRPC requests completed by service, method, and status code."
        );
        let _ = writeln!(out, "# TYPE turbo_kserve_rpc_requests_total counter");
        {
            let counts = self.rpc_counts.lock().unwrap_or_else(|e| e.into_inner());
            for ((svc, method, code), count) in counts.iter() {
                let _ = writeln!(
                    out,
                    "turbo_kserve_rpc_requests_total{{service=\"{svc}\",method=\"{method}\",code=\"{code}\"}} {count}"
                );
            }
        }

        let _ = writeln!(
            out,
            "# HELP turbo_kserve_rpc_duration_seconds gRPC request latency in seconds by service and method."
        );
        let _ = writeln!(out, "# TYPE turbo_kserve_rpc_duration_seconds histogram");
        {
            let durs = self.rpc_durations.lock().unwrap_or_else(|e| e.into_inner());
            for ((svc, method), h) in durs.iter() {
                for (b, &bound) in h.buckets.iter().zip(&LATENCY_BUCKETS) {
                    let _ = writeln!(
                        out,
                        "turbo_kserve_rpc_duration_seconds_bucket{{service=\"{svc}\",method=\"{method}\",le=\"{bound}\"}} {b}"
                    );
                }
                let _ = writeln!(
                    out,
                    "turbo_kserve_rpc_duration_seconds_bucket{{service=\"{svc}\",method=\"{method}\",le=\"+Inf\"}} {}",
                    h.count
                );
                let _ = writeln!(
                    out,
                    "turbo_kserve_rpc_duration_seconds_sum{{service=\"{svc}\",method=\"{method}\"}} {:.6}",
                    h.sum
                );
                let _ = writeln!(
                    out,
                    "turbo_kserve_rpc_duration_seconds_count{{service=\"{svc}\",method=\"{method}\"}} {}",
                    h.count
                );
            }
        }

        let streams = self.inflight_streams.load(Ordering::Relaxed);
        let docs = self.inflight_documents.load(Ordering::Relaxed);
        let stream_stats = state.stream.stats();
        let _ = writeln!(out, "# HELP turbo_kserve_inflight_streams Number of active streaming RPCs.");
        let _ = writeln!(out, "# TYPE turbo_kserve_inflight_streams gauge");
        let _ = writeln!(out, "turbo_kserve_inflight_streams {streams}");

        let _ = writeln!(out, "# HELP turbo_kserve_inflight_documents Number of documents currently in flight.");
        let _ = writeln!(out, "# TYPE turbo_kserve_inflight_documents gauge");
        let _ = writeln!(out, "turbo_kserve_inflight_documents {docs}");

        let _ = writeln!(
            out,
            "# HELP turbo_kserve_queued_documents Number of stream documents currently admitted and awaiting completion."
        );
        let _ = writeln!(out, "# TYPE turbo_kserve_queued_documents gauge");
        let _ = writeln!(out, "turbo_kserve_queued_documents {}", stream_stats.queued_items);

        let _ = writeln!(
            out,
            "# HELP turbo_kserve_queued_bytes Bytes of stream documents currently admitted and awaiting completion."
        );
        let _ = writeln!(out, "# TYPE turbo_kserve_queued_bytes gauge");
        let _ = writeln!(out, "turbo_kserve_queued_bytes {}", stream_stats.queued_bytes);

        let _ = writeln!(out, "# HELP turbo_kserve_batch_size Inference batch size distribution.");
        let _ = writeln!(out, "# TYPE turbo_kserve_batch_size histogram");
        {
            let b = self.batch_sizes.lock().unwrap_or_else(|e| e.into_inner());
            for (cnt, &bound) in b.buckets.iter().zip(&BATCH_BUCKETS) {
                let _ = writeln!(out, "turbo_kserve_batch_size_bucket{{le=\"{bound}\"}} {cnt}");
            }
            let _ = writeln!(out, "turbo_kserve_batch_size_bucket{{le=\"+Inf\"}} {}", b.count);
            let _ = writeln!(out, "turbo_kserve_batch_size_sum {}", b.sum);
            let _ = writeln!(out, "turbo_kserve_batch_size_count {}", b.count);
        }

        let mut device_stats: BTreeMap<DeviceLabel, DeviceStats> = BTreeMap::new();
        {
            let q = self.device_queued.lock().unwrap_or_else(|e| e.into_inner());
            for (&dev, &depth) in q.iter() {
                device_stats.entry(dev).or_default().depth += depth;
            }
        }
        let mut loaded_count = 0usize;
        for served in state.listing() {
            if let Some(loaded) = served.loaded.get() {
                loaded_count += 1;
                let total = loaded.slots.len();
                let idle = loaded.idle_len();
                let active = total.saturating_sub(idle);
                let entry = device_stats.entry(loaded.device_label).or_default();
                entry.active += active;
                entry.idle += idle;
            } else if crate::state::gliner::is_loaded(&served) {
                loaded_count += 1;
                if let Some(p) = served.placement.get() {
                    let entry = device_stats.entry(p.label).or_default();
                    let status = served
                        .gliner
                        .get()
                        .and_then(|model| model.encoder_session_status())
                        .or_else(|| served.relations.get().and_then(|model| model.encoder_session_status()));
                    if let Some(status) = status {
                        entry.record_package_session(status);
                    }
                }
            }
        }

        render_devices(&mut out, &device_stats);

        let loads_ok = self.bundle_loads_ok.load(Ordering::Relaxed);
        let loads_err = self.bundle_loads_err.load(Ordering::Relaxed);
        let unloads = self.bundle_unloads.load(Ordering::Relaxed);
        let _ = writeln!(out, "# HELP turbo_kserve_bundle_loads_total Total bundle load attempts by status.");
        let _ = writeln!(out, "# TYPE turbo_kserve_bundle_loads_total counter");
        let _ = writeln!(out, "turbo_kserve_bundle_loads_total{{status=\"ok\"}} {loads_ok}");
        let _ = writeln!(out, "turbo_kserve_bundle_loads_total{{status=\"error\"}} {loads_err}");

        let _ = writeln!(out, "# HELP turbo_kserve_bundle_unloads_total Total bundles unloaded.");
        let _ = writeln!(out, "# TYPE turbo_kserve_bundle_unloads_total counter");
        let _ = writeln!(out, "turbo_kserve_bundle_unloads_total {unloads}");

        let _ = writeln!(out, "# HELP turbo_kserve_loaded_bundles Number of currently loaded model bundles.");
        let _ = writeln!(out, "# TYPE turbo_kserve_loaded_bundles gauge");
        let _ = writeln!(out, "turbo_kserve_loaded_bundles {loaded_count}");

        let cancelled = self.cancelled_before_exec.load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "# HELP turbo_kserve_cancelled_before_exec_total Calls ended before device execution: cancelled, expired, or a stream that ended with documents no session was given."
        );
        let _ = writeln!(out, "# TYPE turbo_kserve_cancelled_before_exec_total counter");
        let _ = writeln!(out, "turbo_kserve_cancelled_before_exec_total {cancelled}");

        self.outcomes.render(&mut out);
        if let Some(sink) = self.sink.get() {
            crate::sink::render(&mut out, &sink.stats());
        }

        out
    }
}

/// RAII guard tracking one active server/bidi stream.
pub struct StreamGuard {
    metrics: Arc<Metrics>,
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        self.metrics.inflight_streams.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Stream wrapper holding a [`StreamGuard`] for the stream's lifetime.
pub struct TrackedStream<S> {
    inner: Pin<Box<S>>,
    _guard: StreamGuard,
}

impl<S> TrackedStream<S> {
    pub fn new(inner: S, guard: StreamGuard) -> Self {
        Self { inner: Box::pin(inner), _guard: guard }
    }
}

impl<S: Stream> Stream for TrackedStream<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}

/// RAII guard tracking in-flight documents and optional device queue depth.
pub struct DocGuard {
    metrics: Arc<Metrics>,
    count: usize,
    device: Option<DeviceLabel>,
}

impl DocGuard {
    /// Binds this document guard to `device` once the target model is resolved.
    pub fn bind_device(&mut self, device: DeviceLabel) {
        if self.device.is_none() {
            self.metrics.add_device_queue(device, self.count);
            self.device = Some(device);
        }
    }
}

impl Drop for DocGuard {
    fn drop(&mut self) {
        self.metrics.inflight_documents.fetch_sub(self.count, Ordering::Relaxed);
        if let Some(d) = self.device {
            self.metrics.sub_device_queue(d, self.count);
        }
    }
}

#[cfg(test)]
mod device_queue_tests {
    use super::*;

    #[test]
    fn overlapping_package_work_releases_its_own_queue_charge_on_error() {
        let metrics = Arc::new(Metrics::default());
        let label = DeviceLabel { device: 0, backend: "cpu", kind: "cpu" };
        let queue = DeviceQueue { metrics: Arc::clone(&metrics), label };
        let depth = || metrics.device_queued.lock().unwrap().get(&label).copied().unwrap_or(0);
        {
            let _first = queue.enter(2);
            let fail = || -> Result<(), ()> {
                let _second = queue.enter(1);
                assert_eq!(depth(), 3);
                Err(())
            };
            assert!(fail().is_err());
            assert_eq!(depth(), 2);
        }
        assert_eq!(depth(), 0);
    }
}

#[derive(Default)]
struct DeviceStats {
    depth: usize,
    active: usize,
    idle: usize,
    poisoned: usize,
}

impl DeviceStats {
    fn record_package_session(&mut self, status: turbo_analysis_embed::encoder::SessionRunStatus) {
        self.active += usize::from(status.active);
        self.idle += usize::from(!status.active);
        self.poisoned += usize::from(status.poisoned);
    }
}

fn render_devices(out: &mut String, device_stats: &BTreeMap<DeviceLabel, DeviceStats>) {
    let _ = writeln!(
        out,
        "# HELP turbo_kserve_device_queue_depth Number of documents queued or executing per runtime device."
    );
    let _ = writeln!(out, "# TYPE turbo_kserve_device_queue_depth gauge");
    for (dev, stats) in device_stats {
        let depth = stats.depth;
        let (d, b, k) = (dev.device, dev.backend, dev.kind);
        let _ = writeln!(out, "turbo_kserve_device_queue_depth{{device=\"{d}\",backend=\"{b}\",kind=\"{k}\"}} {depth}");
    }

    let _ = writeln!(
        out,
        "# HELP turbo_kserve_device_active_sessions Number of held sessions currently executing per runtime device."
    );
    let _ = writeln!(out, "# TYPE turbo_kserve_device_active_sessions gauge");
    for (dev, stats) in device_stats {
        let active = stats.active;
        let (d, b, k) = (dev.device, dev.backend, dev.kind);
        let _ = writeln!(
            out,
            "turbo_kserve_device_active_sessions{{device=\"{d}\",backend=\"{b}\",kind=\"{k}\"}} {active}"
        );
    }

    let _ =
        writeln!(out, "# HELP turbo_kserve_device_idle_sessions Number of idle sessions available per runtime device.");
    let _ = writeln!(out, "# TYPE turbo_kserve_device_idle_sessions gauge");
    for (dev, stats) in device_stats {
        let idle = stats.idle;
        let (d, b, k) = (dev.device, dev.backend, dev.kind);
        let _ =
            writeln!(out, "turbo_kserve_device_idle_sessions{{device=\"{d}\",backend=\"{b}\",kind=\"{k}\"}} {idle}");
    }

    let _ = writeln!(
        out,
        "# HELP turbo_kserve_device_poisoned_package_sessions Loaded package encoder sessions with a poisoned run mutex per runtime device."
    );
    let _ = writeln!(out, "# TYPE turbo_kserve_device_poisoned_package_sessions gauge");
    for (dev, stats) in device_stats {
        let (d, b, k) = (dev.device, dev.backend, dev.kind);
        let _ = writeln!(
            out,
            "turbo_kserve_device_poisoned_package_sessions{{device=\"{d}\",backend=\"{b}\",kind=\"{k}\"}} {}",
            stats.poisoned
        );
    }
}

#[cfg(test)]
#[test]
fn package_session_scrape_tracks_activity_and_poisoning() {
    use turbo_analysis_embed::encoder::SessionRun;

    let run = SessionRun::new(());
    let scrape = |active, idle, poisoned| {
        let mut stats = DeviceStats::default();
        stats.record_package_session(run.status());
        let label = DeviceLabel { device: 0, backend: "cpu", kind: "cpu" };
        let mut out = String::new();
        render_devices(&mut out, &BTreeMap::from([(label, stats)]));
        for (metric, count) in
            [("active_sessions", active), ("idle_sessions", idle), ("poisoned_package_sessions", poisoned)]
        {
            let expected = format!("turbo_kserve_device_{metric}{{device=\"0\",backend=\"cpu\",kind=\"cpu\"}} {count}");
            assert!(out.lines().any(|line| line == expected), "{expected} missing from {out}");
        }
    };

    scrape(0, 1, 0);
    run.with_run(|()| scrape(1, 0, 0));
    assert!(std::panic::catch_unwind(|| run.with_run(|()| panic!("run unwound"))).is_err());
    scrape(0, 1, 1);
    run.with_run(|()| scrape(1, 0, 1));
    scrape(0, 1, 1);
}
