//! Prometheus metrics collection, Tower gRPC instrumentation middleware, and
//! HTTP `/metrics` exposition endpoint (issue `#1300`).

mod device_queue;
mod devices;
mod expo;
mod hist;
mod http;
mod model;
mod outcomes;
mod process;
mod render;
mod scrape;

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use tokio_stream::Stream;
use tonic::Code;

pub(crate) use self::device_queue::DeviceQueue;
pub(crate) use self::expo::{Expo, Format, Kind};
use self::hist::{BatchHist, LatencyHist};
pub(crate) use self::http::MetricsLayer;
pub(crate) use self::model::{Lane, ModelMetrics, Refusal};
pub(crate) use self::outcomes::{StepOutcome, StepTally, failure_code};
pub(crate) use self::scrape::start_http_listener;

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
    /// (method, status code) to its call count and durations. One map,
    /// so a scrape never shows a count without its histogram.
    rpcs: Mutex<BTreeMap<(&'static str, &'static str), LatencyHist>>,
    inflight_streams: AtomicUsize,
    inflight_documents: AtomicUsize,
    /// Batches that ran no model (`AnalyzeStream` document graphs).
    batch_sizes: Mutex<BatchHist>,
    /// The per-model series, by served name (#3240).
    models: Mutex<BTreeMap<String, Arc<ModelMetrics>>>,
    started: process::Started,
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

    /// Records completion of one gRPC call. `method` is the call's
    /// fully-qualified `package.Service/Method`, or `_OTHER` for a path
    /// the protos do not define.
    pub fn record_rpc(&self, method: &'static str, code: Code, elapsed: Duration) {
        let mut rpcs = self.rpcs.lock().unwrap_or_else(|e| e.into_inner());
        rpcs.entry((method, http::code_name(code))).or_default().observe(elapsed.as_secs_f64());
    }

    /// Records the size of one executed batch that ran no model; a
    /// model's batches are counted by its own series (`Loaded::run`).
    pub fn record_batch_size(&self, batch_size: usize) {
        if batch_size == 0 {
            return;
        }
        self.batch_sizes.lock().unwrap_or_else(|e| e.into_inner()).observe(batch_size);
    }

    /// Lists a loaded model's series in the scrape under its served name.
    pub(crate) fn serve_model(&self, name: &str, series: Arc<ModelMetrics>) {
        self.models.lock().unwrap_or_else(|e| e.into_inner()).insert(name.to_owned(), series);
    }

    /// Drops the series of a model that is no longer served, so names
    /// loaded and unloaded over time do not pile up in the scrape. A name
    /// already served again by a newer load keeps that load's series.
    pub(crate) fn forget_model(&self, name: &str, series: &Arc<ModelMetrics>) {
        let mut models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        if models.get(name).is_some_and(|listed| Arc::ptr_eq(listed, series)) {
            models.remove(name);
        }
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
mod package_tests;
