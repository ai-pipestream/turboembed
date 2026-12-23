//! One scrape: every family, in either exposition format (docs/metrics.md
//! lists them in this order).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use super::devices::{self, DeviceStats};
use super::expo::{Expo, Format, Kind};
use super::model::Scraped;
use super::{DeviceLabel, Metrics, model, process};
use crate::state::State;

impl Metrics {
    /// Renders all metrics in `format`.
    pub(crate) fn render(&self, state: &State, format: Format) -> String {
        let mut out = Expo::new(format);
        process::render(&mut out, &self.started);

        {
            let rpcs = self.rpcs.lock().unwrap_or_else(|e| e.into_inner());
            let labels = |(method, code): &(&str, &str)| {
                format!("rpc_system_name=\"grpc\",rpc_method=\"{method}\",rpc_status_code=\"{code}\"")
            };
            out.family(
                "turbo_kserve_rpc_requests_total",
                Kind::Counter,
                "Total gRPC calls completed, by method and status code.",
            );
            for (key, h) in rpcs.iter() {
                out.sample("turbo_kserve_rpc_requests_total", &labels(key), h.count);
            }
            out.family(
                "turbo_kserve_rpc_duration_seconds",
                Kind::Histogram,
                "gRPC call duration in seconds, by method and status code.",
            );
            for (key, h) in rpcs.iter() {
                h.render(&mut out, "turbo_kserve_rpc_duration_seconds", &labels(key));
            }
        }

        let stream_stats = state.stream.stats();
        let gauges = [
            (
                "turbo_kserve_inflight_streams",
                "Number of active streaming RPCs.",
                self.inflight_streams.load(Ordering::Relaxed) as u64,
            ),
            (
                "turbo_kserve_inflight_documents",
                "Number of documents currently in flight.",
                self.inflight_documents.load(Ordering::Relaxed) as u64,
            ),
            (
                "turbo_kserve_queued_documents",
                "Number of stream documents currently admitted and awaiting completion.",
                stream_stats.queued_items as u64,
            ),
            (
                "turbo_kserve_queued_bytes",
                "Bytes of stream documents currently admitted and awaiting completion.",
                stream_stats.queued_bytes as u64,
            ),
        ];
        for (name, help, value) in gauges {
            out.family(name, Kind::Gauge, help);
            out.sample(name, "", value);
        }

        let mut device_stats: BTreeMap<DeviceLabel, DeviceStats> = BTreeMap::new();
        {
            let q = self.device_queued.lock().unwrap_or_else(|e| e.into_inner());
            for (&dev, &depth) in q.iter() {
                device_stats.entry(dev).or_default().depth += depth;
            }
        }
        let mut loaded_count = 0usize;
        let mut models: Vec<Scraped> = Vec::new();
        for served in state.listing() {
            if let Some(loaded) = served.loaded.get() {
                models.push(Scraped::new(&served.name, &loaded.series, loaded.queue_depths()));
                loaded_count += 1;
                let total = loaded.slots.len();
                let idle = loaded.idle_len();
                let entry = device_stats.entry(loaded.device_label).or_default();
                entry.active += total.saturating_sub(idle);
                entry.idle += idle;
            } else if crate::state::gliner::is_loaded(&served) {
                loaded_count += 1;
                // A package whose encoder sessions stand behind lanes has
                // the session series a bundle's model has.
                #[cfg(feature = "full")]
                if let Some(lanes) = served.package_lanes.get() {
                    models.push(Scraped::new(&served.name, lanes.series(), lanes.queue_depths()));
                }
                #[cfg(feature = "full")]
                if let Some(p) = served.placement.get() {
                    let entry = device_stats.entry(p.label).or_default();
                    // Each core session of the package counts, as each
                    // session of a bundle does.
                    let statuses = match (served.gliner.get(), served.relations.get()) {
                        (Some(model), _) => model.encoder_session_statuses(),
                        (None, Some(model)) => model.encoder_session_statuses(),
                        (None, None) => Vec::new(),
                    };
                    for status in statuses {
                        entry.record_package_session(status);
                    }
                }
            }
        }
        models.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        model::render(&mut out, &models, &self.batch_sizes.lock().unwrap_or_else(|e| e.into_inner()));
        devices::render(&mut out, state, &device_stats);

        out.family("turbo_kserve_bundle_loads_total", Kind::Counter, "Total bundle load attempts by status.");
        for (status, n) in [("ok", &self.bundle_loads_ok), ("error", &self.bundle_loads_err)] {
            let labels = format!("status=\"{status}\"");
            out.sample("turbo_kserve_bundle_loads_total", &labels, n.load(Ordering::Relaxed));
        }
        out.family("turbo_kserve_bundle_unloads_total", Kind::Counter, "Total bundles unloaded.");
        out.sample("turbo_kserve_bundle_unloads_total", "", self.bundle_unloads.load(Ordering::Relaxed));
        out.family("turbo_kserve_loaded_bundles", Kind::Gauge, "Number of currently loaded model bundles.");
        out.sample("turbo_kserve_loaded_bundles", "", loaded_count);
        out.family(
            "turbo_kserve_cancelled_before_exec_total",
            Kind::Counter,
            "Calls ended before device execution: cancelled, expired, or a stream that ended with documents no session was given.",
        );
        out.sample("turbo_kserve_cancelled_before_exec_total", "", self.cancelled_before_exec.load(Ordering::Relaxed));

        self.outcomes.render(&mut out);
        #[cfg(feature = "full")]
        if let Some(sink) = self.sink.get() {
            crate::sink::render(&mut out, &sink.stats());
        }
        out.finish()
    }
}
