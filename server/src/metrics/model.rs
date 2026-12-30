//! The series kept per served model (issue #3240): how its session asks
//! came out, how long a granted ask waited in front of the session pool,
//! how long the session was then held, and each forward pass's device
//! time and row count. The whole-RPC histogram cannot tell a slow model
//! from a queued one, or one model from another; these can.
//!
//! The label is the served name, so the label set is bounded by the
//! served-models cap, and a model's series leave with its unload.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::expo::{Expo, Kind, escaped};
use super::hist::{BatchHist, LatencyHist};

/// The lane a session was asked for in: the `priority` label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Interactive,
    Bulk,
    /// An immediate take that joins neither lane (`ModelInfer` without
    /// `x-turbo-priority`).
    Direct,
}

impl Lane {
    const ALL: [Lane; 3] = [Lane::Interactive, Lane::Bulk, Lane::Direct];

    fn name(self) -> &'static str {
        match self {
            Lane::Interactive => "interactive",
            Lane::Bulk => "bulk",
            Lane::Direct => "none",
        }
    }
}

impl From<crate::priority::Priority> for Lane {
    fn from(p: crate::priority::Priority) -> Self {
        match p {
            crate::priority::Priority::Interactive => Lane::Interactive,
            crate::priority::Priority::Bulk => Lane::Bulk,
        }
    }
}

/// How a session ask that got no session ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Every session held, or the lane's queue full: `TURBO_E_BUSY`.
    Busy,
    /// The deadline passed or the caller went away while it waited.
    Cancelled,
}

const OUTCOMES: [&str; 3] = ["granted", "busy", "cancelled"];

#[derive(Default)]
struct Series {
    /// By lane, then by outcome in `OUTCOMES` order.
    asks: [[u64; 3]; 3],
    wait: [LatencyHist; 3],
    hold: LatencyHist,
    device: LatencyHist,
    run_failures: u64,
    rows: BatchHist,
    /// The calls joined in each batch the model's batcher formed.
    joined: BatchHist,
}

/// Observations belong to one load. Calls and probes on an old load
/// can still finish after a reload has swapped in its replacement.
#[derive(Default)]
struct Pass {
    /// Whether the last forward pass of a call succeeded, or none since
    /// the server's own pass (`state/down.rs`).
    last_pass: Option<bool>,
    /// When the last forward pass of a call ended.
    last_end: Option<Instant>,
}

impl Pass {
    /// A call's forward pass ended, and succeeded or not.
    fn ended(&mut self, ok: bool) {
        self.last_pass = Some(ok);
        self.last_end = Some(Instant::now());
    }
}

/// One served model's series.
#[derive(Default)]
pub(crate) struct ModelMetrics {
    series: Arc<Mutex<Series>>,
    pass: Mutex<Pass>,
}

impl ModelMetrics {
    /// Keep cumulative measurements for the served name across a reload.
    pub(crate) fn replacement(&self) -> Self {
        Self { series: Arc::clone(&self.series), pass: Mutex::default() }
    }

    #[cfg(test)]
    pub(crate) fn shares_series_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.series, &other.series)
    }

    fn pass(&self) -> MutexGuard<'_, Pass> {
        self.pass.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with<R>(&self, f: impl FnOnce(&mut Series) -> R) -> R {
        f(&mut self.series.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A session was granted in `lane`. `waited` is how long the ask
    /// stood in front of the pool; None when the caller measures the wait
    /// itself and reports it with [`Self::waited`].
    pub(crate) fn granted(&self, lane: Lane, waited: Option<Duration>) {
        self.with(|s| {
            s.asks[lane as usize][0] += 1;
            if let Some(w) = waited {
                s.wait[lane as usize].observe(w.as_secs_f64());
            }
        });
    }

    /// The wait of a grant counted with no wait of its own: a stream
    /// batch's, from the start of its oldest document's current attempt.
    pub(crate) fn waited(&self, lane: Lane, waited: Duration) {
        self.with(|s| s.wait[lane as usize].observe(waited.as_secs_f64()));
    }

    /// A session ask ended with no session.
    pub(crate) fn refused(&self, lane: Lane, why: Refusal) {
        let outcome = if why == Refusal::Busy { 1 } else { 2 };
        self.with(|s| s.asks[lane as usize][outcome] += 1);
    }

    /// The session granted at `granted` went back to its pool. When no
    /// forward pass of the model has ended since, the call that had it got
    /// to none. A device can fail before one starts, as it takes the inputs
    /// or makes the session larger, so the call counts as one whose pass
    /// failed.
    pub(crate) fn released(&self, granted: Instant) {
        {
            let mut pass = self.pass();
            if pass.last_end.is_none_or(|end| end < granted) {
                pass.last_pass = Some(false);
            }
        }
        self.with(|s| s.hold.observe(granted.elapsed().as_secs_f64()));
    }

    /// The model's batcher formed a batch of `calls` calls
    /// (`crate::batching`).
    pub(crate) fn joined(&self, calls: usize) {
        self.with(|s| s.joined.observe(calls));
    }

    /// One forward pass over `rows` rows took `device` and succeeded or
    /// not.
    pub(crate) fn ran(&self, rows: usize, device: Duration, ok: bool) {
        self.pass().ended(ok);
        self.with(|s| {
            s.device.observe(device.as_secs_f64());
            s.run_failures += u64::from(!ok);
            if rows > 0 {
                s.rows.observe(rows);
            }
        });
    }

    /// A forward pass that the analysis library ran for a call, which no
    /// series times or counts, succeeded or not.
    pub(crate) fn encoder_ran(&self, ok: bool) {
        self.pass().ended(ok);
    }

    /// Whether the last forward pass of a call succeeded, `None` when none
    /// ran since the server's own.
    pub(crate) fn last_pass(&self) -> Option<bool> {
        self.pass().last_pass
    }

    /// Forgets the last forward pass: the server's own one follows it.
    pub(crate) fn forget_last_pass(&self) {
        self.pass().last_pass = None;
    }
}

/// One served model at a scrape: its name, its series, and the asks
/// waiting in its interactive and bulk lanes right now.
pub(super) struct Scraped {
    pub(super) name: String,
    series: Arc<ModelMetrics>,
    waiting: (usize, usize),
}

impl Scraped {
    pub(super) fn new(name: &str, series: &Arc<ModelMetrics>, waiting: (usize, usize)) -> Self {
        Self { name: name.to_owned(), series: Arc::clone(series), waiting }
    }
}

/// Every model's series, family by family. `plain_rows` holds the batches
/// that ran no model (`AnalyzeStream` document graphs).
pub(super) fn render(out: &mut Expo, scraped: &[Scraped], plain_rows: &BatchHist) {
    let models: Vec<(String, &ModelMetrics)> =
        scraped.iter().map(|m| (format!("model=\"{}\"", escaped(&m.name)), &*m.series)).collect();

    out.family(
        "turbo_kserve_model_session_requests_total",
        Kind::Counter,
        "Asks for a session of a model, by priority lane and outcome: granted, busy (refused at once), or cancelled while waiting.",
    );
    for (label, m) in &models {
        m.with(|s| {
            for lane in Lane::ALL {
                let asks = s.asks[lane as usize];
                if asks.iter().sum::<u64>() == 0 {
                    continue;
                }
                for (outcome, n) in OUTCOMES.iter().zip(asks) {
                    let labels = format!("{label},priority=\"{}\",outcome=\"{outcome}\"", lane.name());
                    out.sample("turbo_kserve_model_session_requests_total", &labels, n);
                }
            }
        });
    }

    out.family(
        "turbo_kserve_model_queue_depth",
        Kind::Gauge,
        "Asks waiting for a session of the model right now, by priority lane.",
    );
    for ((label, _), m) in models.iter().zip(scraped) {
        for (lane, waiting) in [(Lane::Interactive, m.waiting.0), (Lane::Bulk, m.waiting.1)] {
            let labels = format!("{label},priority=\"{}\"", lane.name());
            out.sample("turbo_kserve_model_queue_depth", &labels, waiting);
        }
    }

    out.family(
        "turbo_kserve_model_queue_wait_seconds",
        Kind::Histogram,
        "Seconds a granted ask waited for a session of the model, by priority lane; each AnalyzeStream attempt counts once, from its oldest document's admission or retry requeue.",
    );
    for (label, m) in &models {
        m.with(|s| {
            for lane in Lane::ALL {
                let wait = &s.wait[lane as usize];
                if wait.count > 0 {
                    let labels = format!("{label},priority=\"{}\"", lane.name());
                    wait.render(out, "turbo_kserve_model_queue_wait_seconds", &labels);
                }
            }
        });
    }

    out.family(
        "turbo_kserve_model_session_hold_seconds",
        Kind::Histogram,
        "Seconds a session of the model was held per grant: writing its inputs, its forward passes, and reading its results.",
    );
    for (label, m) in &models {
        m.with(|s| s.hold.render(out, "turbo_kserve_model_session_hold_seconds", label));
    }

    out.family(
        "turbo_kserve_model_device_seconds",
        Kind::Histogram,
        "Seconds one forward pass of the model took on its device.",
    );
    for (label, m) in &models {
        m.with(|s| s.device.render(out, "turbo_kserve_model_device_seconds", label));
    }

    out.family(
        "turbo_kserve_model_run_failures_total",
        Kind::Counter,
        "Forward passes of the model that failed on its device.",
    );
    for (label, m) in &models {
        m.with(|s| out.sample("turbo_kserve_model_run_failures_total", label, s.run_failures));
    }

    out.family(
        "turbo_kserve_batch_size",
        Kind::Histogram,
        "Rows per forward pass, by model; the model is empty for batches that run none.",
    );
    for (label, m) in &models {
        m.with(|s| s.rows.render(out, "turbo_kserve_batch_size", label));
    }
    if plain_rows.count > 0 {
        plain_rows.render(out, "turbo_kserve_batch_size", "model=\"\"");
    }

    // Only a model that batches has this one (docs/grpc.md, Request
    // batching), so a server with no batching carries no series for it.
    if models.iter().any(|(_, m)| m.with(|s| s.joined.count > 0)) {
        out.family(
            "turbo_kserve_model_batch_requests",
            Kind::Histogram,
            "ModelInfer calls joined in each batch the model's request batching formed.",
        );
        for (label, m) in &models {
            m.with(|s| {
                if s.joined.count > 0 {
                    s.joined.render(out, "turbo_kserve_model_batch_requests", label);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::expo::Format;
    use super::*;

    fn rendered(models: &[(String, Arc<ModelMetrics>)]) -> String {
        let scraped: Vec<Scraped> = models.iter().map(|(name, m)| Scraped::new(name, m, (0, 0))).collect();
        let mut out = Expo::new(Format::Text);
        render(&mut out, &scraped, &BatchHist::default());
        out.finish()
    }

    /// A wait and a forward pass land in their own histograms under the
    /// model's label: 2 ms of waiting is not 40 ms of device time.
    #[test]
    fn queue_wait_and_device_time_are_separate_series_per_model() {
        let (fast, slow) = (Arc::new(ModelMetrics::default()), Arc::new(ModelMetrics::default()));
        fast.granted(Lane::Interactive, Some(Duration::from_millis(2)));
        fast.ran(3, Duration::from_millis(40), true);
        fast.released(Instant::now() - Duration::from_millis(45));
        slow.refused(Lane::Direct, Refusal::Busy);
        slow.refused(Lane::Bulk, Refusal::Cancelled);
        slow.ran(1, Duration::from_secs(3), false);
        let out = rendered(&[("fast".into(), fast), ("slow\"er".into(), slow)]);
        for line in [
            "turbo_kserve_model_session_requests_total{model=\"fast\",priority=\"interactive\",outcome=\"granted\"} 1",
            "turbo_kserve_model_session_requests_total{model=\"fast\",priority=\"interactive\",outcome=\"busy\"} 0",
            "turbo_kserve_model_session_requests_total{model=\"slow\\\"er\",priority=\"none\",outcome=\"busy\"} 1",
            "turbo_kserve_model_session_requests_total{model=\"slow\\\"er\",priority=\"bulk\",outcome=\"cancelled\"} 1",
            "turbo_kserve_model_queue_wait_seconds_bucket{model=\"fast\",priority=\"interactive\",le=\"0.001\"} 0",
            "turbo_kserve_model_queue_wait_seconds_bucket{model=\"fast\",priority=\"interactive\",le=\"0.0025\"} 1",
            "turbo_kserve_model_device_seconds_bucket{model=\"fast\",le=\"0.025\"} 0",
            "turbo_kserve_model_device_seconds_bucket{model=\"fast\",le=\"0.05\"} 1",
            "turbo_kserve_model_session_hold_seconds_count{model=\"fast\"} 1",
            "turbo_kserve_model_device_seconds_bucket{model=\"slow\\\"er\",le=\"2.5\"} 0",
            "turbo_kserve_model_device_seconds_bucket{model=\"slow\\\"er\",le=\"5\"} 1",
            "turbo_kserve_model_run_failures_total{model=\"fast\"} 0",
            "turbo_kserve_model_run_failures_total{model=\"slow\\\"er\"} 1",
            "turbo_kserve_batch_size_sum{model=\"fast\"} 3",
            "turbo_kserve_batch_size_count{model=\"slow\\\"er\"} 1",
        ] {
            assert!(out.lines().any(|l| l == line), "no {line} in\n{out}");
        }
        // A lane nothing asked in has no ask or wait series, only its
        // gauge of waiting asks, and no model-less batch ran.
        let bulk: Vec<&str> = out.lines().filter(|l| l.contains("model=\"fast\",priority=\"bulk\"")).collect();
        assert_eq!(bulk, ["turbo_kserve_model_queue_depth{model=\"fast\",priority=\"bulk\"} 0"], "{out}");
        assert!(!out.contains("model=\"\""), "{out}");
    }

    /// A session given back with no pass since it was granted leaves its
    /// model in doubt, as a pass that failed does. A pass that succeeded
    /// meanwhile, on whichever session, does not.
    #[test]
    fn a_session_given_back_without_a_pass_counts_as_a_failed_one() {
        let m = ModelMetrics::default();
        let later = || {
            std::thread::sleep(Duration::from_millis(1));
            Instant::now()
        };
        m.released(later());
        assert_eq!(m.last_pass(), Some(false), "no pass ever ran");
        let passes: [&dyn Fn(bool); 2] = [&|ok| m.ran(1, Duration::ZERO, ok), &|ok| m.encoder_ran(ok)];
        for pass in passes {
            for ok in [true, false] {
                let granted = later();
                pass(!ok);
                pass(ok);
                m.released(granted);
                assert_eq!(m.last_pass(), Some(ok), "the last pass it made");
            }
            pass(true);
            m.released(later());
            assert_eq!(m.last_pass(), Some(false), "the last pass was an earlier call's");
        }
    }

    /// The asks waiting in each lane are a gauge per model and lane, there
    /// at zero too.
    #[test]
    fn the_waiting_asks_of_each_lane_are_a_gauge_per_model() {
        let scraped = [Scraped::new("busy", &Arc::default(), (3, 1)), Scraped::new("quiet", &Arc::default(), (0, 0))];
        let mut out = Expo::new(Format::Text);
        render(&mut out, &scraped, &BatchHist::default());
        let out = out.finish();
        for line in [
            "turbo_kserve_model_queue_depth{model=\"busy\",priority=\"interactive\"} 3",
            "turbo_kserve_model_queue_depth{model=\"busy\",priority=\"bulk\"} 1",
            "turbo_kserve_model_queue_depth{model=\"quiet\",priority=\"interactive\"} 0",
            "turbo_kserve_model_queue_depth{model=\"quiet\",priority=\"bulk\"} 0",
        ] {
            assert!(out.lines().any(|l| l == line), "no {line} in\n{out}");
        }
    }

    /// A stream batch's grant is counted at the take and its wait reported
    /// after, once.
    #[test]
    fn a_grant_with_its_wait_reported_later_counts_once() {
        let m = Arc::new(ModelMetrics::default());
        m.granted(Lane::Bulk, None);
        m.waited(Lane::Bulk, Duration::from_millis(7));
        let out = rendered(&[("m".into(), m)]);
        assert!(out.contains("requests_total{model=\"m\",priority=\"bulk\",outcome=\"granted\"} 1"), "{out}");
        assert!(out.contains("turbo_kserve_model_queue_wait_seconds_count{model=\"m\",priority=\"bulk\"} 1"), "{out}");
    }
}
