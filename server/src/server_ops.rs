//! Operational methods on a running [`Server`]: addresses, metrics, loading,
//! session holds, draining, and graceful shutdown.

use std::net::SocketAddr;

use crate::priority::Priority;
#[cfg(feature = "full")]
use crate::sink::SinkStats;
use crate::state::Held;
use crate::{STOP_GRACE, Server, api, batching, deadline, metrics, otel, stream};

impl Server {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Returns the bound Prometheus `/metrics` HTTP address when `--metrics-listen`
    /// is configured.
    pub fn metrics_addr(&self) -> Option<SocketAddr> {
        self.metrics_addr
    }

    /// The bound address of the HTTP/JSON edge when `--http-listen` is
    /// configured.
    pub fn http_addr(&self) -> Option<SocketAddr> {
        self.http.as_ref().map(|h| h.addr)
    }

    /// Renders the server's Prometheus metrics in text exposition format (`0.0.4`).
    pub fn metrics(&self) -> String {
        self.state.metrics.render(&self.state, metrics::Format::Text)
    }

    /// Loads every model and makes its sessions, then checks the
    /// configured analysis profiles against them. The error names the
    /// model, the call, its status, the field and the library's message,
    /// or the profile and what its check refused.
    pub async fn load(&self) -> std::result::Result<(), String> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || {
            state.load()?;
            #[cfg(feature = "full")]
            state.profiles.check_pending(&state)?;
            state.mark_started();
            Ok(())
        })
        .await
        .map_err(|e| format!("loading failed: {e}"))?
    }

    /// Takes an idle session of `model` from its pool as a ModelInfer does,
    /// holding it until the returned value is dropped: TURBO_E_BUSY when
    /// every session is held.
    pub fn hold(&self, model: &str) -> api::Result<Held> {
        let (_, loaded) = self.state.ready(model, "")?;
        loaded.take()
    }

    /// Asks for a session of `model` in `priority`'s lane, as a call with
    /// an `x-turbo-priority` header does, and holds it until the value
    /// the future ends in is dropped. The ask has no deadline and joins
    /// its lane when the future is first polled.
    pub fn hold_in_lane(
        &self,
        model: &str,
        priority: Priority,
    ) -> api::Result<impl Future<Output = api::Result<Held>> + Send + 'static> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(async move { loaded.acquire_async(priority, &deadline::Deadline::none()).await })
    }

    /// The rows `model`'s request batching holds queued, not yet sealed
    /// into a batch; 0 for a model that does not batch.
    pub fn batching_queued_rows(&self, model: &str) -> api::Result<usize> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(loaded.batcher.as_ref().map_or(0, batching::Batcher::queued_rows))
    }

    /// Current `(interactive_queued, bulk_queued)` waiter counts for `model`.
    pub fn priority_queue_depths(&self, model: &str) -> api::Result<(usize, usize)> {
        let (_, loaded) = self.state.ready(model, "")?;
        Ok(loaded.queue_depths())
    }

    /// The streaming bulk analysis call's gauges: model executions
    /// since the server started, and the documents and bytes admitted
    /// and not yet answered across every stream right now, never over
    /// the advertised caps.
    pub fn stream_stats(&self) -> stream::Stats {
        self.state.stream.stats()
    }

    /// Marks the server as draining: `ServerReady` and `ModelReady` turn
    /// false and `grpc.health.v1.Health` reports `NOT_SERVING` on `Check`
    /// and `Watch` while requests in flight finish before `stop`.
    pub fn drain(&self) {
        self.state.drain();
    }

    /// Stops answering and waits for the server to finish, up to
    /// [`STOP_GRACE`], then for the documents queued for the sink, up to
    /// 10 seconds. See [`Self::stop_within`].
    pub async fn stop(self) {
        self.stop_within(STOP_GRACE).await;
    }

    /// [`Self::stop`] with the wait for calls in flight given: every open
    /// watch ends at once, and a call still open after `grace` (a stream
    /// its caller never closes) is cut. Answers whether every call ended
    /// by itself.
    pub async fn stop_within(self, grace: std::time::Duration) -> bool {
        self.stop_reporting(grace).await.clean
    }

    /// [`Self::stop_within`], answering with the sink forwarder's final
    /// counts as well: what the stop left unsent is in them (#2513).
    pub async fn stop_reporting(mut self, grace: std::time::Duration) -> Stopped {
        self.state.shutdown();
        #[cfg(feature = "full")]
        self.search_registry.stopping.send_replace(true);
        if let Some(s) = self.stop.take() {
            let _ = s.send(());
        }
        if let Some(s) = self.metrics_stop.take() {
            let _ = s.send(());
        }
        if let Some(h) = &mut self.http {
            h.close();
        }
        let mut clean = tokio::time::timeout(grace, &mut self.task).await.is_ok();
        if !clean {
            self.task.abort();
            let _ = (&mut self.task).await;
        }
        if let Some(h) = self.http.take() {
            clean &= h.finish(grace).await;
        }
        if let Some(m) = self.metrics_task.take() {
            let _ = m.await;
        }
        #[cfg(feature = "full")]
        let sink = self.close_sink(std::time::Duration::from_secs(10)).await;
        otel::TracerHandle::finish_after(self.tracer.take(), self).await;
        Stopped {
            clean,
            #[cfg(feature = "full")]
            sink,
        }
    }
}

/// How a server stopped.
#[derive(Debug, Clone, PartialEq)]
pub struct Stopped {
    /// Whether every call ended by itself within the grace.
    pub clean: bool,
    /// The sink forwarder's final counts; `None` without a sink.
    #[cfg(feature = "full")]
    pub sink: Option<SinkStats>,
}
