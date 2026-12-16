//! Operational methods on a running [`Server`]: addresses, metrics, loading,
//! session holds and draining. Graceful shutdown is in `shutdown.rs`.

use std::net::SocketAddr;

use crate::priority::Priority;
use crate::state::Held;
use crate::{Server, api, batching, deadline, metrics, stream};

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
}
