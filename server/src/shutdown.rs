//! Graceful shutdown: [`Server::stop`] and its kin.

#[cfg(feature = "full")]
use crate::sink::SinkStats;
use crate::{STOP_GRACE, Server};

impl Server {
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
        self.rounds.abort();
        let _ = (&mut self.rounds).await;
        // The workbench stops taking calls first, so its open streams end
        // with its own message: once the server's watches stop, the
        // server's own end of a stream could otherwise reach the page first.
        #[cfg(feature = "workbench")]
        if let Some(w) = &self.workbench {
            w.close();
        }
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
        #[cfg(feature = "workbench")]
        if let Some(w) = self.workbench.take() {
            clean &= w.stop_within(grace).await;
        }
        if let Some(m) = self.metrics_task.take() {
            let _ = m.await;
        }
        #[cfg(feature = "full")]
        let sink = self.close_sink(std::time::Duration::from_secs(10)).await;
        #[cfg(feature = "full")]
        self.ontology.stop().await;
        crate::otel::TracerHandle::finish_after(self.tracer.take(), self).await;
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
