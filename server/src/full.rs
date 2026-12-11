//! What only the full build's [`Server`] offers its embedder: the search
//! snapshot settings, the progressive head placement and the sink
//! forwarder. The kserve-lite build has none of these (docs/kserve-lite.md).

use crate::sink::SinkStats;
use crate::{Server, api, progressive, proto, sink};

impl Server {
    /// Configures the directory within which `PersistIndex` and
    /// `CreateIndex.load_from_path` read and write plain snapshot file names.
    pub fn set_search_snapshot_dir(&self, dir: impl Into<std::path::PathBuf>) {
        self.search_registry.set_snapshot_dir(dir.into());
    }

    /// Sets whether `CreateIndex.load_from_path` checks every retained
    /// document graph in a snapshot: parses it, compares its source text with
    /// the retained text, and imports its layers. On by default; turned off,
    /// only the graph size cap is checked, which restores faster.
    pub fn set_search_snapshot_graph_check(&self, check: bool) {
        self.search_registry.snapshot_graph_check.store(check, std::sync::atomic::Ordering::Relaxed);
    }

    /// Sets whether `PersistIndex` syncs the snapshot file before it replaces
    /// the destination and, on Unix, the snapshot directory after. Off by
    /// default: the call returns sooner and a crash or power loss can lose or
    /// truncate a snapshot the call reported as written. Turned on, each call
    /// takes milliseconds longer and, on Unix, the snapshot it reports survives
    /// a crash; on Windows the renamed directory entry is not synced.
    pub fn set_search_snapshot_sync(&self, sync: bool) {
        self.search_registry.snapshot_sync.store(sync, std::sync::atomic::Ordering::Relaxed);
    }

    /// Where each of `steps`' word-BiLSTM adapters runs in the head group
    /// a progressive call over `model` decodes with (#2610): the group the
    /// model's progressive cache holds, opened through the cache as the
    /// served head steps open it.
    pub fn progressive_lstm_devices(
        &self,
        model: &str,
        steps: &[progressive::heads::HeadStep],
    ) -> api::Result<Vec<(progressive::heads::HeadStep, Option<turbo::device::Device>)>> {
        let (served, loaded) = self.state.ready(model, "")?;
        let eo = progressive::served_encoder_options(&loaded);
        let steps: Vec<_> = steps.iter().map(|&s| (s, None)).collect();
        let group =
            served.progressive.head_group(&loaded, &eo, &steps, "progressive_lstm_devices", Default::default())?;
        Ok(group.lstm_devices())
    }

    /// What the forwarder to the downstream sink did so far; `None`
    /// without a sink.
    pub fn sink_stats(&self) -> Option<SinkStats> {
        self.sink.as_ref().map(|s| s.stats())
    }

    /// Forwards one document graph to the sink without waiting for it, as
    /// an item carrying the graph re-exported, its layers and views, and
    /// the typed projection when `SinkConfig::typed` asks for one. Answers
    /// whether the queue took it; a full queue drops and counts it. A graph
    /// that does not import, or a projection it cannot give (a view it
    /// does not have), is refused, not offered and counted refused; a graph
    /// for a server without a sink is refused too.
    pub async fn forward_document(&self, doc_id: &str, graph: Vec<u8>) -> Result<bool, api::Failure> {
        self.forward_bound_document(doc_id, graph, None).await
    }

    /// [`Self::forward_document`] with the caller's `binding` of the input
    /// (#1939) on the item and its typed projection, copied as given; a
    /// `parse_artifact_digest` without a `parse_artifact_id` is refused.
    pub async fn forward_bound_document(
        &self,
        doc_id: &str,
        graph: Vec<u8>,
        binding: Option<proto::result::InputBinding>,
    ) -> Result<bool, api::Failure> {
        let sink = self.sink.clone().ok_or_else(sink::no_sink)?;
        let doc_id = doc_id.to_owned();
        // Importing the graph walks the whole document; keep the async
        // runtime free of it.
        tokio::task::spawn_blocking(move || sink.offer_graph(&doc_id, graph, binding.as_ref()))
            .await
            .map_err(|e| api::Failure::new(api::TURBO_E_INTERNAL, 0, format!("the sink forwarding task failed: {e}")))?
    }

    /// Stops forwarding to the sink: no answer is offered after this, and
    /// what the queue holds is sent, waiting up to `within` for it and the
    /// sink's summary. Answers with the forwarder's final counts.
    pub async fn close_sink(&self, within: std::time::Duration) -> Option<SinkStats> {
        let sink = self.sink.as_ref()?;
        sink.close(within).await;
        Some(sink.stats())
    }

    /// Serves `profiles` in place of the configured analysis profiles
    /// (#3523) when each passes its check against the loaded models and
    /// none changes the definition of a served profile without a new
    /// version. A refusal names the profile and keeps every profile served
    /// before it.
    pub async fn reload_profiles(
        &self,
        profiles: Vec<crate::config::ProfileConfig>,
    ) -> std::result::Result<(), String> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || state.profiles.reload(&state, &profiles))
            .await
            .map_err(|e| format!("reloading the profiles failed: {e}"))?
    }
}
