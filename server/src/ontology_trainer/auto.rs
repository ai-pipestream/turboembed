//! Automatic training, on a thread of its own.
//!
//! The document that reaches the interval only starts the run, so neither its
//! stream nor another one waits for it. The run is over the evidence and under
//! the settings of that moment, whenever its thread gets to it. One run goes
//! at a time. When the interval is reached again meanwhile, one more follows
//! over all that came in.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, PoisonError};

use turbo_entity_linker::vocabulary_capture::{OntologyRevision, TrainerConfig, VocabularyEvidenceStore};

use super::{OntologyTrainerRuntime, RuntimeInner, execute_training};
use crate::api::{Failure, TURBO_E_INTERNAL};
use crate::state::State;

/// Where the automatic runs stand.
#[derive(Default)]
pub(super) struct AutoRuns {
    running: bool,
    /// The interval was reached again during the run.
    again: bool,
    /// The server is stopping: the run that goes is the last.
    stopping: bool,
    /// How often the settings changed. A run started under other settings
    /// than those of its end publishes nothing.
    pub(super) settings: u64,
}

/// What one run trains on.
struct Job {
    store: VocabularyEvidenceStore,
    model: String,
    config: TrainerConfig,
    seed: Option<OntologyRevision>,
    settings: u64,
}

impl RuntimeInner {
    /// Whether enough documents came in since the last run.
    fn interval_reached(&self) -> bool {
        self.auto_train_interval > 0
            && self.store.documents_ingested() >= self.last_auto_train_docs.saturating_add(self.auto_train_interval)
    }

    fn auto_job(&mut self) -> Option<Job> {
        let (Some(model), Some(config)) = (self.auto_train_model.clone(), self.auto_train_config.clone()) else {
            return None;
        };
        self.last_auto_train_docs = self.store.documents_ingested();
        let store = self.store.clone();
        let config =
            TrainerConfig { revision_id: Some(format!("auto-rev-snap-{}", store.snapshot_version())), ..config };
        let seed = self.revisions.last().map(|r| r.trained.0.clone()).or_else(|| self.auto_train_seed.clone());
        Some(Job { store, model, config, seed, settings: self.auto.settings })
    }
}

impl OntologyTrainerRuntime {
    /// Starts a run when the interval is reached, and returns at once. What
    /// the run trains on is taken here, under the lock that found it due: a
    /// thread that took it when it got to run could take it after the
    /// settings changed, and publish what the new ones did not ask for.
    pub(super) fn start_run_when_due(self: &Arc<Self>, state: &Arc<State>) {
        let mut inner = self.lock();
        if inner.auto.stopping || !inner.interval_reached() {
            return;
        }
        if inner.auto.running {
            inner.auto.again = true;
            return;
        }
        let trained_at = inner.last_auto_train_docs;
        let Some(job) = inner.auto_job() else { return };
        let (runtime, state) = (Arc::clone(self), Arc::clone(state));
        let spawned = std::thread::Builder::new()
            .name("ontology-train".into())
            .spawn(move || runtime.run_until_done(&state, job));
        match spawned {
            Ok(thread) => {
                inner.auto.running = true;
                // Kept before the lock is let go: after it another run could
                // start and end, and its thread must not be the one forgotten.
                *self.training.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread);
            }
            Err(e) => {
                // The interval is reached as before, so the next document tries again.
                inner.last_auto_train_docs = trained_at;
                inner.auto_train_failed(format!("no thread for the run: {e}"));
            }
        }
    }

    fn run_until_done(self: Arc<Self>, state: &State, mut job: Job) {
        loop {
            self.run(state, job);
            // Waits for the document that started the run to let go of the lock.
            let mut inner = self.lock();
            let again = std::mem::take(&mut inner.auto.again);
            let due = !inner.auto.stopping && again && inner.interval_reached();
            let Some(next) = due.then(|| inner.auto_job()).flatten() else {
                inner.auto.running = false;
                return;
            };
            job = next;
        }
    }

    fn run(&self, state: &State, job: Job) {
        let trained = catch_unwind(AssertUnwindSafe(|| {
            execute_training(state, &job.model, &job.config, job.seed.as_ref(), &job.store.snapshot())
        }))
        .unwrap_or_else(|_| Err(Failure::new(TURBO_E_INTERNAL, 0, "the training run panicked")));
        {
            let mut inner = self.lock();
            if inner.auto.settings != job.settings {
                return;
            }
            match trained {
                Ok((revision, embeddings)) => {
                    inner.push_revision(revision, embeddings);
                    inner.settings_unsaved = true;
                    inner.auto_train_error = None;
                }
                Err(e) => inner.auto_train_failed(e.message),
            }
        }
        self.save_records();
    }

    /// Lets the run that goes end and starts no other.
    pub(super) async fn finish_runs(self: &Arc<Self>) {
        self.lock().auto.stopping = true;
        let thread = self.training.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(thread) = thread {
            // Its panics are caught in the run, and a lost one has no result.
            let _ = tokio::task::spawn_blocking(move || thread.join()).await;
        }
    }
}

impl RuntimeInner {
    fn auto_train_failed(&mut self, reason: String) {
        if self.auto_train_error.as_ref() != Some(&reason) {
            eprintln!("turbo-kserve: automatic ontology training failed: {reason}");
        }
        self.auto_train_error = Some(reason);
    }
}

#[cfg(test)]
#[path = "auto_tests.rs"]
mod tests;
