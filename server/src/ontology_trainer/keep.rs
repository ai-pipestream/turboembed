//! The evidence store's file.
//!
//! The store is kept as one snapshot, so a save costs as much as the store
//! is large. A document therefore only marks the store as changed, and one
//! task writes it, for at most a twentieth of the time. What a server that is
//! killed can lose is what came in since the last save; one that stops saves
//! first.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use tokio::sync::Notify;
use tokio::task::JoinSet;
use turbo_entity_linker::vocabulary_capture::{TrainerError, VocabularyEvidenceStore};

use super::OntologyTrainerRuntime;

/// The shortest pause between two saves by the task.
const MIN_PAUSE: Duration = Duration::from_secs(1);

/// The pause after a save, in times that save took.
const PAUSE_PER_SAVE: u32 = 19;

/// Where the store is kept, and what the savers share.
pub(super) struct SnapshotFile {
    path: PathBuf,
    /// Held for a whole save, so an older snapshot never replaces a newer one.
    saving: Mutex<()>,
    /// Woken when the store changed.
    changed: Notify,
}

impl SnapshotFile {
    pub(super) fn new(path: PathBuf) -> Self {
        Self { path, saving: Mutex::new(()), changed: Notify::new() }
    }

    /// The trainer directory.
    pub(super) fn dir(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new(""))
    }

    pub(super) fn saving(&self) -> MutexGuard<'_, ()> {
        self.saving.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn wake(&self) {
        self.changed.notify_one();
    }
}

/// Why a write failed. Any caller may read the status, so it names no path.
pub(super) fn reason(error: &TrainerError) -> String {
    match error {
        TrainerError::Io { detail, .. } => detail.clone(),
        other => other.to_string(),
    }
}

impl OntologyTrainerRuntime {
    /// Writes the store to its file when it changed since the last save, and
    /// the revisions and settings that did. The store is locked while it is
    /// cloned, which copies none of it, and not while it is encoded or written.
    /// After a failure the store still counts as changed.
    pub(super) fn save(&self) {
        let Some(file) = &self.file else { return };
        self.save_records();
        let _saving = file.saving();
        let store = {
            let mut inner = self.lock();
            if !inner.unsaved {
                return;
            }
            inner.unsaved = false;
            inner.store.clone()
        };
        let bytes = store.encode_snapshot();
        drop(store);
        let error = VocabularyEvidenceStore::write_snapshot(&file.path, &bytes).err().map(|e| reason(&e));
        let mut inner = self.lock();
        inner.unsaved |= error.is_some();
        let before = std::mem::replace(&mut inner.snapshot_error, error.clone());
        drop(inner);
        match (before, error) {
            (before, Some(e)) if before.as_ref() != Some(&e) => {
                eprintln!("turbo-kserve: ontology evidence is not being saved: {}: {e}", file.path.display());
            }
            (Some(_), None) => eprintln!("turbo-kserve: ontology evidence is saved again: {}", file.path.display()),
            _ => {}
        }
    }

    /// [`Self::save`] off the async runtime's threads.
    pub(super) async fn save_off_thread(self: &Arc<Self>) {
        let this = Arc::clone(self);
        if let Err(e) = tokio::task::spawn_blocking(move || this.save()).await {
            eprintln!("turbo-kserve: ontology evidence: the save did not finish: {e}");
        }
    }

    fn needs_save(&self) -> bool {
        let inner = self.lock();
        inner.unsaved || inner.records_unsaved()
    }

    async fn keep_saved(self: Arc<Self>) {
        let Some(file) = &self.file else { return };
        loop {
            while !self.needs_save() {
                file.changed.notified().await;
            }
            let began = Instant::now();
            self.save_off_thread().await;
            tokio::time::sleep((began.elapsed() * PAUSE_PER_SAVE).max(MIN_PAUSE)).await;
        }
    }
}

/// The task that keeps the file up to date. It ends when this is dropped.
pub(crate) struct Keeper {
    runtime: Arc<OntologyTrainerRuntime>,
    task: JoinSet<()>,
}

impl Keeper {
    pub(crate) fn start(runtime: Arc<OntologyTrainerRuntime>) -> Self {
        let mut task = JoinSet::new();
        if runtime.file.is_some() {
            task.spawn(Arc::clone(&runtime).keep_saved());
        }
        Self { runtime, task }
    }

    /// Ends the task, waits for the training run that goes, and saves what is
    /// not saved yet. Called after the calls have ended.
    pub(crate) async fn stop(&mut self) {
        self.task.shutdown().await;
        self.runtime.finish_runs().await;
        self.runtime.save_off_thread().await;
        let inner = self.runtime.lock();
        if let (true, Some(e)) = (inner.unsaved, &inner.snapshot_error) {
            eprintln!("turbo-kserve: ontology evidence since the last save is lost: {e}");
        }
    }
}

#[cfg(test)]
#[path = "keep_tests.rs"]
mod tests;
