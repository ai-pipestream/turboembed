//! The trained revisions and the automatic training settings, on disk.
//!
//! Beside `evidence.tevs` the trainer directory holds `auto_train.pb` and one
//! `revisions/<number>.pb` for each stored revision, numbered in the order
//! they were trained. Both are the messages of the service, so a revision is
//! read back as `GetOntologyRevision` returned it.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use prost::Message;
use turbo_entity_linker::vocabulary_capture::{ConceptEmbeddingSet, OntologyRevision, VocabularyEvidenceStore};

use super::{MAX_STORED_REVISIONS, OntologyTrainerRuntime, RuntimeInner, convert};
use crate::proto::ontology::{ConfigureOntologyEvidenceRequest, GetOntologyRevisionResponse};

/// A trained revision and where it is kept.
pub(super) struct StoredRevision {
    number: u64,
    saved: bool,
    pub(super) trained: Arc<(OntologyRevision, ConceptEmbeddingSet)>,
}

/// `auto_train.pb`.
#[derive(Clone, PartialEq, prost::Message)]
struct KeptSettings {
    /// The call that set them, without the PII filter and the language, which
    /// the evidence store keeps.
    #[prost(message, optional, tag = "1")]
    request: Option<ConfigureOntologyEvidenceRequest>,
    /// How many documents were in the store at the last run.
    #[prost(uint64, tag = "2")]
    trained_at: u64,
}

fn revision_path(dir: &Path, number: u64) -> PathBuf {
    dir.join("revisions").join(format!("{number:010}.pb"))
}

impl RuntimeInner {
    /// Stores a revision, in place of one with the same id, else after the
    /// others, of which the oldest goes when there are too many.
    pub(super) fn push_revision(&mut self, revision: OntologyRevision, embeddings: ConceptEmbeddingSet) {
        let same = self.revisions.iter_mut().find(|r| r.trained.0.revision_id == revision.revision_id);
        let trained = Arc::new((revision, embeddings));
        if let Some(stored) = same {
            (stored.saved, stored.trained) = (false, trained);
            return;
        }
        if self.revisions.len() >= MAX_STORED_REVISIONS {
            let oldest = self.revisions.remove(0);
            self.dropped_revisions.push(oldest.number);
        }
        let number = self.revisions.last().map_or(1, |last| last.number + 1);
        self.revisions.push(StoredRevision { number, saved: false, trained });
    }

    pub(super) fn records_unsaved(&self) -> bool {
        self.settings_unsaved || !self.dropped_revisions.is_empty() || self.revisions.iter().any(|r| !r.saved)
    }

    /// Takes the automatic training settings from a checked `request`.
    pub(super) fn set_auto_train(&mut self, request: ConfigureOntologyEvidenceRequest, settings: AutoSettings) {
        self.auto_train_interval = request.auto_train_document_interval;
        self.auto_train_model = request.auto_train_model.as_deref().map(|name| name.trim().to_owned());
        self.auto_train_config = settings.config;
        self.auto_train_seed = settings.seed;
        self.auto_request = ConfigureOntologyEvidenceRequest { pii_filter: None, default_language: None, ..request };
    }

    /// Reads what [`OntologyTrainerRuntime::save_records`] wrote to `dir`.
    pub(super) fn load_records(&mut self, dir: &Path) -> Result<(), String> {
        let path = dir.join("auto_train.pb");
        if path.is_file() {
            let kept: KeptSettings = read(&path)?;
            let request = kept.request.unwrap_or_default();
            let settings = AutoSettings::from_request(&request).map_err(|e| said(&path, e.message))?;
            self.set_auto_train(request, settings);
            // The evidence can be older than the settings after a kill.
            self.last_auto_train_docs = kept.trained_at.min(self.store.documents_ingested());
        }
        let revisions = dir.join("revisions");
        let entries = match std::fs::read_dir(&revisions) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(said(&revisions, e)),
        };
        for entry in entries {
            let path = entry.map_err(|e| said(&revisions, e))?.path();
            let stem = path.file_stem().and_then(|stem| stem.to_str()).and_then(|stem| stem.parse().ok());
            let (Some(number), true) = (stem, path.extension().is_some_and(|e| e == "pb")) else { continue };
            let kept: GetOntologyRevisionResponse = read(&path)?;
            let (Some(revision), Some(embeddings)) = (&kept.revision, &kept.embeddings) else {
                return Err(said(&path, "it holds no revision with embeddings"));
            };
            let revision = convert::revision_from_proto(revision, 0, "revision").map_err(|e| said(&path, e.message))?;
            let embeddings = convert::embeddings_from_proto(embeddings).map_err(|e| said(&path, e))?;
            self.revisions.push(StoredRevision { number, saved: true, trained: Arc::new((revision, embeddings)) });
        }
        self.revisions.sort_by_key(|r| r.number);
        Ok(())
    }
}

/// The parsed parts of the automatic training settings.
#[derive(Default)]
pub(super) struct AutoSettings {
    config: Option<turbo_entity_linker::vocabulary_capture::TrainerConfig>,
    seed: Option<OntologyRevision>,
}

impl AutoSettings {
    pub(super) fn from_request(request: &ConfigureOntologyEvidenceRequest) -> Result<Self, crate::api::Failure> {
        let config =
            request.auto_train_config.as_ref().map(|c| convert::trainer_config_from_proto(c, 5)).transpose()?;
        let seed = request.auto_train_seed.as_ref();
        let seed = seed.map(|s| convert::revision_from_proto(s, 6, "auto_train_seed")).transpose()?;
        Ok(Self { config, seed })
    }

    pub(super) fn has_config(&self) -> bool {
        self.config.is_some()
    }
}

fn said(path: &Path, why: impl std::fmt::Display) -> String {
    format!("ontology trainer dir: '{}': {why}", path.display())
}

fn read<M: Message + Default>(path: &Path) -> Result<M, String> {
    let bytes = std::fs::read(path).map_err(|e| said(path, e))?;
    M::decode(bytes.as_slice()).map_err(|e| said(path, e))
}

impl OntologyTrainerRuntime {
    /// Writes the revisions and settings that are not on disk yet, and takes
    /// away the files of revisions that are no longer stored. What fails is
    /// tried again with the next save. Without a directory it does nothing.
    pub(super) fn save_records(&self) {
        let Some(file) = &self.file else { return };
        let _saving = file.saving();
        let (settings, revisions, dropped) = {
            let mut inner = self.lock();
            let trained_at = inner.last_auto_train_docs;
            let settings = std::mem::take(&mut inner.settings_unsaved)
                .then(|| KeptSettings { request: Some(inner.auto_request.clone()), trained_at });
            let unsaved = inner.revisions.iter().filter(|r| !r.saved);
            let revisions: Vec<_> = unsaved.map(|r| (r.number, Arc::clone(&r.trained))).collect();
            (settings, revisions, std::mem::take(&mut inner.dropped_revisions))
        };
        if settings.is_none() && revisions.is_empty() && dropped.is_empty() {
            return;
        }
        let write = |path: &Path, bytes: &[u8]| {
            VocabularyEvidenceStore::write_snapshot(path, bytes).map_err(|e| super::keep::reason(&e))
        };
        let mut error = None;
        let mut kept = Vec::new();
        for (number, trained) in revisions {
            let message = GetOntologyRevisionResponse {
                revision: Some(convert::revision_to_proto(&trained.0)),
                embeddings: Some(convert::embeddings_to_proto(&trained.1)),
            };
            match write(&revision_path(file.dir(), number), &message.encode_to_vec()) {
                Ok(()) => kept.push((number, trained)),
                Err(e) => error = Some(e),
            }
        }
        let settings_failed = settings.is_some_and(|settings| {
            let written = write(&file.dir().join("auto_train.pb"), &settings.encode_to_vec());
            written.map_err(|e| error = Some(e)).is_err()
        });
        let mut left = Vec::new();
        for number in dropped {
            match std::fs::remove_file(revision_path(file.dir(), number)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                    error = Some(e.to_string());
                    left.push(number);
                }
                _ => {}
            }
        }

        let mut inner = self.lock();
        for (number, trained) in kept {
            // One trained again under the same id meanwhile is still to be written.
            if let Some(stored) = inner.revisions.iter_mut().find(|r| r.number == number) {
                stored.saved = Arc::ptr_eq(&stored.trained, &trained);
            }
        }
        inner.settings_unsaved |= settings_failed;
        inner.dropped_revisions.append(&mut left);
        let before = std::mem::replace(&mut inner.records_error, error.clone());
        drop(inner);
        match (before, error) {
            (before, Some(e)) if before.as_ref() != Some(&e) => {
                eprintln!("turbo-kserve: ontology revisions are not being saved: {}: {e}", file.dir().display());
                file.wake();
            }
            (Some(_), None) => eprintln!("turbo-kserve: ontology revisions are saved again: {}", file.dir().display()),
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
