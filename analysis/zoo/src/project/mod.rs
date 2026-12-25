//! Project manifests (`turbo-zoo.yaml`) and pinned lockfiles
//! (`turbo-zoo.lock.json`) for reproducible artifact deployments.
//!
//! - [`Project`]: the desired artifact references a deployment asks for,
//!   parsed and written in canonical YAML with zero external YAML crates.
//! - [`Lockfile`]: the complete pinned set of artifacts and companion files
//!   (such as a checkpoint's standalone tokenizer or a head's base encoder),
//!   recording every file's URL, mirror URLs, byte size, SHA-256, SHA-512,
//!   and compressed wire digest.
//! - [`resolve_lock`] and [`add_to_project`]: resolve `turbo-zoo.yaml`
//!   against an [`Index`](crate::Index), preserving existing pins or
//!   upgrading to the newest revisions (`lock --upgrade`).
//! - [`sync_lock`]: restore and verify every locked file into a zoo cache
//!   from the lockfile alone, enforcing licence acceptances and refusing on
//!   any digest mismatch.

mod lock;
mod resolve;
mod sync;
mod yaml;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use crate::error::ZooError;

pub use lock::{LOCK_FILE, LOCK_VERSION, LockedArtifact, LockedRevision, Lockfile};
pub use resolve::{LockMode, add_to_project, resolve_lock};
pub use sync::{SyncOptions, SyncedArtifact, sync_lock};
pub use yaml::{PROJECT_FILE, PROJECT_VERSION, Project};

/// File paths for a project manifest and its companion lockfile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectPaths {
    pub project: PathBuf,
    pub lock: PathBuf,
}

impl ProjectPaths {
    /// Default `turbo-zoo.yaml` and `turbo-zoo.lock.json` inside `dir`.
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let dir = dir.as_ref();
        ProjectPaths { project: dir.join(PROJECT_FILE), lock: dir.join(LOCK_FILE) }
    }

    /// Paths anchored at an explicit project manifest file, placing
    /// `turbo-zoo.lock.json` in the same directory unless overridden.
    pub fn from_project_file(project: impl Into<PathBuf>) -> Self {
        let project = project.into();
        let lock = match project.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(LOCK_FILE),
            _ => PathBuf::from(LOCK_FILE),
        };
        ProjectPaths { project, lock }
    }

    /// Overrides the lockfile path.
    pub fn with_lock(mut self, lock: impl Into<PathBuf>) -> Self {
        self.lock = lock.into();
        self
    }
}

/// Initializes a new empty `turbo-zoo.yaml` and `turbo-zoo.lock.json` at
/// `paths`, refusing when either file already exists.
pub fn init(paths: &ProjectPaths) -> Result<(Project, Lockfile), ZooError> {
    for existing in [&paths.project, &paths.lock] {
        match std::fs::symlink_metadata(existing) {
            Ok(_) => {
                return Err(ZooError::Project(format!("{}: already exists", existing.display())));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(ZooError::Io { path: existing.clone(), message: e.to_string() }),
        }
    }
    let project = Project::new();
    let lock = Lockfile::empty();
    project.save(&paths.project)?;
    lock.save(&paths.lock)?;
    Ok((project, lock))
}
