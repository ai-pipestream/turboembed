//! What the cache holds of an artifact, read without fetching or writing.

use std::fs;
use std::path::Path;

use super::{Zoo, denied_again, verify};
use crate::error::{Check, ZooError};
use crate::index::{Artifact, File, MANIFEST, ModelType, check_manifest};

/// An artifact's files in the cache, as [`Zoo::cache_status`] finds them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheStatus {
    /// Every file is there and verifies by size, SHA-256 and SHA-512.
    Cached,
    /// This file, the first in the index's order, is not there.
    Missing { file: String },
    /// This file is there and does not verify; [`Zoo::fetch`] would fetch
    /// it again. For an encoder bundle whose files all verify, the
    /// manifest when it does not describe the entry
    /// ([`ZooError::Bundle`]): [`Zoo::fetch`] refuses such a bundle.
    Corrupt { file: String, reason: ZooError },
}

/// One cached file: verified, absent, or there with other bytes.
pub(crate) enum Local {
    Verified,
    Missing,
    Mismatch(ZooError),
}

/// The file at `local`, checked against `file`. A symlink, or anything
/// but a plain file, is an error: the zoo writes only plain files.
pub(crate) fn local_file(artifact: &Artifact, file: &File, local: &Path) -> Result<Local, ZooError> {
    let io = |message: String| ZooError::Io { path: local.to_path_buf(), message };
    // A stat or a read can meet a file another writer is replacing; on
    // Windows that is a short-lived access denied (`denied_again`).
    match denied_again(|| fs::symlink_metadata(local)) {
        Ok(m) if m.file_type().is_symlink() => Err(io("is a symlink; the zoo writes only plain files".into())),
        Ok(m) if !m.is_file() => Err(io("is not a plain file".into())),
        Ok(m) if m.len() != file.size => Ok(Local::Mismatch(ZooError::Integrity {
            id: artifact.id.clone(),
            path: file.path.to_string(),
            check: Check::Size,
            expected: file.size.to_string(),
            actual: m.len().to_string(),
        })),
        Ok(_) => {
            // Another process may remove or replace the file between the
            // stat and the read; that is a missing file, not an error.
            let bytes = match denied_again(|| fs::read(local)) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Local::Missing),
                Err(e) => return Err(io(e.to_string())),
            };
            Ok(verify(artifact, file, &bytes).map_or_else(Local::Mismatch, |()| Local::Verified))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Local::Missing),
        Err(e) => Err(io(e.to_string())),
    }
}

/// Whether `<cache>/<id>` and the directories of `path` under it are all
/// there, each a plain directory. A symlink or a non-directory on the way
/// is an error, as in `make_dirs`; nothing is made.
pub(crate) fn dirs_exist(cache: &Path, id: &str, path: &str) -> Result<bool, ZooError> {
    let mut dir = cache.to_path_buf();
    if !dir.is_dir() {
        return Ok(false);
    }
    let mut parts: Vec<&str> = path.split('/').collect();
    parts.pop();
    for part in std::iter::once(id).chain(parts) {
        dir.push(part);
        match fs::symlink_metadata(&dir) {
            Ok(m) if m.file_type().is_symlink() => {
                return Err(ZooError::Io {
                    path: dir,
                    message: "is a symlink; the zoo makes only plain directories in its cache".into(),
                });
            }
            Ok(m) if m.is_dir() => {}
            Ok(_) => return Err(ZooError::Io { path: dir, message: "is not a directory".into() }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(ZooError::Io { path: dir, message: e.to_string() }),
        }
    }
    Ok(true)
}

impl Zoo<'_> {
    /// Whether the artifact `id` is in the cache, every file read and
    /// verified, with no fetch and no write. No licence is checked, and no
    /// path is handed out: [`Zoo::fetch`] hands out the files once the
    /// user may have them. A refused or unknown id is an error, as for
    /// [`Zoo::fetch`].
    pub fn cache_status(&self, id: &str) -> Result<CacheStatus, ZooError> {
        let a = self.index.get(id)?;
        let cache_dir = a.cache_dir_name();
        for f in &a.files {
            let file = || f.path.to_string();
            if !dirs_exist(&self.cache, cache_dir.as_ref(), f.path.as_str())? {
                return Ok(CacheStatus::Missing { file: file() });
            }
            match local_file(a, f, &self.cache.join(cache_dir.as_ref()).join(f.path.as_str()))? {
                Local::Verified => {}
                Local::Missing => return Ok(CacheStatus::Missing { file: file() }),
                Local::Mismatch(reason) => return Ok(CacheStatus::Corrupt { file: file(), reason }),
            }
        }
        // As in a fetch: a bundle is held only when its manifest, verified
        // above as the entry's file, describes the entry.
        if a.model_type == ModelType::EncoderBundle {
            let manifest = self.cache.join(cache_dir.as_ref()).join(MANIFEST);
            let bytes = match denied_again(|| fs::read(&manifest)) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(CacheStatus::Missing { file: MANIFEST.to_owned() });
                }
                Err(e) => return Err(ZooError::Io { path: manifest, message: e.to_string() }),
            };
            if let Err(reason) = check_manifest(a, &bytes) {
                return Ok(CacheStatus::Corrupt { file: MANIFEST.to_owned(), reason });
            }
        }
        Ok(CacheStatus::Cached)
    }
}
