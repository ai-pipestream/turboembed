//! Restoring and verifying a zoo cache directly from `turbo-zoo.lock.json`
//! without consulting `zoo.json`, refusing on any tampered cached or fetched
//! file.

use std::fs;
use std::path::{Path, PathBuf};

use crate::accept::{Acceptances, UserId};
use crate::error::ZooError;
use crate::fetch::status::{Local, dirs_exist, local_file};
use crate::fetch::{Transport, make_dirs, unpack, verify, write_atomic};
use crate::index::{Artifact, File, MANIFEST, ModelType, check_manifest};
use crate::licence::{LicenceClass, Policy};

use super::lock::{LockedArtifact, Lockfile};

/// Policy and image-bundling controls for [`sync_lock`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SyncOptions {
    pub policy: Policy,
    /// When `true`, refuses any locked artifact whose licence class may not be
    /// bundled and shipped in a container image (`!class.may_bundle()`, i.e.
    /// anything other than [`LicenceClass::Permissive`]).
    pub shippable_only: bool,
}

/// One locked artifact restored and verified on disk by [`sync_lock`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncedArtifact {
    pub artifact: Artifact,
    /// `<cache>/<id>` or `<cache>/<id>@revision-<YYYY-MM-DD>`.
    pub dir: PathBuf,
    /// Local path of every verified file, in the lock entry's file order.
    pub files: Vec<PathBuf>,
}

/// Restores every artifact in `lock` into `cache` from the lockfile alone:
/// - Checks `--shippable-only` (`CLASS_PERMISSIVE`) when requested;
/// - Checks [`Acceptances`] for every accept-first artifact before touching
///   the cache or transport;
/// - Re-verifies every file already in `cache` by exact size, SHA-256, and
///   SHA-512, **refusing immediately with [`ZooError::Integrity`]** if any
///   cached file was tampered with;
/// - Fetches missing files through `transport`, verifying compressed wire
///   digests (when present), unpacked size, SHA-256, and SHA-512 before
///   atomic placement, so corrupt bytes are never written to `cache`;
/// - Verifies `manifest.json` against the locked entry for
///   [`ModelType::EncoderBundle`] artifacts.
pub fn sync_lock(
    lock: &Lockfile,
    cache: &Path,
    user: &UserId,
    load_acceptances: impl FnOnce() -> Result<Acceptances, ZooError>,
    transport: &dyn Transport,
    options: SyncOptions,
) -> Result<Vec<SyncedArtifact>, ZooError> {
    let artifacts: Vec<Artifact> = lock.entries().iter().map(LockedArtifact::to_artifact).collect();

    if options.shippable_only {
        for a in &artifacts {
            if !a.class.may_bundle() {
                return Err(ZooError::Lock(format!(
                    "{}: {} cannot be baked into a container image; --shippable-only allows only {}",
                    a.id,
                    a.class,
                    LicenceClass::Permissive
                )));
            }
        }
    }

    check_all_acceptances(&artifacts, user, options.policy, load_acceptances)?;

    let mut synced = Vec::with_capacity(artifacts.len());
    for a in artifacts {
        let one = sync_one(a, cache, transport)?;
        synced.push(one);
    }
    Ok(synced)
}

fn check_all_acceptances(
    artifacts: &[Artifact],
    user: &UserId,
    policy: Policy,
    load_acceptances: impl FnOnce() -> Result<Acceptances, ZooError>,
) -> Result<(), ZooError> {
    let needs_any = artifacts.iter().any(|a| !a.licences_to_accept(policy).is_empty());
    if !needs_any {
        return Ok(());
    }
    let acceptances = load_acceptances()?;
    for a in artifacts {
        let needed = a.licences_to_accept(policy);
        let missing: Vec<_> = needed.into_iter().filter(|r| !acceptances.has(user, r)).collect();
        if !missing.is_empty() {
            return Err(ZooError::NotAccepted { id: a.id.clone(), class: a.class, user: user.to_string(), missing });
        }
    }
    Ok(())
}

fn sync_one(a: Artifact, cache: &Path, transport: &dyn Transport) -> Result<SyncedArtifact, ZooError> {
    let cache_dir = a.cache_dir_name().into_owned();
    let dir = cache.join(&cache_dir);
    let mut files = Vec::with_capacity(a.files.len());

    for f in &a.files {
        let local = dir.join(f.path.as_str());
        let state =
            if dirs_exist(cache, &cache_dir, f.path.as_str())? { local_file(&a, f, &local)? } else { Local::Missing };
        match state {
            Local::Verified => {}
            Local::Mismatch(tampered) => return Err(tampered),
            Local::Missing => fetch_and_store(&a, f, cache, &cache_dir, &local, transport)?,
        }
        files.push(local);
    }

    if a.model_type == ModelType::EncoderBundle {
        let manifest = dir.join(MANIFEST);
        let bytes = fs::read(&manifest).map_err(|e| ZooError::Io { path: manifest, message: e.to_string() })?;
        check_manifest(&a, &bytes)?;
    }

    Ok(SyncedArtifact { artifact: a, dir, files })
}

fn fetch_and_store(
    a: &Artifact,
    f: &File,
    cache: &Path,
    cache_dir: &str,
    local: &Path,
    transport: &dyn Transport,
) -> Result<(), ZooError> {
    make_dirs(cache, cache_dir, f.path.as_str())?;
    let raw = transport.get_file(a, f).map_err(|message| {
        let own = format!("{}: ", f.url);
        let message = match message.strip_prefix(&own) {
            Some(rest) if !f.also.is_empty() => rest.to_owned(),
            _ => message,
        };
        ZooError::Transport { url: f.url.to_string(), message }
    })?;
    let unpacked = unpack(a, f, raw)?;
    verify(a, f, &unpacked)?;
    write_atomic(local, &unpacked)
}
