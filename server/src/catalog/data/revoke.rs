//! The Windows revoke by rename (#2450, #2573): the record is renamed to a
//! reserved name the listing passes over, then that name is removed.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use turbo_zoo::ZooError;

use super::{PENDING_TRIES, is_delete_pending, is_gone};

/// How long a rename refused as a pending delete keeps trying the name it
/// reserved before it gives that name up: a holder of the new file (a
/// scanner) lets go within it, which a fresh name would not wait for.
const WAIT_ON_A_NAME: Duration = Duration::from_millis(100);

/// How many reserved names a rename tries before a refusal surfaces.
const NAMES: u32 = 4;

/// How long an empty reservation is taken for a rename in flight.
const FRESH: Duration = Duration::from_secs(60);

/// Whether `name` is a record a revoke renamed away, or the name reserved
/// for one: `<key>.json.revoked.<pid>.<n>`.
pub(super) fn is_revoked_name(name: &str) -> bool {
    name.contains(".json.revoked.")
}

/// Whether a file of `m`, as the listing read it from the directory (on
/// Windows without opening the file), is an empty reservation still
/// waiting for its rename: stamped within a minute of now either way. One
/// with no readable time, or stamped further off in either direction, is
/// a leftover. The time comes from the file system and the age from this
/// clock, so on a shared directory a skew over a minute ends the guard.
pub(super) fn is_fresh_reservation(m: &fs::Metadata) -> bool {
    let off = |t: std::time::SystemTime| t.elapsed().unwrap_or_else(|e| e.duration());
    m.len() == 0 && m.modified().is_ok_and(|t| off(t) < FRESH)
}

pub(super) fn create_new(p: &Path) -> std::io::Result<()> {
    fs::OpenOptions::new().write(true).create_new(true).open(p).map(drop)
}

/// Reserves, with `create`, a name beside the record `path` that the
/// listing passes over; none when the directory is gone. A file left under
/// a pid that came round again is passed over, never overwritten. On
/// Windows one still held open and pending its delete refuses the create
/// as `pending` says, not as a name that exists, so it is passed over too,
/// a bounded number of times: a lasting denial still surfaces.
pub(super) fn reserve(
    path: &Path,
    mut create: impl FnMut(&Path) -> std::io::Result<()>,
    pending: impl Fn(&std::io::Error) -> bool,
) -> Result<Option<PathBuf>, ZooError> {
    // Counts up for the life of the process. Nothing outside can set it
    // back, so no two reservations here ask for the same name.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let base = path.file_name().unwrap_or_default().to_owned();
    let mut refused = 1;
    loop {
        let mut name = base.clone();
        name.push(format!(".revoked.{}.{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let gone = path.with_file_name(name);
        match create(&gone) {
            Ok(()) => return Ok(Some(gone)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) if pending(&e) && refused < PENDING_TRIES => refused += 1,
            Err(e) if is_gone(&e) => return Ok(None),
            Err(e) => return Err(ZooError::Io { path: gone, message: e.to_string() }),
        }
    }
}

/// Removes the record `path` by renaming it to a name the listing passes
/// over and then removing that name with `remove`; whether there was one.
/// A Windows delete without POSIX semantics leaves the name in place until
/// the last handle closes (#2450). A rename frees it at once, also while a
/// reader has the file open. A rename refused on its reserved target as a
/// pending delete (something opened the new file, or it is pending its own
/// delete) waits on that name for a while, then takes a fresh one (#2573).
pub(super) fn remove_by_rename(
    path: &Path,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<bool, ZooError> {
    remove_by_rename_with(path, create_new, is_delete_pending, |from, to| fs::rename(from, to), remove)
}

pub(super) fn remove_by_rename_with(
    path: &Path,
    mut create: impl FnMut(&Path) -> std::io::Result<()>,
    pending: impl Fn(&std::io::Error) -> bool,
    mut rename: impl FnMut(&Path, &Path) -> std::io::Result<()>,
    remove: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<bool, ZooError> {
    let mut names = 1;
    loop {
        let Some(gone) = reserve(path, &mut create, &pending)? else { return Ok(false) };
        let since = Instant::now();
        let mut nap = Duration::from_millis(1);
        let e = loop {
            match rename(path, &gone) {
                Ok(()) => {
                    // Done at the rename; a failed delete is left for a listing.
                    if let Err(e) = remove(&gone)
                        && !is_gone(&e)
                    {
                        eprintln!("turbo-kserve: revoke: {}: {e}; left for a later listing to remove", gone.display());
                    }
                    return Ok(true);
                }
                Err(e) if pending(&e) && since.elapsed() < WAIT_ON_A_NAME => {
                    std::thread::sleep(nap);
                    nap = (nap * 2).min(Duration::from_millis(16));
                }
                Err(e) => break e,
            }
        };
        let _ = fs::remove_file(&gone);
        if is_gone(&e) {
            return Ok(false);
        }
        if !pending(&e) || names == NAMES {
            return Err(ZooError::Io { path: path.to_path_buf(), message: e.to_string() });
        }
        names += 1;
    }
}
