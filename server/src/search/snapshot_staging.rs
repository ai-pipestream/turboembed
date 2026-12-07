//! Private staging for one snapshot write.
//!
//! Each write makes its own staging directory inside the snapshot
//! directory, writes the snapshot to a file in it, renames that file onto
//! the destination and removes the directory. Staging is a directory so
//! that no snapshot name has to be reserved: a rename cannot replace a
//! directory with a file, so a write whose destination names a directory
//! another write is staging in fails and leaves that write's data alone,
//! and a name that is already taken, by a snapshot or by other staging,
//! is skipped.

#[cfg(unix)]
use std::ffi::CString;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, ErrorKind, Write};
#[cfg(unix)]
use std::os::unix::{ffi::OsStrExt, io::AsRawFd, io::FromRawFd};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::api::Result;
use crate::search::registry::io_err;

const TAG_ALPHABET: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
const TAG_LEN: usize = 6;
static NEXT_TAG: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to a staging file this call alone owns and renames it
/// onto `dest`, a file name directly inside `base_dir`. The staging
/// directory cleanup is attempted on either outcome. Errors after the rename
/// identify the snapshot as published, even if another writer has since
/// replaced it. With `sync` the staged file is synced before the rename
/// and, on Unix, the directory after it; without, nothing is synced and a
/// crash can lose a snapshot this call reported as written.
pub(super) fn publish_staged(base_dir: &Path, dest: &Path, bytes: &[u8], sync: bool) -> Result<()> {
    publish_staged_with(base_dir, dest, bytes, &NEXT_TAG, |file: &File| {
        if !sync {
            return Ok(());
        }
        #[cfg(test)]
        SYNCED_IN.lock().unwrap_or_else(|e| e.into_inner()).push(base_dir.to_path_buf());
        file.sync_all()
    })
}

/// The snapshot directory of each sync `publish_staged` has made, so that
/// a test can count the syncs of its own writes while others run.
#[cfg(test)]
static SYNCED_IN: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());

/// The syncs of one write with the syncs on: the staged file and, on Unix,
/// the snapshot directory.
#[cfg(test)]
pub(super) const SYNCS_PER_WRITE: usize = if cfg!(unix) { 2 } else { 1 };

/// How many syncs `publish_staged` has made for writes into `base_dir`.
#[cfg(test)]
pub(super) fn syncs_in(base_dir: &Path) -> usize {
    SYNCED_IN.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|dir| dir.as_path() == base_dir).count()
}

fn publish_staged_with(
    base_dir: &Path,
    dest: &Path,
    bytes: &[u8],
    sequence: &AtomicU64,
    sync: impl Fn(&File) -> io::Result<()>,
) -> Result<()> {
    #[cfg(unix)]
    let directory = File::open(base_dir.join(".")).map_err(|e| io_err(format!("open snapshot directory: {e}")))?;
    #[cfg(not(unix))]
    let directory = base_dir;
    #[cfg(unix)]
    let directory = &directory;
    let name = dest.file_name().expect("snapshot destination is a file name");
    publish_in(directory, name, bytes, sequence, sync)
}

fn publish_in(
    directory: &SnapshotDirectory,
    name: &OsStr,
    bytes: &[u8],
    sequence: &AtomicU64,
    sync: impl Fn(&File) -> io::Result<()>,
) -> Result<()> {
    let staging = create_staging_dir(directory, name, sequence)?;
    let staged = Path::new(&staging).join("snapshot");
    let renamed = (|| {
        let mut file =
            create_staged_file(directory, &staged).map_err(|e| io_err(format!("create snapshot temp file: {e}")))?;
        file.write_all(bytes).map_err(|e| io_err(format!("write snapshot temp file: {e}")))?;
        #[cfg(test)]
        super::snapshot_lock_tests::after_write(name);
        sync(&file).map_err(|e| io_err(format!("sync staged snapshot file before publication: {e}")))?;
        drop(file);
        rename_staged_file(directory, &staged, name).map_err(|e| io_err(format!("atomic rename snapshot file: {e}")))
    })();
    let removed = remove_staging(directory, &staging, &staged, renamed.is_ok());
    // Sync the destination name even if removing the empty staging directory failed.
    #[cfg(unix)]
    let published = renamed.and_then(|()| {
        sync(directory).map_err(|e| {
            io_err(format!(
                "the snapshot was published, but directory sync failed and crash durability is uncertain: {e}"
            ))
        })
    });
    #[cfg(not(unix))]
    let published = renamed;
    match (published, removed) {
        (Ok(()), Ok(())) => Ok(()),
        (Ok(()), Err(e)) => Err(io_err(format!(
            "the snapshot was published, but its staging directory `{staging}` was not removed: {e}"
        ))),
        (Err(failure), Ok(())) => Err(failure),
        (Err(mut failure), Err(e)) => {
            failure.message.push_str(&format!("; staging directory `{staging}` was not removed: {e}"));
            Err(failure)
        }
    }
}

/// The staging directory name for sequence number `seq`: `~t`, six
/// characters of `0-9a-z`, `.tmp`. It fits a DOS 8.3 name, so Windows adds
/// no short alias for it. The process id is mixed in so that a new process
/// does not start on the names an earlier one may have left behind.
fn staging_name(seq: u64) -> String {
    let mut n = u64::from(std::process::id()).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(seq);
    let mut name = String::from("~t");
    for _ in 0..TAG_LEN {
        name.push(char::from(TAG_ALPHABET[(n % 36) as usize]));
        n /= 36;
    }
    name.push_str(".tmp");
    name
}

/// Makes a directory in `base_dir` that did not exist before this call,
/// so only this call uses it.
fn create_staging_dir(directory: &SnapshotDirectory, dest: &OsStr, sequence: &AtomicU64) -> Result<String> {
    // An absent destination can still name the candidate on a filesystem
    // that ignores case or strips trailing periods and spaces.
    let dest_name = dest.to_str().map(|name| name.trim_end_matches(['.', ' ']).to_uppercase());
    loop {
        let name = staging_name(sequence.fetch_add(1, Ordering::Relaxed));
        if dest_name.as_deref().is_some_and(|dest| dest.eq_ignore_ascii_case(&name)) {
            continue;
        }
        match mkdir_staging(directory, &name) {
            Ok(()) => return Ok(name),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_err(format!("create snapshot staging directory: {e}"))),
        }
    }
}

// Unix resolves every staging and destination name relative to the handle
// that receives the final sync, even if the configured path is retargeted.
#[cfg(unix)]
type SnapshotDirectory = File;
#[cfg(not(unix))]
type SnapshotDirectory = Path;

#[cfg(unix)]
fn c_name(name: &OsStr) -> io::Result<CString> {
    CString::new(name.as_bytes()).map_err(|e| io::Error::new(ErrorKind::InvalidInput, e))
}

#[cfg(unix)]
fn checked(outcome: libc::c_int) -> io::Result<libc::c_int> {
    if outcome == -1 { Err(io::Error::last_os_error()) } else { Ok(outcome) }
}

#[cfg(unix)]
fn mkdir_staging(directory: &File, name: &str) -> io::Result<()> {
    let name = c_name(OsStr::new(name))?;
    // SAFETY: `directory` is an open descriptor and `name` a NUL-terminated string, both alive for the call.
    checked(unsafe { libc::mkdirat(directory.as_raw_fd(), name.as_ptr(), 0o777) }).map(drop)
}

#[cfg(not(unix))]
fn mkdir_staging(directory: &Path, name: &str) -> io::Result<()> {
    std::fs::create_dir(directory.join(name))
}

#[cfg(unix)]
fn create_staged_file(directory: &File, staged: &Path) -> io::Result<File> {
    let staged = c_name(staged.as_os_str())?;
    let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC;
    let mode: libc::c_uint = 0o666;
    // SAFETY: as in `mkdir_staging`; `mode` is the `c_uint` that `O_CREAT` reads.
    let fd = checked(unsafe { libc::openat(directory.as_raw_fd(), staged.as_ptr(), flags, mode) })?;
    // SAFETY: `openat` returned `fd` to this call alone, so the `File` is its only owner.
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(not(unix))]
fn create_staged_file(directory: &Path, staged: &Path) -> io::Result<File> {
    File::create(directory.join(staged))
}

#[cfg(unix)]
fn rename_staged_file(directory: &File, staged: &Path, name: &OsStr) -> io::Result<()> {
    let (staged, name, fd) = (c_name(staged.as_os_str())?, c_name(name)?, directory.as_raw_fd());
    // SAFETY: as in `mkdir_staging`, for both names.
    checked(unsafe { libc::renameat(fd, staged.as_ptr(), fd, name.as_ptr()) }).map(drop)
}

#[cfg(not(unix))]
fn rename_staged_file(directory: &Path, staged: &Path, name: &OsStr) -> io::Result<()> {
    std::fs::rename(directory.join(staged), directory.join(name))
}

#[cfg(unix)]
fn remove_staging(directory: &File, staging: &str, staged: &Path, published: bool) -> io::Result<()> {
    let (staging, staged, fd) = (c_name(OsStr::new(staging))?, c_name(staged.as_os_str())?, directory.as_raw_fd());
    if !published {
        // SAFETY: as in `mkdir_staging`.
        match checked(unsafe { libc::unlinkat(fd, staged.as_ptr(), 0) }) {
            Err(error) if error.kind() != ErrorKind::NotFound => return Err(error),
            _ => {}
        }
    }
    // SAFETY: as in `mkdir_staging`.
    checked(unsafe { libc::unlinkat(fd, staging.as_ptr(), libc::AT_REMOVEDIR) }).map(drop)
}

#[cfg(not(unix))]
fn remove_staging(directory: &Path, staging: &str, _staged: &Path, published: bool) -> io::Result<()> {
    let path = directory.join(staging);
    if published { std::fs::remove_dir(path) } else { std::fs::remove_dir_all(path) }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use turbo_scratch::Scratch;

    use super::*;

    #[cfg(unix)]
    #[test]
    fn snapshot_is_published_in_the_open_directory_after_path_changes() {
        use std::os::unix::fs::{MetadataExt, symlink};

        let root = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-directory-{}", std::process::id())));
        let original = root.join("original");
        let replacement = root.join("replacement");
        std::fs::create_dir_all(&original).unwrap();
        std::fs::create_dir(&replacement).unwrap();
        let base = root.join("current");
        let next = root.join("next");
        symlink(&original, &base).unwrap();
        let directory = File::open(base.join(".")).unwrap();
        symlink(&replacement, &next).unwrap();
        std::fs::rename(next, &base).unwrap();

        let expected = std::fs::metadata(&original).unwrap();
        let directory_synced = std::cell::Cell::new(false);
        publish_in(&directory, OsStr::new("index.snap"), b"snapshot", &AtomicU64::new(0), |file| {
            let meta = file.metadata()?;
            if meta.is_dir() {
                assert_eq!((meta.dev(), meta.ino()), (expected.dev(), expected.ino()));
                assert_eq!(
                    std::fs::read(original.join("index.snap"))
                        .expect("snapshot must be published in the synced directory"),
                    b"snapshot"
                );
                directory_synced.set(true);
            }
            file.sync_all()
        })
        .unwrap();
        assert!(directory_synced.get());
        assert_eq!(std::fs::read_dir(original).unwrap().count(), 1);
        assert_eq!(std::fs::read_dir(replacement).unwrap().count(), 0);
    }

    #[test]
    fn sync_errors_report_whether_the_snapshot_was_published() {
        let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-sync-{}", std::process::id())));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("index.snap");
        let cases: &[bool] = if cfg!(unix) { &[false, true] } else { &[false] };
        for &fail_directory in cases {
            std::fs::write(&dest, b"old").unwrap();
            let failure = publish_staged_with(&dir, &dest, b"replacement", &AtomicU64::new(0), |file| {
                let meta = file.metadata()?;
                if meta.is_file() {
                    assert_eq!(meta.len(), b"replacement".len() as u64);
                    assert_eq!(std::fs::read(&dest)?, b"old");
                }
                if meta.is_dir() == fail_directory { Err(io::Error::other("test sync error")) } else { file.sync_all() }
            })
            .unwrap_err();
            assert_eq!(failure.code, crate::api::TURBO_E_INTERNAL);
            let (message, expected) = if fail_directory {
                ("snapshot was published", &b"replacement"[..])
            } else {
                ("before publication", &b"old"[..])
            };
            assert!(failure.message.contains(message), "{}", failure.message);
            assert_eq!(std::fs::read(&dest).unwrap(), expected);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        }
    }

    #[test]
    fn a_snapshot_is_published_and_staging_removed_with_the_syncs_off() {
        let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-unsynced-{}", std::process::id())));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("index.snap");
        for (sync, bytes) in [(false, &b"first"[..]), (true, b"second"), (false, b"third")] {
            publish_staged(&dir, &dest, bytes, sync).unwrap();
            assert_eq!(std::fs::read(&dest).unwrap(), bytes);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        }
    }

    #[test]
    fn a_new_snapshot_can_use_the_first_staging_name() {
        let dir = Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-staging-dest-{}", std::process::id())));
        let candidate = staging_name(0);
        let names = [candidate.clone(), candidate.to_ascii_uppercase(), format!("{candidate}. ")];
        for (case, name) in names.iter().enumerate() {
            let base = dir.join(case.to_string());
            std::fs::create_dir_all(&base).unwrap();
            let dest = base.join(name);
            let sequence = AtomicU64::new(0);

            publish_staged_with(&base, &dest, b"snapshot bytes", &sequence, File::sync_all).unwrap();

            assert_eq!(sequence.load(Ordering::Relaxed), 2, "first candidate must be skipped");
            assert_eq!(std::fs::read(dest).unwrap(), b"snapshot bytes");
            assert_eq!(std::fs::read_dir(&base).unwrap().count(), 1);
        }
    }

    #[test]
    fn a_taken_staging_name_is_skipped_and_left_as_it_was() {
        let dir =
            Scratch::at(std::env::temp_dir().join(format!("turbo-snapshot-staging-taken-{}", std::process::id())));
        std::fs::create_dir_all(&dir).unwrap();
        // Other tests draw from the same sequence, so take enough of the
        // names that follow it that this write must meet one of them.
        let first = NEXT_TAG.load(Ordering::Relaxed);
        let taken: Vec<PathBuf> = (first..first + 256).map(|seq| dir.join(staging_name(seq))).collect();
        for (at, path) in taken.iter().enumerate() {
            if at % 2 == 0 {
                std::fs::write(path, b"saved earlier").unwrap();
            } else {
                std::fs::create_dir(path).unwrap();
                std::fs::write(path.join("snapshot"), b"in progress").unwrap();
            }
        }

        publish_staged(&dir, &dir.join("new.snap"), b"new", true).unwrap();

        assert_eq!(std::fs::read(dir.join("new.snap")).unwrap(), b"new");
        for (at, path) in taken.iter().enumerate() {
            let (file, expected) = if at % 2 == 0 {
                (path.clone(), &b"saved earlier"[..])
            } else {
                (path.join("snapshot"), &b"in progress"[..])
            };
            assert_eq!(std::fs::read(&file).unwrap(), expected, "{}", file.display());
        }
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), taken.len() + 1);
    }
}
