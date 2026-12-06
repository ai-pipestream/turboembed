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

use std::fs::File;
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::api::Result;
use crate::search::registry::io_err;

const TAG_ALPHABET: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
const TAG_LEN: usize = 6;
static NEXT_TAG: AtomicU64 = AtomicU64::new(0);

/// Writes `bytes` to a staging file this call alone owns and renames it
/// onto `dest`, a file name directly inside `base_dir`. The staging
/// directory is cleaned up on either outcome. Errors after the rename
/// identify the snapshot as published, even if another writer has since
/// replaced it.
pub(super) fn publish_staged(base_dir: &Path, dest: &Path, bytes: &[u8]) -> Result<()> {
    publish_staged_with(base_dir, dest, bytes, &NEXT_TAG, File::sync_all)
}

fn publish_staged_with(
    base_dir: &Path,
    dest: &Path,
    bytes: &[u8],
    sequence: &AtomicU64,
    sync: impl Fn(&File) -> io::Result<()>,
) -> Result<()> {
    #[cfg(unix)]
    let directory =
        File::open(base_dir.join(".")).map_err(|e| io_err(format!("open snapshot directory for sync: {e}")))?;
    let staging = create_staging_dir(base_dir, dest, sequence)?;
    let staged = staging.join("snapshot");
    let renamed = (|| {
        let mut file = File::create(&staged).map_err(|e| io_err(format!("create snapshot temp file: {e}")))?;
        file.write_all(bytes).map_err(|e| io_err(format!("write snapshot temp file: {e}")))?;
        sync(&file).map_err(|e| io_err(format!("sync staged snapshot file before publication: {e}")))?;
        drop(file);
        std::fs::rename(&staged, dest).map_err(|e| io_err(format!("atomic rename snapshot file: {e}")))
    })();
    let removed = match renamed {
        Ok(()) => std::fs::remove_dir(&staging),
        Err(_) => std::fs::remove_dir_all(&staging),
    };
    // Sync the destination name even if removing the empty staging directory failed.
    #[cfg(unix)]
    let published = renamed.and_then(|()| {
        sync(&directory).map_err(|e| {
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
            "the snapshot was published, but its staging directory `{}` was not removed: {e}",
            staging.display()
        ))),
        (Err(failure), Ok(())) => Err(failure),
        (Err(mut failure), Err(e)) => {
            failure.message.push_str(&format!("; staging directory `{}` was not removed: {e}", staging.display()));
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
fn create_staging_dir(base_dir: &Path, dest: &Path, sequence: &AtomicU64) -> Result<PathBuf> {
    // An absent destination can still name the candidate on a filesystem
    // that ignores case or strips trailing periods and spaces.
    let dest_name =
        dest.file_name().and_then(|name| name.to_str()).map(|name| name.trim_end_matches(['.', ' ']).to_uppercase());
    loop {
        let name = staging_name(sequence.fetch_add(1, Ordering::Relaxed));
        if dest_name.as_deref().is_some_and(|dest| dest.eq_ignore_ascii_case(&name)) {
            continue;
        }
        let staging = base_dir.join(name);
        match std::fs::create_dir(&staging) {
            Ok(()) => return Ok(staging),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_err(format!("create snapshot staging directory: {e}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use turbo_scratch::Scratch;

    use super::*;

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

        publish_staged(&dir, &dir.join("new.snap"), b"new").unwrap();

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
