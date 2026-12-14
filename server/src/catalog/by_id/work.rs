//! The working directories a seal makes under `bundles/`, and the sweep
//! that removes those a killed start left.
//!
//! Each seal works in `.partial.<pid>.<n>/` and holds an exclusive lock on
//! `.partial.<pid>.<n>.lock` beside it for as long as it runs: the lock
//! file is made and locked before the directory, and removed after it. A
//! start killed mid-seal (a kill signal, the OOM killer, an evicted pod)
//! cannot remove its directory, but the operating system drops its lock,
//! so the next seal's sweep finds a lock file nobody holds and removes it
//! with its directory. A lock still held is a live seal and stays.

use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A working directory of this seal's own, removed with its lock file when
/// dropped, whether the seal succeeded or not.
pub(super) struct Work {
    pub dir: PathBuf,
    lock: PathBuf,
    held: Option<File>,
}

impl Work {
    /// A new, empty working directory under `root`, its lock held: the
    /// next `n` when a name is taken.
    pub fn new(root: &Path) -> Result<Work, String> {
        static SEALS: AtomicU64 = AtomicU64::new(0);
        loop {
            let n = SEALS.fetch_add(1, Ordering::Relaxed);
            let name = format!(".partial.{}.{n}", std::process::id());
            let lock = root.join(format!("{name}.lock"));
            let held = match OpenOptions::new().write(true).create_new(true).open(&lock) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", lock.display())),
            };
            held.lock().map_err(|e| format!("{}: {e}", lock.display()))?;
            let dir = root.join(name);
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Work { dir, lock, held: Some(held) }),
                // Not this seal's: leave the directory, give the name up.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    drop(held);
                    let _ = fs::remove_file(&lock);
                }
                Err(e) => {
                    drop(held);
                    let _ = fs::remove_file(&lock);
                    return Err(format!("{}: {e}", dir.display()));
                }
            }
        }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
        drop(self.held.take());
        let _ = fs::remove_file(&self.lock);
    }
}

/// Removes every working directory under `root` whose lock nobody holds,
/// with its lock file. A name that is not `.partial.<digits>.<digits>.lock`
/// is not a seal's and stays.
pub(super) fn sweep(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(stem) = name.to_str().and_then(|n| n.strip_prefix(".partial.")?.strip_suffix(".lock")) else {
            continue;
        };
        let mut parts = stem.split('.');
        let digits = |p: Option<&str>| p.is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()));
        if !(digits(parts.next()) && digits(parts.next()) && parts.next().is_none()) {
            continue;
        }
        let lock = entry.path();
        let Ok(file) = OpenOptions::new().write(true).open(&lock) else { continue };
        if file.try_lock().is_err() {
            continue;
        }
        let dir = root.join(format!(".partial.{stem}"));
        match fs::remove_dir_all(&dir) {
            Ok(()) => eprintln!("turbo-kserve: removed {}, left by a start that did not finish", dir.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => continue,
        }
        drop(file);
        let _ = fs::remove_file(&lock);
    }
}

#[cfg(test)]
mod tests {
    use super::{Work, sweep};

    #[test]
    fn a_sweep_keeps_a_running_seals_directory_and_the_seal_removes_it_when_done() {
        let root =
            turbo_scratch::Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-work-{}", std::process::id())));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let work = Work::new(&root).unwrap();
        std::fs::write(work.dir.join("weights"), b"fetched so far").unwrap();
        sweep(&root);
        assert!(work.dir.join("weights").exists(), "a held lock is a live seal");
        let (dir, lock) = (work.dir.clone(), work.lock.clone());
        assert!(lock.exists());
        drop(work);
        assert!(!dir.exists() && !lock.exists());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    }
}
