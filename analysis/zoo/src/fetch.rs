//! Fetching an artifact: the licence check, then each file, verified by
//! size, SHA-256 and SHA-512 before it is written or handed out. A file
//! served compressed is checked by its download size and SHA-256 first,
//! then unpacked and checked as any other.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::accept::{Acceptances, UserId};
use crate::digest::{Sha256, Sha512};
use crate::error::{Check, ZooError};
use crate::index::{Artifact, File, Index, MANIFEST, ModelType, check_manifest};
use crate::licence::Policy;

mod bucket;
#[cfg(feature = "http")]
mod drive;
mod kept;
#[cfg(feature = "http")]
mod oauth;
#[cfg(feature = "http")]
mod oci;
#[cfg(feature = "http")]
mod s3;
#[cfg(feature = "http")]
pub mod sigv4;
mod sources;
pub(crate) mod status;
mod transport;

pub use bucket::valid_bucket;
#[cfg(feature = "http")]
pub use drive::{DRIVE_ENDPOINT, DriveAuth, GoogleDrive};
pub(crate) use kept::Kept;
#[cfg(feature = "http")]
pub use oauth::{DRIVE_READONLY, GOOGLE_AUTH_ENDPOINT, GOOGLE_TOKEN_ENDPOINT, GoogleOAuth, Grant, Pkce, Renewing};
#[cfg(feature = "http")]
pub use oci::OciRegistry;
#[cfg(feature = "http")]
pub use s3::S3Bucket;
pub use sources::{Blobs, Directory, Keep, Sources};
pub use status::CacheStatus;
#[cfg(feature = "http")]
pub use transport::{CONNECT_TIMEOUT, Http, READ_TIMEOUT, agent_config, agent_config_with};
pub use transport::{Mirror, Offline, Transport, most_bytes};

use status::{Local, local_file};

/// An artifact whose files are all on disk and verified.
#[derive(Debug)]
pub struct Fetched<'a> {
    pub artifact: &'a Artifact,
    /// `<cache>/<id>`.
    pub dir: PathBuf,
    /// Each file's local path, in the index's order.
    pub files: Vec<PathBuf>,
}

impl Fetched<'_> {
    /// The local path of the artifact's only file; `None` for an artifact
    /// of several files.
    pub fn single(&self) -> Option<&Path> {
        match self.files.as_slice() {
            [one] => Some(one),
            _ => None,
        }
    }
}

/// An index, the directory its artifacts are cached in, and the policy
/// choices. Annotators ask it for a model by id and get back verified
/// local files.
pub struct Zoo<'t> {
    index: Index,
    cache: PathBuf,
    policy: Policy,
    transport: &'t dyn Transport,
}

impl<'t> Zoo<'t> {
    pub fn new(index: Index, cache: PathBuf, policy: Policy, transport: &'t dyn Transport) -> Zoo<'t> {
        Zoo { index, cache, policy, transport }
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    /// The artifact `id`, if `user` may have it: listed (not refused), and
    /// every term [`Artifact::licences_to_accept`] gives accepted by
    /// `user`. Touches no file.
    pub fn permit(&self, id: &str, user: &UserId, acceptances: &Acceptances) -> Result<&Artifact, ZooError> {
        self.permit_with(id, user, || Ok(acceptances.clone()))
    }

    /// [`Zoo::permit`], reading the acceptances through `load` only when
    /// the artifact needs some: a permissive artifact is handed out
    /// whatever state the acceptance file is in.
    pub fn permit_with(
        &self,
        id: &str,
        user: &UserId,
        load: impl FnOnce() -> Result<Acceptances, ZooError>,
    ) -> Result<&Artifact, ZooError> {
        let a = self.index.get(id)?;
        let needed = a.licences_to_accept(self.policy);
        if needed.is_empty() {
            return Ok(a);
        }
        let acceptances = load()?;
        let missing: Vec<_> = needed.into_iter().filter(|r| !acceptances.has(user, r)).collect();
        if !missing.is_empty() {
            return Err(ZooError::NotAccepted { id: a.id.clone(), class: a.class, user: user.to_string(), missing });
        }
        Ok(a)
    }

    /// Ensures the redistributable artifact `id`'s files are on disk and
    /// verified: enforces `Acceptances` for `CLASS_LGPL`,
    /// `CLASS_SHARE_ALIKE` and `CLASS_GPL`, and refuses `CLASS_LOCAL_ONLY`
    /// with [`ZooError::LocalOnly`] before touching the transport.
    pub fn ensure(&self, id: &str, user: &UserId, acceptances: &Acceptances) -> Result<Fetched<'_>, ZooError> {
        self.ensure_with(id, user, || Ok(acceptances.clone()))
    }

    /// [`Zoo::ensure`], reading the acceptances through `load` only when
    /// the artifact needs some ([`Zoo::permit_with`]).
    pub fn ensure_with(
        &self,
        id: &str,
        user: &UserId,
        load: impl FnOnce() -> Result<Acceptances, ZooError>,
    ) -> Result<Fetched<'_>, ZooError> {
        let a = self.index.get(id)?;
        if !a.class.may_redistribute() {
            return Err(ZooError::LocalOnly { id: a.id.clone() });
        }
        self.fetch_with(id, user, load)
    }

    /// The artifact `id`'s files on disk, after [`Zoo::permit`]. A file in
    /// the cache is read and verified on every call; one that is absent,
    /// or does not verify, is fetched again. Fetched bytes are verified
    /// before they are written, so a file that fails its check is never
    /// left in the cache under its name.
    pub fn fetch(&self, id: &str, user: &UserId, acceptances: &Acceptances) -> Result<Fetched<'_>, ZooError> {
        self.fetch_with(id, user, || Ok(acceptances.clone()))
    }

    /// [`Zoo::fetch`], reading the acceptances through `load` only when
    /// the artifact needs some ([`Zoo::permit_with`]).
    pub fn fetch_with(
        &self,
        id: &str,
        user: &UserId,
        load: impl FnOnce() -> Result<Acceptances, ZooError>,
    ) -> Result<Fetched<'_>, ZooError> {
        let a = self.permit_with(id, user, load)?;
        let cache_dir = a.cache_dir_name();
        let dir = self.cache.join(cache_dir.as_ref());
        let mut files = Vec::with_capacity(a.files.len());
        for f in &a.files {
            let local = dir.join(f.path.as_str());
            make_dirs(&self.cache, cache_dir.as_ref(), f.path.as_str())?;
            let cached = matches!(local_file(a, f, &local)?, Local::Verified);
            if !cached {
                let bytes = self.transport.get_file(a, f).map_err(|message| {
                    // A joined multi-location error starts with the file's
                    // own address, which this wrap names at the front, so
                    // that exact prefix comes off before it is added again.
                    // A single location's read is wrapped as it is.
                    let own = format!("{}: ", f.url);
                    let message = match message.strip_prefix(&own) {
                        Some(rest) if !f.also.is_empty() => rest.to_owned(),
                        _ => message,
                    };
                    ZooError::Transport { url: f.url.to_string(), message }
                })?;
                let bytes = unpack(a, f, bytes)?;
                verify(a, f, &bytes)?;
                write_atomic(&local, &bytes)?;
            }
            files.push(local);
        }
        // An encoder bundle's manifest, verified above as the entry's
        // file, must describe the entry: the same model and files.
        if a.model_type == ModelType::EncoderBundle {
            let manifest = dir.join(MANIFEST);
            let bytes = fs::read(&manifest).map_err(|e| ZooError::Io { path: manifest, message: e.to_string() })?;
            check_manifest(a, &bytes)?;
        }
        Ok(Fetched { artifact: a, dir, files })
    }
}

/// The file `bytes` fetched from `file.url` hold: the bytes themselves,
/// or, for a file served compressed, the bytes unpacked after their own
/// size and SHA-256 are checked. Bytes that are not the wire bytes but
/// verify as the file itself are kept as they are: a transport decoded a
/// `Content-Encoding` the server sent.
pub fn unpack(artifact: &Artifact, file: &File, bytes: Vec<u8>) -> Result<Vec<u8>, ZooError> {
    let Some(d) = &file.download else { return Ok(bytes) };
    let fail = |check, expected: String, actual: String| ZooError::Integrity {
        id: artifact.id.clone(),
        path: file.path.to_string(),
        check,
        expected,
        actual,
    };
    let decoded = |bytes: &[u8]| verify(artifact, file, bytes).is_ok();
    if bytes.len() as u64 != d.download_bytes {
        if decoded(&bytes) {
            return Ok(bytes);
        }
        return Err(fail(Check::DownloadSize, d.download_bytes.to_string(), bytes.len().to_string()));
    }
    let sha256 = Sha256::of(&bytes);
    if sha256 != d.download_sha256 {
        if decoded(&bytes) {
            return Ok(bytes);
        }
        return Err(fail(Check::DownloadSha256, d.download_sha256.to_string(), sha256.to_string()));
    }
    crate::transfer::unpack(d.compression, &bytes, file.size).map_err(|e| fail(Check::Unpack, file.size.to_string(), e))
}

/// Check `bytes` against `file`'s size, SHA-256 and SHA-512, in that
/// order, naming the first check that fails with both values.
pub fn verify(artifact: &Artifact, file: &File, bytes: &[u8]) -> Result<(), ZooError> {
    let fail = |check, expected: String, actual: String| ZooError::Integrity {
        id: artifact.id.clone(),
        path: file.path.to_string(),
        check,
        expected,
        actual,
    };
    let size = bytes.len() as u64;
    if size != file.size {
        return Err(fail(Check::Size, file.size.to_string(), size.to_string()));
    }
    let sha256 = Sha256::of(bytes);
    if sha256 != file.sha256 {
        return Err(fail(Check::Sha256, file.sha256.to_string(), sha256.to_string()));
    }
    let sha512 = Sha512::of(bytes);
    if sha512 != file.sha512 {
        return Err(fail(Check::Sha512, file.sha512.to_string(), sha512.to_string()));
    }
    Ok(())
}

/// Make `<cache>/<id>` and the directories of `path` under it, one
/// component at a time, checking each that exists before anything is
/// made below it: a symlink or a non-directory on the way is an error, so
/// the zoo never creates, reads or writes anything outside the cache. The
/// cache directory itself is the caller's choice and may be a symlink.
pub(crate) fn make_dirs(cache: &Path, id: &str, path: &str) -> Result<(), ZooError> {
    let io = |p: &Path, e: std::io::Error| ZooError::Io { path: p.to_path_buf(), message: e.to_string() };
    fs::create_dir_all(cache).map_err(|e| io(cache, e))?;
    let mut dir = cache.to_path_buf();
    // `id` and every component of `path` were checked when the index was
    // read: no empty, `.` or `..` component and no separator in `id`.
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
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match fs::create_dir(&dir) {
                Ok(()) => {}
                // Made by another process since: checked again below.
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let m = fs::symlink_metadata(&dir).map_err(|e| io(&dir, e))?;
                    if !m.is_dir() || m.file_type().is_symlink() {
                        return Err(ZooError::Io { path: dir, message: "is not a plain directory".into() });
                    }
                }
                Err(e) => return Err(io(&dir, e)),
            },
            Err(e) => return Err(io(&dir, e)),
        }
    }
    Ok(())
}

/// Write through a temporary name beside `dest`, so an interrupted write
/// leaves no file that looks complete. The name is this write's own
/// (`<name>.partial.<pid>.<n>`, the next `n` when a name is taken) and is
/// created anew, never opened through a symlink, so writers of the same file in other threads or processes
/// never touch each other's bytes: the last rename wins, and each rename
/// puts a whole file in place. The temporary file is removed when a write
/// fails. The rename replaces `dest` itself, also when `dest` is a symlink.
pub(crate) fn write_atomic(dest: &Path, bytes: &[u8]) -> Result<(), ZooError> {
    write_atomic_as(dest, bytes, false)
}

/// [`write_atomic`]; with `private`, the file is made readable and
/// writable by its owner alone on Unix, before any byte is written.
pub(crate) fn write_atomic_as(dest: &Path, bytes: &[u8], private: bool) -> Result<(), ZooError> {
    let tmp = write_partial(dest, bytes, private)?;
    let renamed = put_in_place(&tmp, dest);
    if renamed.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    renamed
}

/// The first half of [`write_atomic_as`]: `bytes` written whole and
/// synced under a temporary name beside `dest`, which is returned. The
/// temporary file is removed when the write fails.
pub(crate) fn write_partial(dest: &Path, bytes: &[u8], private: bool) -> Result<PathBuf, ZooError> {
    static WRITES: AtomicU64 = AtomicU64::new(0);
    let io = |p: &Path, e: std::io::Error| ZooError::Io { path: p.to_path_buf(), message: e.to_string() };
    let parent = dest
        .parent()
        .ok_or_else(|| ZooError::Io { path: dest.to_path_buf(), message: "no parent directory".into() })?;
    fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    let base = dest
        .file_name()
        .ok_or_else(|| ZooError::Io { path: dest.to_path_buf(), message: "no file name".into() })?
        .to_owned();
    // A name left by a killed process whose pid came round again is
    // passed over, neither opened nor removed.
    let (tmp, mut f) = loop {
        let mut name = base.clone();
        name.push(format!(".partial.{}.{}", std::process::id(), WRITES.fetch_add(1, Ordering::Relaxed)));
        let tmp = dest.with_file_name(name);
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if private {
            std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        }
        #[cfg(not(unix))]
        let _ = private;
        match options.open(&tmp) {
            Ok(f) => break (tmp, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io(&tmp, e)),
        }
    };
    let written = f.write_all(bytes).and_then(|_| f.sync_all()).map_err(|e| io(&tmp, e));
    drop(f);
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written.map(|()| tmp)
}

/// The second half of [`write_atomic_as`]: the rename that puts the whole
/// file `tmp` in place as `dest`.
pub(crate) fn put_in_place(tmp: &Path, dest: &Path) -> Result<(), ZooError> {
    denied_again(|| fs::rename(tmp, dest))
        .map_err(|e| ZooError::Io { path: dest.to_path_buf(), message: e.to_string() })
}

/// `op`, tried again on Windows while it is denied, up to about a second.
/// Windows refuses to stat, open or replace a file that another handle is
/// deleting or replacing with access denied; such a handle is short-lived.
/// A denial that lasts longer is returned.
pub(super) fn denied_again<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut tries = 0;
    loop {
        match op() {
            Err(e) if cfg!(windows) && e.kind() == std::io::ErrorKind::PermissionDenied && tries < 100 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            done => return done,
        }
    }
}
