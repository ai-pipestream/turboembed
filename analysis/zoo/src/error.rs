//! What can go wrong in the zoo.

use std::fmt;
use std::path::PathBuf;

use crate::index::ArtifactId;
use crate::licence::{Licence, LicenceClass, Requirement};

/// Which check a file failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    Size,
    Sha256,
    Sha512,
    /// A compressed file's bytes on the wire, before unpacking.
    DownloadSize,
    DownloadSha256,
    /// The compressed bytes do not unpack to the file's size.
    Unpack,
    /// An importer's check of a file against the id git gives it.
    GitBlob,
}

impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Check::Size => "size",
            Check::Sha256 => "SHA-256",
            Check::Sha512 => "SHA-512",
            Check::DownloadSize => "download size",
            Check::DownloadSha256 => "download SHA-256",
            Check::Unpack => "unpacked file",
            Check::GitBlob => "git blob id",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZooError {
    /// The index is malformed or inconsistent.
    Index(String),
    /// The acceptance file is malformed or inconsistent.
    Acceptances(String),
    /// The holders file is malformed, or a holder is not one it takes.
    Holders(String),
    /// The project file (`turbo-zoo.yaml`) is malformed or inconsistent.
    Project(String),
    /// The lock file (`turbo-zoo.lock.json`) is malformed, out of sync, or violates policy.
    Lock(String),
    /// An artifact reference (`<id>@...`) is syntactically malformed.
    InvalidReference(String),
    /// No artifact of the index matches this id or reference.
    NotFound(String),
    /// The artifact is under terms the zoo refuses: it is not listed and
    /// never fetched.
    Refused { id: ArtifactId, licences: Vec<Licence> },
    /// The artifact is `CLASS_LOCAL_ONLY` (trained on recipe-only or
    /// non-redistributable data) and cannot be fetched as a redistributable
    /// model or head from a remote zoo source.
    LocalOnly { id: ArtifactId },
    /// The artifact's class needs the user's acceptance of these licences,
    /// and the user has not accepted them.
    NotAccepted { id: ArtifactId, class: LicenceClass, user: String, missing: Vec<Requirement> },
    /// A fetched or cached file is not the one the index describes.
    Integrity { id: ArtifactId, path: String, check: Check, expected: String, actual: String },
    /// An encoder bundle's manifest is not the one its entry describes.
    Bundle { id: ArtifactId, message: String },
    /// A model in another layout cannot be imported as it is.
    Import { id: ArtifactId, message: String },
    /// The transport could not fetch an address.
    Transport { url: String, message: String },
    /// Reading or writing a local file failed.
    Io { path: PathBuf, message: String },
}

impl fmt::Display for ZooError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ZooError::Index(m) => write!(f, "zoo index: {m}"),
            ZooError::Acceptances(m) => write!(f, "acceptance file: {m}"),
            ZooError::Holders(m) => write!(f, "holders: {m}"),
            ZooError::Project(m) => write!(f, "zoo project: {m}"),
            ZooError::Lock(m) => write!(f, "zoo lock: {m}"),
            ZooError::InvalidReference(m) => write!(f, "artifact reference: {m}"),
            ZooError::NotFound(id) => write!(f, "{id}: the zoo has no artifact with this id"),
            ZooError::LocalOnly { id } => {
                write!(f, "{id}: CLASS_LOCAL_ONLY cannot be fetched from a remote zoo source")
            }
            ZooError::Refused { id, licences } => {
                write!(f, "{id}: refused, the zoo does not list or fetch artifacts under ")?;
                for (i, l) in licences.iter().enumerate() {
                    let sep = if i == 0 { "" } else { ", " };
                    match l.refusal() {
                        Some(r) => write!(f, "{sep}{l} ({r})")?,
                        None => write!(f, "{sep}{l}")?,
                    }
                }
                Ok(())
            }
            ZooError::NotAccepted { id, class, user, missing } => {
                write!(f, "{id}: {class} needs the licence accepted before it is fetched; {user} has not accepted ")?;
                for (i, r) in missing.iter().enumerate() {
                    let sep = if i == 0 { "" } else { ", " };
                    write!(f, "{sep}{r}")?;
                }
                Ok(())
            }
            ZooError::Integrity { id, path, check, expected, actual } => {
                write!(f, "{id}/{path}: {check} is {actual}, the index says {expected}")
            }
            ZooError::Bundle { id, message } => write!(f, "{id}: {message}"),
            ZooError::Import { id, message } => write!(f, "{id}: {message}"),
            ZooError::Transport { url, message } => write!(f, "GET {url}: {message}"),
            ZooError::Io { path, message } => write!(f, "{}: {message}", path.display()),
        }
    }
}

impl std::error::Error for ZooError {}
