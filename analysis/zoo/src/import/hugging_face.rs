//! A Hugging Face model repository at a pinned commit, read as an index
//! entry: the repository's own listing at that commit names the files
//! and their sizes, every file is fetched at the commit and held to it,
//! and the entry pins what was read.

use std::path::PathBuf;
use std::str::FromStr;

use super::{Described, described, manifest_record};
use crate::digest::{GitBlob, Sha256, Sha512};
use crate::error::{Check, ZooError};
use crate::fetch::{Kept, Transport};
use crate::index::{Artifact, ArtifactId, File, Format, Kind, MANIFEST, ModelType, RelPath, Revisions, Url};
use crate::licence::Licence;

/// Hugging Face's own address.
pub const HUGGING_FACE: &str = "https://huggingface.co";

/// The most the repository's listing may be.
const LISTING_BYTES: u64 = 8 << 20;

/// The most entries one page of the listing holds; a listing this long
/// may have been cut, so it is refused.
const LISTING_PAGE: usize = 1000;

/// A repository, a commit, and what an entry holds that neither says.
#[derive(Debug, Clone)]
pub struct RepoImport {
    pub id: ArtifactId,
    /// The model repository, `<owner>/<name>`.
    pub repo: String,
    /// The commit, as 40 lowercase hex digits. A branch or tag is refused:
    /// it may move.
    pub commit: String,
    /// The files to list, by their path in the repository, in this order;
    /// empty for every file of the commit, in the listing's order.
    pub files: Vec<String>,
    /// With `bundle`, the repository holds a sealed bundle directory and
    /// the entry is a `TYPE_ENCODER_BUNDLE` one, its `kind`, `format`,
    /// `version` and bundle record taken from the manifest. Otherwise the
    /// entry is an analysis artifact of this `kind` and `format`.
    pub bundle: bool,
    pub kind: Kind,
    pub format: Format,
    /// The entry's `version`; the commit when none is given.
    pub version: Option<String>,
    /// The artifact's own licence, as its publisher states it at
    /// `described.license_terms`.
    pub license: Licence,
    pub described: Described,
    /// A cache directory, the one a [`crate::Zoo`] fetches into. Each
    /// file the importer reads is kept there as the entry's file, so a
    /// fetch of the entry downloads nothing more, and a file already
    /// there under the digest the source names is not downloaded again.
    pub keep: Option<PathBuf>,
}

/// One file of the listing: its path in the repository, and what the
/// importer reads of it there, or why it cannot take it. A file that is
/// not imported does not hold up those that are.
struct Listed {
    name: String,
    file: Result<ListedFile, String>,
}

/// A file's path, its size, and what the repository records of its
/// bytes.
struct ListedFile {
    path: RelPath,
    size: u64,
    recorded: Recorded,
}

/// What a listing records of a file's bytes: for a file kept in large
/// file storage its SHA-256, for any other the id git gives it.
enum Recorded {
    Sha256(Sha256),
    Blob(GitBlob),
}

impl Recorded {
    /// The check `bytes` fail, with what was recorded and what they are;
    /// none when they are the file.
    fn differs(&self, bytes: &[u8]) -> Option<(Check, String, String)> {
        match self {
            Recorded::Sha256(r) => {
                Some(Sha256::of(bytes)).filter(|h| h != r).map(|h| (Check::Sha256, r.to_string(), h.to_string()))
            }
            Recorded::Blob(r) => {
                Some(GitBlob::of(bytes)).filter(|h| h != r).map(|h| (Check::GitBlob, r.to_string(), h.to_string()))
            }
        }
    }
}

fn is_commit(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn is_repo(s: &str) -> bool {
    let part = |p: &str| {
        !p.is_empty()
            && !p.starts_with('.')
            && !p.contains("..")
            && p.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    };
    matches!(s.split_once('/'), Some((owner, name)) if part(owner) && part(name))
}

/// `path` as an address carries it: a `/` between its parts, and every
/// byte that an address reads as anything but part of a path, a space
/// and each byte of a character outside ASCII among them,
/// percent-encoded.
fn in_address(path: &RelPath) -> String {
    let mut out = String::with_capacity(path.as_str().len());
    for b in path.as_str().bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b'+' | b'=' | b'@' | b',') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The files of the listing `bytes` hold, directories left out.
fn listing(fail: &dyn Fn(String) -> ZooError, bytes: &[u8]) -> Result<Vec<Listed>, ZooError> {
    let v: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| fail(format!("the repository listing is not JSON: {e}")))?;
    let entries = v.as_array().ok_or_else(|| fail("the repository listing is not a list".into()))?;
    if entries.len() >= LISTING_PAGE {
        return Err(fail(format!("the repository lists {LISTING_PAGE} entries or more, which may not be all of them")));
    }
    let mut out = Vec::new();
    for e in entries {
        let text = |name: &str| e.get(name).and_then(|s| s.as_str()).unwrap_or_default();
        if text("type") != "file" {
            continue;
        }
        let path = text("path");
        let bad = |what: &str| format!("the repository listing gives {path:?} {what}");
        let lfs = e.get("lfs").filter(|l| !l.is_null());
        let size = lfs.and_then(|l| l.get("size")).or_else(|| e.get("size")).and_then(|s| s.as_u64());
        let file = (|| -> Result<ListedFile, String> {
            let path = RelPath::from_str(path).map_err(|_| bad("a path the zoo does not take"))?;
            let size = size.ok_or_else(|| bad("no size"))?;
            let oid = |of: &serde_json::Value| of.get("oid").and_then(|o| o.as_str()).map(str::to_owned);
            let recorded = match lfs {
                Some(l) => Recorded::Sha256(oid(l).and_then(|o| o.parse().ok()).ok_or_else(|| bad("no SHA-256"))?),
                None => Recorded::Blob(oid(e).and_then(|o| o.parse().ok()).ok_or_else(|| bad("no git blob id"))?),
            };
            Ok(ListedFile { path, size, recorded })
        })();
        out.push(Listed { name: path.to_owned(), file });
    }
    Ok(out)
}

/// The entry of the repository `spec.repo` at `spec.commit`, read through
/// `transport` from `endpoint` ([`HUGGING_FACE`]). Each file's address is
/// `<endpoint>/<repo>/resolve/<commit>/<path>`. A file is refused when it
/// is not the size the listing gives, or not the bytes the repository
/// records: by SHA-256 for a file in large file storage, by the id git
/// gives it for any other. The entry then pins the size, SHA-256 and
/// SHA-512 of the bytes read. A revision that is
/// not a commit, a file the commit does not hold, and an entry the index
/// would not load are refused too.
pub fn hugging_face(transport: &dyn Transport, endpoint: &str, spec: RepoImport) -> Result<Artifact, ZooError> {
    let id = spec.id.clone();
    let fail = |message: String| ZooError::Import { id: id.clone(), message };
    if !is_repo(&spec.repo) {
        return Err(fail(format!("{:?} is not a repository, <owner>/<name>", spec.repo)));
    }
    if !is_commit(&spec.commit) {
        return Err(fail(format!(
            "{:?} is not a commit (40 lowercase hex digits); a branch or tag may move and is not imported",
            spec.commit
        )));
    }
    let endpoint = endpoint.trim_end_matches('/');
    let address = |s: String| Url::from_str(&s).map_err(fail);
    let get = |url: &Url, size: u64| {
        transport.get(url, size).map_err(|message| ZooError::Transport { url: url.to_string(), message })
    };
    let tree = address(format!("{endpoint}/api/models/{}/tree/{}?recursive=true", spec.repo, spec.commit))?;
    let bytes = get(&tree, LISTING_BYTES)?;
    if bytes.len() as u64 > LISTING_BYTES {
        return Err(fail(format!("the repository listing is over {LISTING_BYTES} bytes")));
    }
    let mut listed = listing(&fail, &bytes)?;
    if !spec.files.is_empty() {
        let mut chosen = Vec::with_capacity(spec.files.len());
        for want in &spec.files {
            let at = listed
                .iter()
                .position(|l| l.name == *want)
                .ok_or_else(|| fail(format!("the commit holds no file {want:?} (or it is named twice)")))?;
            chosen.push(listed.remove(at));
        }
        listed = chosen;
    }
    if listed.is_empty() {
        return Err(fail("the commit holds no file".into()));
    }

    let mut kept = spec.keep.as_deref().map(|cache| Kept::new(cache, id.as_str()));
    let mut files = Vec::with_capacity(listed.len());
    let mut manifest = None;
    for l in listed {
        let l = l.file.map_err(fail)?;
        let url = address(format!("{endpoint}/{}/resolve/{}/{}", spec.repo, spec.commit, in_address(&l.path)))?;
        // A kept file is taken from the cache when it is the bytes the
        // repository records.
        let held = match &kept {
            Some(k) => k.held(l.path.as_str(), l.size, |b| l.recorded.differs(b).is_none())?,
            None => None,
        };
        let fresh = held.is_none();
        let bytes = match held {
            Some(bytes) => bytes,
            None => get(&url, l.size)?,
        };
        let differs = |check, expected: String, actual: String| ZooError::Integrity {
            id: id.clone(),
            path: l.path.to_string(),
            check,
            expected,
            actual,
        };
        if bytes.len() as u64 != l.size {
            return Err(differs(Check::Size, l.size.to_string(), bytes.len().to_string()));
        }
        if let Some((check, expected, actual)) = l.recorded.differs(&bytes) {
            return Err(differs(check, expected, actual));
        }
        let sha256 = Sha256::of(&bytes);
        if let Some(k) = kept.as_mut().filter(|_| fresh) {
            k.keep(l.path.as_str(), &bytes)?;
        }
        files.push(File {
            path: l.path,
            url,
            also: Vec::new(),
            size: l.size,
            sha256,
            sha512: Sha512::of(&bytes),
            download: None,
        });
        if files.last().is_some_and(|f| f.path.as_str() == MANIFEST) {
            manifest = Some(bytes);
        }
    }

    let (model_type, kind, format, version, record) = if spec.bundle {
        let bytes = manifest.as_deref().ok_or_else(|| fail(format!("a bundle needs {MANIFEST} among its files")))?;
        let (record, _) = manifest_record(&id, bytes)?;
        (ModelType::EncoderBundle, Kind::Model, Format::Bundle, record.revision.clone(), Some(record))
    } else {
        (ModelType::AnalysisArtifact, spec.kind, spec.format, spec.version.unwrap_or_else(|| spec.commit.clone()), None)
    };
    let task = record.as_ref().map(|r| r.task);
    let artifact = Artifact {
        id: spec.id,
        model_type,
        kind,
        component: spec.described.component.or_else(|| task.and_then(super::component_of)),
        language: spec.described.language,
        format,
        device_tier: None,
        version,
        title: None,
        description: None,
        license: spec.license,
        license_terms: spec.described.license_terms,
        trained_on: spec.described.trained_on,
        class: spec.license.class(),
        attribution: spec.described.attribution,
        origin: spec.described.origin,
        bundle: record,
        files,
        revisions: Revisions::default(),
    };
    let artifact = described(artifact, manifest.as_deref())?;
    // Only an accepted entry's files go into the cache.
    if let Some(k) = kept {
        k.accept()?;
    }
    Ok(artifact)
}
