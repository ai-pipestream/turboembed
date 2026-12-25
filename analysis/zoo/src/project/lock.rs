//! Strict JSON lockfile (`turbo-zoo.lock.json`) pinning every artifact,
//! companion artifact, file URL, byte size, and SHA-256 / SHA-512 digest.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::ZooError;
use crate::fetch::write_atomic;
use crate::index::{
    Artifact, ArtifactId, ArtifactRef, Bundle, Component, DeviceTier, File, Format, Kind, Language, ModelType,
    RefSelector, RevisionDate, Revisions, TrainingData, Url, check_artifact,
};
use crate::licence::{Licence, LicenceClass};

use super::yaml::{PROJECT_FILE, Project};

/// Default lockfile name beside `turbo-zoo.yaml`.
pub const LOCK_FILE: &str = "turbo-zoo.lock.json";

/// The only `zoo_lock_version` this build reads and writes.
pub const LOCK_VERSION: u32 = 1;

/// Pinned dated revision metadata recorded in [`LockedArtifact`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LockedRevision {
    pub date: RevisionDate,
    pub reason: String,
}

/// One pinned artifact entry in `turbo-zoo.lock.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LockedArtifact {
    pub id: ArtifactId,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<LockedRevision>,
    /// Whether this artifact is requested directly in `turbo-zoo.yaml`.
    pub requested: bool,
    /// Artifacts in the lockfile that pull this entry in as a companion
    /// (for example a standalone tokenizer or a head's base encoder).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dependency_of: Vec<ArtifactId>,
    #[serde(rename = "type", default, skip_serializing_if = "ModelType::is_default")]
    pub model_type: ModelType,
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<Component>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<Language>,
    pub format: Format,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_tier: Option<DeviceTier>,
    pub license: Licence,
    pub license_terms: Url,
    pub trained_on: Vec<TrainingData>,
    pub class: LicenceClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Url>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<Bundle>,
    pub files: Vec<File>,
}

impl LockedArtifact {
    /// Captures a resolved [`Artifact`] view as a pinned lock entry.
    pub fn from_artifact(artifact: &Artifact, requested: bool, mut dependency_of: Vec<ArtifactId>) -> Self {
        dependency_of.sort();
        dependency_of.dedup();
        let revision = artifact.active_revision().map(|r| LockedRevision { date: r.date, reason: r.reason.clone() });
        LockedArtifact {
            id: artifact.id.clone(),
            version: artifact.version.clone(),
            revision,
            requested,
            dependency_of,
            model_type: artifact.model_type,
            kind: artifact.kind,
            component: artifact.component,
            language: artifact.language.clone(),
            format: artifact.format,
            device_tier: artifact.device_tier,
            license: artifact.license,
            license_terms: artifact.license_terms.clone(),
            trained_on: artifact.trained_on.clone(),
            class: artifact.class,
            attribution: artifact.attribution.clone(),
            origin: artifact.origin.clone(),
            bundle: artifact.bundle.clone(),
            files: artifact.files.clone(),
        }
    }

    /// Reconstructs the materialized [`Artifact`] view directly from this
    /// lock entry without consulting `zoo.json`.
    pub fn to_artifact(&self) -> Artifact {
        let revisions = match &self.revision {
            Some(rev) => Revisions::active_only(rev.date, rev.reason.clone(), self.bundle.clone(), self.files.clone()),
            None => Revisions::default(),
        };
        Artifact {
            id: self.id.clone(),
            model_type: self.model_type,
            kind: self.kind,
            component: self.component,
            language: self.language.clone(),
            format: self.format,
            device_tier: self.device_tier,
            version: self.version.clone(),
            title: None,
            description: None,
            license: self.license,
            license_terms: self.license_terms.clone(),
            trained_on: self.trained_on.clone(),
            class: self.class,
            attribution: self.attribution.clone(),
            origin: self.origin.clone(),
            bundle: self.bundle.clone(),
            files: self.files.clone(),
            revisions,
        }
    }

    /// Isolated cache directory name under `<home>/artifacts/`: `<id>` or
    /// `<id>@revision-<YYYY-MM-DD>`.
    pub fn cache_dir_name(&self) -> Cow<'_, str> {
        match &self.revision {
            Some(rev) => Cow::Owned(format!("{}@revision-{}", self.id, rev.date)),
            None => Cow::Borrowed(self.id.as_str()),
        }
    }

    /// Immutable [`ArtifactRef`] naming this exact locked release.
    pub fn pinned_ref(&self) -> ArtifactRef {
        match &self.revision {
            Some(rev) => ArtifactRef {
                id: self.id.clone(),
                selector: RefSelector::Revision { version: self.version.clone(), date: rev.date },
            },
            None => ArtifactRef { id: self.id.clone(), selector: RefSelector::NoRevision(self.version.clone()) },
        }
    }

    /// Whether this locked entry satisfies `reference` from `turbo-zoo.yaml`.
    pub fn satisfies(&self, reference: &ArtifactRef) -> bool {
        if self.id != reference.id {
            return false;
        }
        match &reference.selector {
            RefSelector::Latest => true,
            RefSelector::VersionLatest(v) => self.version == *v,
            RefSelector::NoRevision(v) => self.version == *v && self.revision.is_none(),
            RefSelector::Revision { version, date } => {
                self.version == *version && self.revision.as_ref().is_some_and(|r| r.date == *date)
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LockfileWire {
    zoo_lock_version: u32,
    artifacts: Vec<LockedArtifact>,
}

/// Validated, deterministically sorted `turbo-zoo.lock.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Lockfile {
    entries: Vec<LockedArtifact>,
}

impl Lockfile {
    /// Empty lockfile (`zoo_lock_version: 1`, `artifacts: []`).
    pub fn empty() -> Self {
        Lockfile { entries: Vec::new() }
    }

    /// Validates and sorts `entries` deterministically by `id`.
    pub fn new(mut entries: Vec<LockedArtifact>) -> Result<Self, ZooError> {
        for entry in &mut entries {
            entry.dependency_of.sort();
            entry.dependency_of.dedup();
        }
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        validate_entries(&entries)?;
        Ok(Lockfile { entries })
    }

    /// All locked artifacts in canonical `id` order.
    pub fn entries(&self) -> &[LockedArtifact] {
        &self.entries
    }

    /// Looks up a locked entry by [`ArtifactId`].
    pub fn get(&self, id: &ArtifactId) -> Option<&LockedArtifact> {
        self.entries.iter().find(|e| &e.id == id)
    }

    /// Parses and validates `turbo-zoo.lock.json` bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, ZooError> {
        let mut wire: LockfileWire = serde_json::from_slice(bytes).map_err(|e| ZooError::Lock(e.to_string()))?;
        if wire.zoo_lock_version != LOCK_VERSION {
            return Err(ZooError::Lock(format!("zoo_lock_version {} is not {LOCK_VERSION}", wire.zoo_lock_version)));
        }
        validate_entries(&wire.artifacts)?;
        for entry in &mut wire.artifacts {
            entry.dependency_of.sort();
            entry.dependency_of.dedup();
        }
        wire.artifacts.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(Lockfile { entries: wire.artifacts })
    }

    /// Reads and validates a lockfile from `path`.
    pub fn load(path: &Path) -> Result<Self, ZooError> {
        match fs::read(path) {
            Ok(bytes) => Self::parse(&bytes).map_err(|e| match e {
                ZooError::Lock(m) => ZooError::Lock(format!("{}: {m}", path.display())),
                other => other,
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(ZooError::Lock(format!(
                "{}: not found; run `turbo-zoo lock` or `turbo-zoo add` first",
                path.display()
            ))),
            Err(e) => Err(ZooError::Io { path: path.to_path_buf(), message: e.to_string() }),
        }
    }

    /// Writes canonical pretty JSON ending with `\n` atomically to `path`.
    pub fn save(&self, path: &Path) -> Result<(), ZooError> {
        write_atomic(path, self.to_canonical_json().as_bytes())
    }

    /// Serializes the lockfile in deterministic two-space indented JSON with
    /// a trailing newline.
    pub fn to_canonical_json(&self) -> String {
        let wire = LockfileWire { zoo_lock_version: LOCK_VERSION, artifacts: self.entries.clone() };
        let mut out = serde_json::to_string_pretty(&wire).expect("a validated lockfile always serializes");
        out.push('\n');
        out
    }

    /// Verifies that this lockfile matches every requested entry of `project`
    /// with no missing, unsatisfied, or stale requested entries.
    pub fn check_matches_project(&self, project: &Project) -> Result<(), ZooError> {
        for r in project.artifacts() {
            let Some(locked) = self.get(&r.id) else {
                return Err(ZooError::Lock(format!(
                    "lockfile is out of sync with {PROJECT_FILE}: missing requested artifact `{r}`; run `turbo-zoo lock`"
                )));
            };
            if !locked.requested {
                return Err(ZooError::Lock(format!(
                    "lockfile is out of sync with {PROJECT_FILE}: `{}` is not marked requested; run `turbo-zoo lock`",
                    r.id
                )));
            }
            if !locked.satisfies(r) {
                return Err(ZooError::Lock(format!(
                    "lockfile is out of sync with {PROJECT_FILE}: locked `{}` does not satisfy `{r}`; run `turbo-zoo lock`",
                    locked.pinned_ref()
                )));
            }
        }
        for entry in &self.entries {
            if entry.requested && project.get(&entry.id).is_none() {
                return Err(ZooError::Lock(format!(
                    "lockfile is out of sync with {PROJECT_FILE}: `{}` is no longer requested; run `turbo-zoo lock`",
                    entry.id
                )));
            }
        }
        Ok(())
    }
}

fn validate_entries(entries: &[LockedArtifact]) -> Result<(), ZooError> {
    let mut ids = BTreeSet::new();
    for entry in entries {
        let artifact = entry.to_artifact();
        let computed = check_artifact(&artifact, &mut ids).map_err(|e| match e {
            ZooError::Index(m) => ZooError::Lock(m),
            other => other,
        })?;
        if computed == LicenceClass::Refused {
            let licences = artifact.licences().filter(|l| l.class() == LicenceClass::Refused).collect();
            return Err(ZooError::Refused { id: artifact.id, licences });
        }
        if !entry.requested && entry.dependency_of.is_empty() {
            return Err(ZooError::Lock(format!(
                "{}: neither requested nor a dependency of another locked artifact",
                entry.id
            )));
        }
    }

    let mut dependents_to_children: BTreeMap<&ArtifactId, Vec<&ArtifactId>> = BTreeMap::new();
    for entry in entries {
        let mut seen_deps = BTreeSet::new();
        for parent in &entry.dependency_of {
            if parent == &entry.id {
                return Err(ZooError::Lock(format!("{}: cannot list itself in dependency_of", entry.id)));
            }
            if !seen_deps.insert(parent) {
                return Err(ZooError::Lock(format!("{}: duplicate `{parent}` in dependency_of", entry.id)));
            }
            if !ids.contains(parent) {
                return Err(ZooError::Lock(format!(
                    "{}: dependency_of names `{parent}`, which is not in the lockfile",
                    entry.id
                )));
            }
            dependents_to_children.entry(parent).or_default().push(&entry.id);
        }
    }

    // Every locked entry must be reachable from at least one requested entry.
    let mut reachable = BTreeSet::new();
    let mut queue = VecDeque::new();
    for entry in entries.iter().filter(|e| e.requested) {
        if reachable.insert(&entry.id) {
            queue.push_back(&entry.id);
        }
    }
    while let Some(cur) = queue.pop_front() {
        if let Some(children) = dependents_to_children.get(cur) {
            for &child in children {
                if reachable.insert(child) {
                    queue.push_back(child);
                }
            }
        }
    }
    if let Some(orphan) = entries.iter().find(|e| !reachable.contains(&e.id)) {
        return Err(ZooError::Lock(format!("{}: dependency cycle not rooted at any requested artifact", orphan.id)));
    }
    Ok(())
}
