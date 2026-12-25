//! Artifact reference parsing and resolution: `<id>`, `<id>@<version>`,
//! `<id>@<version>-revision-<date>`, and `<id>@<version>-no-revision`.

use std::fmt;
use std::str::FromStr;

use super::revision::RevisionDate;
use super::{Artifact, ArtifactId, Index};
use crate::error::ZooError;

const NO_REVISION_SUFFIX: &str = "-no-revision";
const REVISION_INFIX: &str = "-revision-";

/// Whether `s` is a valid base `version` string on an [`Artifact`] or in an
/// [`ArtifactRef`]: non-empty, trimmed, free of `@` and control characters,
/// and carrying no `-no-revision` or `-revision-` revision selector.
pub(super) fn valid_version_text(s: &str) -> bool {
    !s.is_empty()
        && s.trim() == s
        && !s.contains('@')
        && !s.chars().any(char::is_control)
        && !s.ends_with(NO_REVISION_SUFFIX)
        && !s.contains(REVISION_INFIX)
}

/// Which release of an artifact an [`ArtifactRef`] selects.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RefSelector {
    /// Bare `<id>`: the artifact's latest revision (or original when unrevised).
    Latest,
    /// `<id>@<version>`: the latest revision of `<version>` (or original when
    /// `<version>` has no revisions).
    VersionLatest(String),
    /// `<id>@<version>-no-revision`: strictly the original unrevised release
    /// of `<version>`, even when newer revisions exist.
    NoRevision(String),
    /// `<id>@<version>-revision-<date>`: that exact dated revision of `<version>`.
    Revision { version: String, date: RevisionDate },
}

/// A parsed artifact reference (`<id>`, `<id>@<version>`,
/// `<id>@<version>-revision-<date>`, or `<id>@<version>-no-revision`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArtifactRef {
    pub id: ArtifactId,
    pub selector: RefSelector,
}

impl ArtifactRef {
    /// Bare `<id>` reference selecting the latest revision.
    pub fn bare(id: ArtifactId) -> Self {
        ArtifactRef { id, selector: RefSelector::Latest }
    }

    /// `<id>@<version>` reference selecting the latest revision of `version`.
    pub fn version(id: ArtifactId, version: impl Into<String>) -> Result<Self, String> {
        let version = check_version(version.into())?;
        Ok(ArtifactRef { id, selector: RefSelector::VersionLatest(version) })
    }

    /// `<id>@<version>-no-revision` reference selecting the original release.
    pub fn no_revision(id: ArtifactId, version: impl Into<String>) -> Result<Self, String> {
        let version = check_version(version.into())?;
        Ok(ArtifactRef { id, selector: RefSelector::NoRevision(version) })
    }

    /// `<id>@<version>-revision-<date>` reference selecting a dated revision.
    pub fn revision(id: ArtifactId, version: impl Into<String>, date: RevisionDate) -> Result<Self, String> {
        let version = check_version(version.into())?;
        Ok(ArtifactRef { id, selector: RefSelector::Revision { version, date } })
    }

    /// The version named after `@`, or `None` for a bare `<id>`.
    pub fn version_str(&self) -> Option<&str> {
        match &self.selector {
            RefSelector::Latest => None,
            RefSelector::VersionLatest(v) | RefSelector::NoRevision(v) | RefSelector::Revision { version: v, .. } => {
                Some(v.as_str())
            }
        }
    }
}

fn check_version(version: String) -> Result<String, String> {
    if valid_version_text(&version) { Ok(version) } else { Err(format!("{version:?} is not a valid artifact version")) }
}

impl fmt::Display for ArtifactRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.selector {
            RefSelector::Latest => write!(f, "{}", self.id),
            RefSelector::VersionLatest(v) => write!(f, "{}@{v}", self.id),
            RefSelector::NoRevision(v) => write!(f, "{}@{v}{NO_REVISION_SUFFIX}", self.id),
            RefSelector::Revision { version, date } => write!(f, "{}@{version}{REVISION_INFIX}{date}", self.id),
        }
    }
}

impl FromStr for ArtifactRef {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let Some((raw_id, spec)) = s.split_once('@') else {
            let id: ArtifactId = s.parse()?;
            return Ok(ArtifactRef::bare(id));
        };
        if raw_id.is_empty() {
            return Err(format!("{s:?}: missing artifact id before '@'"));
        }
        let id: ArtifactId = raw_id.parse()?;
        if spec.is_empty() {
            return Err(format!("{s:?}: missing version after '@'"));
        }
        if spec.contains('@') {
            return Err(format!("{s:?}: version cannot contain '@'"));
        }
        if let Some(raw_ver) = spec.strip_suffix(NO_REVISION_SUFFIX) {
            if raw_ver.is_empty() {
                return Err(format!("{s:?}: missing version before '{NO_REVISION_SUFFIX}'"));
            }
            if !valid_version_text(raw_ver) {
                return Err(format!("{s:?}: invalid version {raw_ver:?} before '{NO_REVISION_SUFFIX}'"));
            }
            return Ok(ArtifactRef { id, selector: RefSelector::NoRevision(raw_ver.to_owned()) });
        }
        if let Some((raw_ver, raw_date)) = spec.rsplit_once(REVISION_INFIX) {
            if raw_ver.is_empty() {
                return Err(format!("{s:?}: missing version before '{REVISION_INFIX}'"));
            }
            if !valid_version_text(raw_ver) {
                return Err(format!("{s:?}: invalid version {raw_ver:?} before '{REVISION_INFIX}'"));
            }
            let date: RevisionDate = raw_date.parse().map_err(|e| format!("{s:?}: {e}"))?;
            return Ok(ArtifactRef { id, selector: RefSelector::Revision { version: raw_ver.to_owned(), date } });
        }
        if !valid_version_text(spec) {
            return Err(format!("{s:?}: invalid version {spec:?}"));
        }
        Ok(ArtifactRef { id, selector: RefSelector::VersionLatest(spec.to_owned()) })
    }
}

impl Index {
    /// Resolves a parsed [`ArtifactRef`] to its materialized [`Artifact`] view:
    /// - `<id>` and `<id>@<version>` resolve to the latest revision of that
    ///   artifact (or the original release when no revisions exist);
    /// - `<id>@<version>-revision-<date>` resolves to that exact revision;
    /// - `<id>@<version>-no-revision` resolves strictly to the original
    ///   unrevised release.
    ///
    /// Returns [`ZooError::Refused`] for a refused artifact under any
    /// reference form, and [`ZooError::NotFound`] when the artifact id,
    /// version, or revision date is absent.
    pub fn resolve_ref(&self, reference: &ArtifactRef) -> Result<&Artifact, ZooError> {
        if let Some(r) = self.refused.iter().find(|r| r.id == reference.id) {
            return Err(ZooError::Refused { id: r.id.clone(), licences: r.licences.clone() });
        }
        let Some(pos) = self.artifacts.iter().position(|a| a.id == reference.id) else {
            return Err(ZooError::NotFound(reference.to_string()));
        };
        if let Some(want_ver) = reference.version_str()
            && self.artifacts[pos].version != want_ver
        {
            return Err(ZooError::NotFound(reference.to_string()));
        }
        match &reference.selector {
            RefSelector::Latest | RefSelector::VersionLatest(_) => Ok(&self.latest[pos]),
            RefSelector::NoRevision(_) => self
                .snapshots
                .iter()
                .find(|s| s.id == reference.id && s.active_revision().is_none())
                .ok_or_else(|| ZooError::NotFound(reference.to_string())),
            RefSelector::Revision { date, .. } => self
                .snapshots
                .iter()
                .find(|s| s.id == reference.id && s.active_revision().is_some_and(|r| r.date == *date))
                .ok_or_else(|| ZooError::NotFound(reference.to_string())),
        }
    }

    /// Parses and resolves `reference` (`<id>`, `<id>@<version>`,
    /// `<id>@<version>-revision-<date>`, or `<id>@<version>-no-revision`).
    /// Malformed syntax returns [`ZooError::InvalidReference`].
    pub fn resolve(&self, reference: &str) -> Result<&Artifact, ZooError> {
        let parsed: ArtifactRef = reference.parse().map_err(ZooError::InvalidReference)?;
        self.resolve_ref(&parsed)
    }

    /// Resolves `id` (either a bare artifact id `<id>` or an `@`-qualified
    /// reference `<id>@<version>`, `<id>@<version>-revision-<date>`,
    /// `<id>@<version>-no-revision`). A refused artifact returns
    /// [`ZooError::Refused`]; an unknown artifact, version, or revision
    /// returns [`ZooError::NotFound`]; a malformed `@` reference returns
    /// [`ZooError::InvalidReference`].
    pub fn get(&self, id: &str) -> Result<&Artifact, ZooError> {
        if id.contains('@') {
            return self.resolve(id);
        }
        let Ok(parsed) = id.parse::<ArtifactRef>() else {
            return Err(ZooError::NotFound(id.to_owned()));
        };
        self.resolve_ref(&parsed)
    }
}
