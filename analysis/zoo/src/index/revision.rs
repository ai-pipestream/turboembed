//! Immutable artifact revisions: ISO-8601 calendar dates, per-revision
//! reasons and file sets, and materialized active views.

use std::borrow::Cow;
use std::fmt;
use std::ops::Deref;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::reference::{ArtifactRef, RefSelector};
use super::{Artifact, Bundle, File};

/// Validated Gregorian calendar date in strict `YYYY-MM-DD` form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RevisionDate([u8; 10]);

impl RevisionDate {
    /// Returns the `YYYY-MM-DD` date string.
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).expect("RevisionDate holds validated ASCII YYYY-MM-DD bytes")
    }
}

impl fmt::Display for RevisionDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RevisionDate {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("{s:?} is not a YYYY-MM-DD calendar date");
        let b = s.as_bytes();
        let Ok(arr): Result<[u8; 10], _> = b.try_into() else {
            return Err(bad());
        };
        if arr[4] != b'-' || arr[7] != b'-' {
            return Err(bad());
        }
        let digits = |slice: &[u8]| -> Option<u16> {
            let mut acc = 0u16;
            for &ch in slice {
                if !ch.is_ascii_digit() {
                    return None;
                }
                acc = acc * 10 + u16::from(ch - b'0');
            }
            Some(acc)
        };
        let Some(year) = digits(&arr[0..4]).filter(|&y| y >= 1) else {
            return Err(bad());
        };
        let Some(month) = digits(&arr[5..7]).filter(|&m| (1..=12).contains(&m)) else {
            return Err(bad());
        };
        let max_day = days_in_month(year, month as u8);
        let Some(_day) = digits(&arr[8..10]).filter(|&d| (1..=u16::from(max_day)).contains(&d)) else {
            return Err(bad());
        };
        Ok(RevisionDate(arr))
    }
}

const fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400);
            if leap { 29 } else { 28 }
        }
        _ => 0,
    }
}

impl Serialize for RevisionDate {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for RevisionDate {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
    }
}

/// Active revision date and reason on a resolved [`Artifact`] view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevisionNote {
    pub date: RevisionDate,
    pub reason: String,
}

/// One published revision of an [`Artifact`] at the same `id` and `version`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Revision {
    /// Calendar date (`YYYY-MM-DD`) addressed by `<id>@<version>-revision-<date>`.
    pub date: RevisionDate,
    /// Plain-text explanation of why this revision was published.
    pub reason: String,
    /// Updated manifest summary for a re-sealed `TYPE_ENCODER_BUNDLE`;
    /// inherits the artifact's base `bundle` when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<Bundle>,
    /// Immutable files of this revision.
    pub files: Vec<File>,
}

/// Chronological list of [`Revision`] entries on an [`Artifact`], serialized
/// as a JSON array in `zoo.json` and omitted when empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Revisions {
    entries: Vec<Revision>,
    active: Option<RevisionNote>,
}

impl Revisions {
    /// Creates a revision list from chronological `entries` with no active
    /// resolved revision cursor.
    pub fn new(entries: Vec<Revision>) -> Self {
        Revisions { entries, active: None }
    }

    /// Whether no revisions are recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// All published revisions in chronological order.
    pub fn as_slice(&self) -> &[Revision] {
        &self.entries
    }

    /// Active revision when this [`Artifact`] is a resolved revision view;
    /// `None` on an unrevised artifact or an explicit `-no-revision` view.
    pub fn active(&self) -> Option<&RevisionNote> {
        self.active.as_ref()
    }

    /// Appends a new revision to the list.
    pub fn push(&mut self, revision: Revision) {
        self.entries.push(revision);
    }

    pub(super) fn with_active(&self, active: Option<RevisionNote>) -> Self {
        Revisions { entries: self.entries.clone(), active }
    }

    /// Reconstructs a single active revision view from a lockfile entry.
    pub(crate) fn active_only(date: RevisionDate, reason: String, bundle: Option<Bundle>, files: Vec<File>) -> Self {
        Revisions {
            entries: vec![Revision { date, reason: reason.clone(), bundle, files }],
            active: Some(RevisionNote { date, reason }),
        }
    }
}

impl Deref for Revisions {
    type Target = [Revision];

    fn deref(&self) -> &[Revision] {
        &self.entries
    }
}

impl From<Vec<Revision>> for Revisions {
    fn from(entries: Vec<Revision>) -> Self {
        Revisions::new(entries)
    }
}

impl<'a> IntoIterator for &'a Revisions {
    type Item = &'a Revision;
    type IntoIter = std::slice::Iter<'a, Revision>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl IntoIterator for Revisions {
    type Item = Revision;
    type IntoIter = std::vec::IntoIter<Revision>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl Serialize for Revisions {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.entries.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Revisions {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Vec::<Revision>::deserialize(d).map(Revisions::new)
    }
}

impl Artifact {
    /// Active revision when this [`Artifact`] was resolved to a revision
    /// (`<id>`, `<id>@<version>`, or `<id>@<version>-revision-<date>` on a
    /// revised entry); `None` for an unrevised entry or `-no-revision`.
    pub fn active_revision(&self) -> Option<&RevisionNote> {
        self.revisions.active()
    }

    /// Directory name under `<cache>` where this resolved [`Artifact`]'s
    /// verified files live: `<id>` for the original release, and
    /// `<id>@revision-<date>` for a revision so original and revised files
    /// never overwrite each other in cache.
    pub fn cache_dir_name(&self) -> Cow<'_, str> {
        match self.active_revision() {
            Some(rev) => Cow::Owned(format!("{}@revision-{}", self.id, rev.date)),
            None => Cow::Borrowed(self.id.as_str()),
        }
    }

    /// Effective version label for listings: `<version>` when unrevised,
    /// `<version>-revision-<date>` on an active revision, and
    /// `<version>-no-revision` on the original release of a revised entry.
    pub fn display_version(&self) -> Cow<'_, str> {
        if self.revisions.is_empty() {
            Cow::Borrowed(&self.version)
        } else if let Some(rev) = self.active_revision() {
            Cow::Owned(format!("{}-revision-{}", self.version, rev.date))
        } else {
            Cow::Owned(format!("{}-no-revision", self.version))
        }
    }

    /// Reference that resolves back to this exact [`Artifact`] view: bare
    /// `<id>` when unrevised, `<id>@<version>-no-revision` for the original
    /// of a revised entry, and `<id>@<version>-revision-<date>` for an
    /// active revision.
    pub fn reference(&self) -> ArtifactRef {
        if self.revisions.is_empty() {
            ArtifactRef { id: self.id.clone(), selector: RefSelector::Latest }
        } else {
            self.pinned_ref()
        }
    }

    /// Immutable lock reference that always pins this exact release even if
    /// later revisions are published: `<id>@<version>-revision-<date>` for a
    /// revision, or `<id>@<version>-no-revision` for the original release.
    pub fn pinned_ref(&self) -> ArtifactRef {
        match self.active_revision() {
            Some(rev) => ArtifactRef {
                id: self.id.clone(),
                selector: RefSelector::Revision { version: self.version.clone(), date: rev.date },
            },
            None => ArtifactRef { id: self.id.clone(), selector: RefSelector::NoRevision(self.version.clone()) },
        }
    }
}

/// Builds the latest-revision view and all release snapshots (original
/// followed by each chronological revision) for a validated [`Artifact`].
pub(super) fn materialize(a: &Artifact) -> (Artifact, Vec<Artifact>) {
    let original = Artifact { revisions: a.revisions.with_active(None), ..a.clone() };
    if a.revisions.is_empty() {
        return (original.clone(), vec![original]);
    }
    let mut snapshots = Vec::with_capacity(1 + a.revisions.len());
    snapshots.push(original);
    for rev in &a.revisions {
        let note = RevisionNote { date: rev.date, reason: rev.reason.clone() };
        let snap = Artifact {
            bundle: rev.bundle.clone().or_else(|| a.bundle.clone()),
            files: rev.files.clone(),
            revisions: a.revisions.with_active(Some(note)),
            ..a.clone()
        };
        snapshots.push(snap);
    }
    let latest = snapshots.last().expect("revisions is non-empty").clone();
    (latest, snapshots)
}
