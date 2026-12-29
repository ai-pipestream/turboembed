//! Immutability verification between a published index and an updated index:
//! published files and revisions never change in place.

use super::{Artifact, Bundle, File, Index};
use crate::error::ZooError;

impl Index {
    /// Verifies that `candidate` does not mutate any published artifact's
    /// original files or existing revisions in place relative to `self`.
    ///
    /// Adding new artifacts or appending chronological revisions with new
    /// `YYYY-MM-DD` dates and reasons is permitted; changing a published
    /// file's `sha256`, `sha512`, `size`, `download` metadata, file set,
    /// `version`, or `bundle` in place, or removing/backdating an existing
    /// revision, is refused with [`ZooError::Index`].
    pub fn check_immutable_update(&self, candidate: &Index) -> Result<(), ZooError> {
        check_immutable_entries(&self.artifacts, &candidate.artifacts)
    }

    /// Parses both `published` and `candidate` index JSON bytes (including
    /// refused entries via [`Index::written`]) and verifies that `candidate`
    /// makes no in-place change to any published file or revision.
    pub fn check_immutable_bytes(published: &[u8], candidate: &[u8]) -> Result<(), ZooError> {
        let prev = Index::written(published)?;
        let next = Index::written(candidate)?;
        check_immutable_entries(&prev, &next)
    }
}

pub(crate) fn check_immutable_entries(published: &[Artifact], candidate: &[Artifact]) -> Result<(), ZooError> {
    for prev in published {
        let Some(next) = candidate.iter().find(|a| a.id == prev.id) else {
            continue;
        };
        if next.version != prev.version {
            return Err(ZooError::Index(format!(
                "{}: published version {:?} cannot be changed in place to {:?}; \
                 publish a new artifact id or add a revision under {:?}",
                prev.id, prev.version, next.version, prev.version
            )));
        }
        let orig_label = format!("{}@{}-no-revision", prev.id, prev.version);
        check_release_unchanged(&orig_label, prev.bundle.as_ref(), &prev.files, next.bundle.as_ref(), &next.files)?;

        for prev_rev in &prev.revisions {
            let rev_label = format!("{}@{}-revision-{}", prev.id, prev.version, prev_rev.date);
            let Some(next_rev) = next.revisions.iter().find(|r| r.date == prev_rev.date) else {
                return Err(ZooError::Index(format!("{rev_label}: cannot remove an already-published revision")));
            };
            check_release_unchanged(
                &rev_label,
                prev_rev.bundle.as_ref(),
                &prev_rev.files,
                next_rev.bundle.as_ref(),
                &next_rev.files,
            )?;
        }

        if let Some(last_published) = prev.revisions.last() {
            for next_rev in &next.revisions {
                let was_published = prev.revisions.iter().any(|r| r.date == next_rev.date);
                if !was_published && next_rev.date <= last_published.date {
                    return Err(ZooError::Index(format!(
                        "{}@{}: new revision {} must carry a date after the latest published revision {}",
                        prev.id, prev.version, next_rev.date, last_published.date
                    )));
                }
            }
        }
    }
    Ok(())
}

fn check_release_unchanged(
    label: &str,
    prev_bundle: Option<&Bundle>,
    prev_files: &[File],
    next_bundle: Option<&Bundle>,
    next_files: &[File],
) -> Result<(), ZooError> {
    if prev_bundle != next_bundle {
        return Err(ZooError::Index(format!(
            "{label}: published bundle metadata cannot change in place; publish a revision instead"
        )));
    }
    for pf in prev_files {
        let Some(nf) = next_files.iter().find(|f| f.path == pf.path) else {
            return Err(ZooError::Index(format!(
                "{label}/{}: published file cannot be removed in place; publish a revision instead",
                pf.path
            )));
        };
        if nf.sha256 != pf.sha256 {
            return Err(ZooError::Index(format!(
                "{label}/{}: published SHA-256 {} cannot change in place to {}; publish a revision instead",
                pf.path, pf.sha256, nf.sha256
            )));
        }
        if nf.sha512 != pf.sha512 {
            return Err(ZooError::Index(format!(
                "{label}/{}: published SHA-512 {} cannot change in place to {}; publish a revision instead",
                pf.path, pf.sha512, nf.sha512
            )));
        }
        if nf.size != pf.size {
            return Err(ZooError::Index(format!(
                "{label}/{}: published size {} cannot change in place to {}; publish a revision instead",
                pf.path, pf.size, nf.size
            )));
        }
        if nf.download != pf.download {
            return Err(ZooError::Index(format!(
                "{label}/{}: published download digest or compression cannot change in place; publish a revision instead",
                pf.path
            )));
        }
    }
    for nf in next_files {
        if !prev_files.iter().any(|pf| pf.path == nf.path) {
            return Err(ZooError::Index(format!(
                "{label}/{}: cannot add a file to an already-published release in place; publish a revision instead",
                nf.path
            )));
        }
    }
    Ok(())
}
