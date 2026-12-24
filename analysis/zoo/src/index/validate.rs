//! Per-artifact schema validation when loading an [`Index`](super::Index).

use std::collections::BTreeSet;

use super::model_type;
use super::origin::{origin_is_a_location, under_origin};
use super::reference::valid_version_text;
use super::revision::RevisionDate;
use super::{Artifact, File, Format, Url};
use crate::error::ZooError;
use crate::licence::LicenceClass;

fn plain_text(s: &str) -> bool {
    !s.is_empty() && s.trim() == s && !s.chars().any(char::is_control)
}

/// Validates every invariant of a single parsed [`Artifact`] before it is
/// admitted to an [`Index`](super::Index) or recorded as refused.
pub(super) fn check_artifact(a: &Artifact, ids: &mut BTreeSet<super::ArtifactId>) -> Result<LicenceClass, ZooError> {
    if a.format == Format::OpennlpModel {
        return Err(ZooError::Index(format!(
            "{}: FORMAT_OPENNLP_MODEL is retired; use a supported neural model or head",
            a.id
        )));
    }
    if !ids.insert(a.id.clone()) {
        return Err(ZooError::Index(format!("{}: listed twice", a.id)));
    }
    let computed = a.computed_class();
    if a.class != computed {
        return Err(ZooError::Index(format!("{}: class is {}, its licences give {computed}", a.id, a.class)));
    }
    if a.files.is_empty() {
        return Err(ZooError::Index(format!("{}: no files", a.id)));
    }
    model_type::check(a).map_err(|e| ZooError::Index(format!("{}: {e}", a.id)))?;
    check_origin(&a.id, a.origin.as_ref(), &a.files, computed)?;
    check_files(&a.id.to_string(), &a.files, computed)?;
    check_metadata_strings(a)?;
    check_revisions(a, computed)?;
    Ok(computed)
}

fn check_origin(
    id: &super::ArtifactId,
    origin: Option<&Url>,
    files: &[File],
    computed: LicenceClass,
) -> Result<(), ZooError> {
    match (origin, computed == LicenceClass::LocalOnly) {
        (None, true) => Err(ZooError::Index(format!("{id}: {computed} needs origin, its publisher's own location"))),
        (Some(_), false) => Err(ZooError::Index(format!("{id}: origin is only for {}", LicenceClass::LocalOnly))),
        (Some(origin), true) => {
            if !origin_is_a_location(origin) {
                return Err(ZooError::Index(format!(
                    "{id}: origin {origin} is not a location: it is a whole host, or it has user \
                     information, a query or fragment, or a path form the zoo refuses (a `.` or `..` \
                     segment, a backslash, a `;`, or a malformed or refused percent-encoding)"
                )));
            }
            if let Some(f) = files.iter().find(|f| !under_origin(origin, &f.url)) {
                return Err(ZooError::Index(format!(
                    "{id}: {} is fetched from {}, which is not under its origin {origin}",
                    f.path, f.url
                )));
            }
            Ok(())
        }
        (None, false) => Ok(()),
    }
}

fn check_files(label: &str, files: &[File], computed: LicenceClass) -> Result<(), ZooError> {
    let mut paths = BTreeSet::new();
    for f in files {
        f.check_also(computed).map_err(|e| ZooError::Index(format!("{label}: {e}")))?;
        let p = f.path.as_str();
        if p.split('/').any(|part| part.ends_with(".partial") || part.contains(".partial.")) {
            return Err(ZooError::Index(format!(
                "{label}: {} uses a .partial name, which the cache reserves for temporary files",
                f.path
            )));
        }
        if !paths.insert(p) {
            return Err(ZooError::Index(format!("{label}: {} listed twice", f.path)));
        }
    }
    for &p in &paths {
        for (i, _) in p.match_indices('/') {
            let dir = &p[..i];
            if paths.contains(dir) {
                return Err(ZooError::Index(format!("{label}: {dir} is both a file and a directory of {p}")));
            }
        }
    }
    Ok(())
}

fn check_revisions(a: &Artifact, computed: LicenceClass) -> Result<(), ZooError> {
    let mut prev_date: Option<RevisionDate> = None;
    for rev in &a.revisions {
        let label = format!("{}: revision {}", a.id, rev.date);
        if let Some(prev) = prev_date {
            if rev.date == prev {
                return Err(ZooError::Index(format!("{label} listed twice")));
            }
            if rev.date < prev {
                return Err(ZooError::Index(format!("{label} must follow {prev} in ascending date order")));
            }
        }
        prev_date = Some(rev.date);
        if !plain_text(&rev.reason) {
            return Err(ZooError::Index(format!(
                "{label} reason {:?} is empty, padded or holds a control character",
                rev.reason
            )));
        }
        if rev.files.is_empty() {
            return Err(ZooError::Index(format!("{label}: no files")));
        }
        model_type::check_revision(a, rev).map_err(|e| ZooError::Index(format!("{label}: {e}")))?;
        if let Some(origin) = &a.origin
            && let Some(f) = rev.files.iter().find(|f| !under_origin(origin, &f.url))
        {
            return Err(ZooError::Index(format!(
                "{label}: {} is fetched from {}, which is not under its origin {origin}",
                f.path, f.url
            )));
        }
        check_files(&label, &rev.files, computed)?;
    }
    Ok(())
}

fn check_metadata_strings(a: &Artifact) -> Result<(), ZooError> {
    if !valid_version_text(&a.version) {
        return Err(ZooError::Index(format!(
            "{}: version {:?} is empty, padded, holds '@' or a control character, or carries a revision suffix",
            a.id, a.version
        )));
    }
    if let Some(title) = &a.title
        && !plain_text(title)
    {
        return Err(ZooError::Index(format!(
            "{}: title {title:?} is empty, padded or holds a control character",
            a.id
        )));
    }
    if let Some(desc) = &a.description
        && !plain_text(desc)
    {
        return Err(ZooError::Index(format!(
            "{}: description {desc:?} is empty, padded or holds a control character",
            a.id
        )));
    }
    for t in &a.trained_on {
        if t.name.is_empty() || t.name.chars().any(char::is_control) {
            return Err(ZooError::Index(format!(
                "{}: training data name {:?} is empty or holds a control character",
                a.id, t.name
            )));
        }
    }
    if a.attribution.as_ref().is_some_and(|s| s.trim().is_empty() || s.chars().any(char::is_control)) {
        return Err(ZooError::Index(format!("{}: attribution is empty or holds a control character", a.id)));
    }
    if a.attribution.is_none() && a.requires_attribution() {
        return Err(ZooError::Index(format!("{}: requires attribution under its licence", a.id)));
    }
    Ok(())
}
