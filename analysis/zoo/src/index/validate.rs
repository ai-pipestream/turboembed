//! Per-artifact schema validation when loading an [`Index`](super::Index).

use std::collections::BTreeSet;

use super::model_type;
use super::origin::{origin_is_a_location, under_origin};
use super::{Artifact, Format};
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
    check_origin(a, computed)?;
    check_files(a, computed)?;
    check_metadata_strings(a)?;
    Ok(computed)
}

fn check_origin(a: &Artifact, computed: LicenceClass) -> Result<(), ZooError> {
    match (&a.origin, computed == LicenceClass::LocalOnly) {
        (None, true) => {
            Err(ZooError::Index(format!("{}: {computed} needs origin, its publisher's own location", a.id)))
        }
        (Some(_), false) => Err(ZooError::Index(format!("{}: origin is only for {}", a.id, LicenceClass::LocalOnly))),
        (Some(origin), true) => {
            if !origin_is_a_location(origin) {
                return Err(ZooError::Index(format!(
                    "{}: origin {origin} is not a location: it is a whole host, or it has user \
                     information, a query or fragment, or a path form the zoo refuses (a `.` or `..` \
                     segment, a backslash, a `;`, or a malformed or refused percent-encoding)",
                    a.id
                )));
            }
            if let Some(f) = a.files.iter().find(|f| !under_origin(origin, &f.url)) {
                return Err(ZooError::Index(format!(
                    "{}: {} is fetched from {}, which is not under its origin {origin}",
                    a.id, f.path, f.url
                )));
            }
            Ok(())
        }
        (None, false) => Ok(()),
    }
}

fn check_files(a: &Artifact, computed: LicenceClass) -> Result<(), ZooError> {
    let mut paths = BTreeSet::new();
    for f in &a.files {
        f.check_also(computed).map_err(|e| ZooError::Index(format!("{}: {e}", a.id)))?;
        let p = f.path.as_str();
        if p.split('/').any(|part| part.ends_with(".partial") || part.contains(".partial.")) {
            return Err(ZooError::Index(format!(
                "{}: {} uses a .partial name, which the cache reserves for temporary files",
                a.id, f.path
            )));
        }
        if !paths.insert(p) {
            return Err(ZooError::Index(format!("{}: {} listed twice", a.id, f.path)));
        }
    }
    for &p in &paths {
        for (i, _) in p.match_indices('/') {
            let dir = &p[..i];
            if paths.contains(dir) {
                return Err(ZooError::Index(format!("{}: {dir} is both a file and a directory of {p}", a.id)));
            }
        }
    }
    Ok(())
}

fn check_metadata_strings(a: &Artifact) -> Result<(), ZooError> {
    if a.version.is_empty() || a.version.chars().any(char::is_control) {
        return Err(ZooError::Index(format!(
            "{}: version {:?} is empty or holds a control character",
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
