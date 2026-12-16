//! The licences a bundle or package names, each with the part it covers:
//! a manifest bundle's `model.license` and the licence of the data each
//! head was trained on (`head_provenance[].spdx`); a GLiNER, GLiNER2 or
//! GLiREL package's `glirel.json` `license`, its encoder's
//! `encoder/deberta.json` `source_license` and its core bundle's
//! `encoder-bundle/manifest.json` licences. A head whose recorded class
//! needs acceptance while no licence is named for it is refused here,
//! before anything is asked (#4478).

use std::path::Path;

use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SUBDIR};
use turbo::manifest::{LicenseClass, Manifest};
use turbo_zoo::{LicenceClass, Policy};

use super::need::{self, Need};
use crate::api::{Failure, TURBO_E_BUNDLE_INVALID, TURBO_E_INVALID_STATE};
use crate::state::PackageKind;

const MAX_METADATA_BYTES: usize = 65_536;

/// One licence as a bundle names it, and what it covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Named {
    /// The identifier as written: an SPDX or `LicenseRef-` one, or a
    /// string the zoo does not know.
    pub id: String,
    /// What the licence covers, as a refusal names it: the bundle's path,
    /// with the head whose training data it is.
    pub part: String,
}

/// The licences of the bundle or package at `bundle`, each identifier
/// once with the first part that names it. A manifest bundle whose
/// manifest cannot be read names none: the loader refuses it. A package
/// whose metadata cannot be read is `TURBO_E_BUNDLE_INVALID`, and one
/// that names no licence at all names `LicenseRef-NoLicence`. A head
/// that records a class needing acceptance with no licence named for it
/// is `TURBO_E_INVALID_STATE` ([`unnamed_heads`]).
pub(super) fn of(bundle: &str) -> Result<Vec<Named>, Failure> {
    let root = Path::new(bundle);
    let mut out = Vec::new();
    match PackageKind::at(root) {
        Some(kind) => package(root, bundle, kind, &mut out)?,
        None => {
            let Ok(bytes) = std::fs::read(root.join("manifest.json")) else { return Ok(out) };
            let Ok(manifest) = Manifest::parse(&bytes) else { return Ok(out) };
            manifest_licences(&manifest, bundle, &mut out)?;
        }
    }
    Ok(out)
}

fn push(out: &mut Vec<Named>, id: &str, part: String) {
    if !out.iter().any(|n| n.id == id) {
        out.push(Named { id: id.to_owned(), part });
    }
}

fn manifest_licences(manifest: &Manifest, bundle: &str, out: &mut Vec<Named>) -> Result<(), Failure> {
    unnamed_heads(manifest, bundle)?;
    push(out, &manifest.model.license, bundle.to_owned());
    for p in &manifest.head_provenance {
        push(out, &p.spdx, format!("{bundle} (training data of head {:?})", p.head));
    }
    Ok(())
}

/// Refuses a head whose `license_class` needs acceptance while
/// `head_provenance` names no licence for it that needs a yes: there are
/// no terms a person could have read and accepted, so no yes can admit
/// it, and it is refused by name (#4478).
fn unnamed_heads(manifest: &Manifest, bundle: &str) -> Result<(), Failure> {
    for head in &manifest.heads {
        let Some(class) = head.license_class.map(zoo_class).filter(|c| c.needs_acceptance(Policy::default())) else {
            continue;
        };
        if !manifest.head_provenance.iter().any(|p| p.head == head.name && need::of(&p.spdx) != Need::Nothing) {
            let message = format!(
                "{bundle}: head {:?} is {class}, and head_provenance names no licence for it that a person could \
                 accept: assemble the bundle from the head's training receipt",
                head.name
            );
            return Err(Failure::new(TURBO_E_INVALID_STATE, 0, message));
        }
    }
    Ok(())
}

/// The zoo's class for the class a manifest records.
fn zoo_class(class: LicenseClass) -> LicenceClass {
    match class {
        LicenseClass::Permissive => LicenceClass::Permissive,
        LicenseClass::Lgpl => LicenceClass::Lgpl,
        LicenseClass::ShareAlike => LicenceClass::ShareAlike,
        LicenseClass::Gpl => LicenceClass::Gpl,
        LicenseClass::LocalOnly => LicenceClass::LocalOnly,
    }
}

fn package(root: &Path, bundle: &str, kind: PackageKind, out: &mut Vec<Named>) -> Result<(), Failure> {
    if matches!(kind, PackageKind::Glirel) {
        let path = root.join("glirel.json");
        let raw = json_string(&path, "license")?.ok_or_else(|| invalid(&path, "no license"))?;
        push(out, &raw, bundle.to_owned());
    }
    let deberta = root.join(ENCODER_SUBDIR).join("deberta.json");
    if deberta.is_file()
        && let Some(raw) = json_string(&deberta, "source_license")?
    {
        push(out, &raw, bundle.to_owned());
    }
    let core = root.join(CORE_BUNDLE_SUBDIR).join("manifest.json");
    if core.is_file() {
        let bytes = std::fs::read(&core).map_err(|e| invalid(&core, &e.to_string()))?;
        let manifest = Manifest::parse(&bytes).map_err(|e| invalid(&core, &e.message))?;
        manifest_licences(&manifest, bundle, out)?;
    }
    if out.is_empty() {
        push(out, "LicenseRef-NoLicence", bundle.to_owned());
    }
    Ok(())
}

fn invalid(path: &Path, message: &str) -> Failure {
    Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {message}", path.display()))
}

/// The string at the top-level key `target` of the JSON object at `path`.
fn json_string(path: &Path, target: &str) -> Result<Option<String>, Failure> {
    let bytes = std::fs::read(path).map_err(|e| invalid(path, &e.to_string()))?;
    if bytes.len() > MAX_METADATA_BYTES {
        return Err(invalid(path, &format!("metadata exceeds {MAX_METADATA_BYTES} bytes")));
    }
    let mut reader = crate::edge::json::Reader::new(&bytes).map_err(|e| invalid(path, &e.0))?;
    let mut found = None;
    reader
        .object(|r, key| {
            if key == target {
                found = Some(r.string()?);
                Ok(())
            } else {
                r.skip(16)
            }
        })
        .and_then(|()| reader.end())
        .map_err(|e| invalid(path, &e.0))?;
    Ok(found)
}
