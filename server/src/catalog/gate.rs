//! Bundle and package licence checks: a bundle or GLiREL package whose
//! licence needs acceptance (docs/zoo.md, licence classes) loads only for
//! a user who accepted it in the catalog's acceptance file, the one the
//! turbo-zoo command, the turbo-bundle tool and RecordLicenceAcceptance keep.
//! A bundle's licences are the model's (`model.license`) and the one each
//! head was trained under (`head_provenance[].spdx`): a head trained on
//! share-alike data over a permissive encoder is share-alike, whatever
//! the encoder's licence (#4478).

use std::path::Path;

use turbo::deberta::package::{CORE_BUNDLE_SUBDIR, ENCODER_SUBDIR};
use turbo::manifest::{LicenseClass, Manifest};
use turbo_zoo::{Licence, LicenceClass, Policy, Requirement, Shown, UserId};

use super::Catalog;
use crate::api::{Failure, TURBO_E_BUNDLE_INVALID, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};

const MAX_METADATA_BYTES: usize = 65_536;

fn check_licence(
    catalog: Option<&Catalog>,
    bundle: &str,
    licence: Licence,
    user: &str,
    field: u32,
    accept_terms: bool,
) -> Result<(), Failure> {
    let class = licence.class();
    if class == LicenceClass::Refused {
        return Err(Failure::new(
            TURBO_E_INVALID_STATE,
            0,
            format!("{bundle}: {licence} is {class} and cannot be served"),
        ));
    }
    if !class.needs_acceptance(Policy::default()) {
        return Ok(());
    }
    let terms = Requirement::of(licence).map_or_else(|| "its host's terms".to_owned(), |r| r.text);
    let Some(catalog) = catalog else {
        return Err(Failure::new(
            TURBO_E_INVALID_STATE,
            0,
            format!("{bundle}: {licence} is {class}; start the server with --catalog-dir and accept {terms}"),
        ));
    };
    if user.is_empty() {
        let how = if field == 0 { "pass --catalog-user naming" } else { "name" };
        return Err(Failure::new(
            TURBO_E_INVALID_STATE,
            field,
            format!("{bundle}: {licence} is {class}; {how} the user who accepted {terms}"),
        ));
    }
    let who: UserId = user.parse().map_err(|e: String| Failure::new(TURBO_E_INVALID_ARGUMENT, field, e))?;
    let acceptances = catalog.acceptances().map_err(|e| Failure::new(TURBO_E_INVALID_STATE, 0, e.to_string()))?;
    let req = Requirement::of(licence);
    let accepted = match &req {
        Some(r) => acceptances.has(&who, r),
        // Restricted terms are each host's own and the manifest names no
        // host, so any of the user's acceptances under the licence counts.
        None => acceptances.of_user(&who).any(|a| a.license == licence),
    };
    if accepted {
        return Ok(());
    }
    if accept_terms {
        match req {
            Some(r) => {
                super::accept::record(catalog, &who, &r, &Shown::default())
                    .map_err(|s| Failure::new(TURBO_E_INVALID_STATE, 0, s.message().to_owned()))?;
                eprintln!("turbo-kserve: {who} accepts {r} for {bundle}, recorded in the catalog's acceptance file");
            }
            // Terms with no address to record (docs/kserve.md) are admitted
            // by `--accept-terms` on this start only, as a model named by
            // id with such a notice is: nothing is written, so the next
            // start without the flag refuses again.
            None => eprintln!(
                "turbo-kserve: {who} admits {bundle} under {licence} for this start only: \
                 {terms} has no address to record"
            ),
        }
        return Ok(());
    }
    Err(Failure::new(
        TURBO_E_INVALID_STATE,
        0,
        format!("{bundle}: {licence} is {class}, and {who} has not accepted it: read {terms}, then accept it"),
    ))
}

fn needs_acceptance(class: LicenceClass) -> bool {
    class.needs_acceptance(Policy::default())
}

/// The zoo's class for the class a manifest records.
fn recorded(class: LicenseClass) -> LicenceClass {
    match class {
        LicenseClass::Permissive => LicenceClass::Permissive,
        LicenseClass::Lgpl => LicenceClass::Lgpl,
        LicenseClass::ShareAlike => LicenceClass::ShareAlike,
        LicenseClass::Gpl => LicenceClass::Gpl,
        LicenseClass::LocalOnly => LicenceClass::LocalOnly,
    }
}

/// The licences `manifest`'s heads were trained under that need
/// acceptance, each once with the first head that names it. A head that
/// records a class needing acceptance while `head_provenance` names no
/// such licence for it has no terms a user could have accepted, so it is
/// refused by name.
fn head_terms<'a>(bundle: &str, manifest: &'a Manifest) -> Result<Vec<(Licence, &'a str)>, Failure> {
    let known = |spdx: &str| spdx.parse::<Licence>().ok().filter(|l| needs_acceptance(l.class()));
    let mut found: Vec<(Licence, &'a str)> = Vec::new();
    for p in &manifest.head_provenance {
        if let Some(licence) = known(&p.spdx)
            && !found.iter().any(|(l, _)| *l == licence)
        {
            found.push((licence, p.head.as_str()));
        }
    }
    for head in &manifest.heads {
        let Some(class) = head.license_class.map(recorded).filter(|c| needs_acceptance(*c)) else { continue };
        if !manifest.head_provenance.iter().any(|p| p.head == head.name && known(&p.spdx).is_some()) {
            return Err(Failure::new(
                TURBO_E_INVALID_STATE,
                0,
                format!(
                    "{bundle}: head {:?} is {class}, and head_provenance names no licence for it that a user \
                     could accept: assemble the bundle from the head's training receipt",
                    head.name
                ),
            ));
        }
    }
    Ok(found)
}

/// Refuse loading the bundle at `bundle` for `user` when its manifest
/// names a licence the zoo fetches only after acceptance, for the model
/// or for what a head was trained on, and `user` has not accepted it
/// (recording missing acceptable terms when `accept_terms` is true at
/// startup). A bundle whose manifest cannot be read, or a licence the zoo
/// does not know, is left to the loader, which refuses or loads it as
/// before. `field` is the request's user field (`0` at startup).
pub(crate) fn check_load(
    catalog: &Catalog,
    bundle: &str,
    user: &str,
    field: u32,
    accept_terms: bool,
) -> Result<(), Failure> {
    let Ok(bytes) = std::fs::read(Path::new(bundle).join("manifest.json")) else { return Ok(()) };
    let Ok(manifest) = Manifest::parse(&bytes) else { return Ok(()) };
    let model = manifest.model.license.parse::<Licence>().ok();
    if let Some(licence) = model {
        check_licence(Some(catalog), bundle, licence, user, field, accept_terms)?;
    }
    for (licence, head) in head_terms(bundle, &manifest)? {
        if model != Some(licence) {
            let part = format!("{bundle} (training data of head {head:?})");
            check_licence(Some(catalog), &part, licence, user, field, accept_terms)?;
        }
    }
    Ok(())
}

fn read_json_string(path: &Path, target: &str) -> Result<Option<String>, Failure> {
    let bytes =
        std::fs::read(path).map_err(|e| Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {e}", path.display())))?;
    if bytes.len() > MAX_METADATA_BYTES {
        return Err(Failure::new(
            TURBO_E_BUNDLE_INVALID,
            0,
            format!("{}: metadata exceeds {MAX_METADATA_BYTES} bytes", path.display()),
        ));
    }
    let mut reader = crate::edge::json::Reader::new(&bytes)
        .map_err(|e| Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {}", path.display(), e.0)))?;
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
        .map_err(|e| Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {}", path.display(), e.0)))?;
    Ok(found)
}

fn parse_package_licence(path: &Path, key: &str, raw: &str) -> Result<Licence, Failure> {
    raw.parse::<Licence>()
        .map_err(|e| Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{} ({key}): {e}", path.display())))
}

/// Refuse loading the GLiREL package at `bundle` unless every declared
/// licence in `glirel.json`, `encoder/deberta.json` and
/// `encoder-bundle/manifest.json` is either permissive, accepted by `user`
/// in `catalog`, or recorded under `user` when `accept_terms` is true at
/// startup. Unlike standard bundles, an accept-first GLiREL package
/// (`CC-BY-NC-SA-4.0`) refuses to load when no catalog is configured, and
/// a refused-class licence is never recorded or served.
pub(crate) fn check_glirel(
    catalog: Option<&Catalog>,
    bundle: &str,
    user: &str,
    field: u32,
    accept_terms: bool,
) -> Result<(), Failure> {
    let root = Path::new(bundle);
    let glirel_json = root.join("glirel.json");
    let raw = read_json_string(&glirel_json, "license")?
        .ok_or_else(|| Failure::new(TURBO_E_BUNDLE_INVALID, 0, "glirel.json: no license"))?;
    let mut licences = vec![parse_package_licence(&glirel_json, "license", &raw)?];

    let deberta_json = root.join(ENCODER_SUBDIR).join("deberta.json");
    if deberta_json.is_file()
        && let Some(enc_raw) = read_json_string(&deberta_json, "source_license")?
    {
        let enc_lic = parse_package_licence(&deberta_json, "source_license", &enc_raw)?;
        if !licences.contains(&enc_lic) {
            licences.push(enc_lic);
        }
    }

    let core_manifest = root.join(CORE_BUNDLE_SUBDIR).join("manifest.json");
    if core_manifest.is_file() {
        let bytes = std::fs::read(&core_manifest)
            .map_err(|e| Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {e}", core_manifest.display())))?;
        let manifest = Manifest::parse(&bytes).map_err(|e| {
            Failure::new(TURBO_E_BUNDLE_INVALID, 0, format!("{}: {}", core_manifest.display(), e.message))
        })?;
        let core_lic = parse_package_licence(&core_manifest, "model.license", &manifest.model.license)?;
        if !licences.contains(&core_lic) {
            licences.push(core_lic);
        }
    }

    if let Some(refused) = licences.iter().find(|l| l.class() == LicenceClass::Refused) {
        return check_licence(catalog, bundle, *refused, user, field, false);
    }
    for licence in licences {
        check_licence(catalog, bundle, licence, user, field, accept_terms)?;
    }
    Ok(())
}

/// Checks `LoadBundle`'s licence gate across both GLiREL packages and
/// standard manifest-backed bundles (never auto-accepting via `--accept-terms`).
pub(crate) fn check_bundle_load(
    catalog: Option<&Catalog>,
    bundle: &str,
    user: &str,
    field: u32,
) -> Result<(), Failure> {
    if Path::new(bundle).join("glirel.json").is_file() {
        return check_glirel(catalog, bundle, user, field, false);
    }
    if let Some(catalog) = catalog {
        return check_load(catalog, bundle, user, field, false);
    }
    Ok(())
}
