//! LoadBundle's licence check: a bundle with a part whose licence needs
//! acceptance (docs/zoo.md, licence classes) loads only for a user who
//! accepted it in the catalog's acceptance file, the one the turbo-zoo
//! command, the turbo-bundle tool and RecordLicenceAcceptance keep. The
//! parts are the model (`model.license`) and what each head was trained
//! on (`head_provenance[].spdx`): a head trained on share-alike data over
//! a permissive encoder is share-alike, whatever the encoder's licence.

use std::path::Path;

use turbo::manifest::{LicenseClass, Manifest};
use turbo_zoo::{Acceptances, Licence, LicenceClass, Policy, Requirement, UserId};

use super::Catalog;
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_STATE};

/// A licence of the bundle that needs acceptance, and the part it covers:
/// `None` for the model, or the head trained under it.
struct Term<'a> {
    licence: Licence,
    head: Option<&'a str>,
}

impl Term<'_> {
    fn named(&self) -> String {
        match self.head {
            None => self.licence.to_string(),
            Some(head) => format!("{} (training data of head {head:?})", self.licence),
        }
    }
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

/// Every licence of `manifest` that needs acceptance, each once, the
/// model's first. A head that records a class needing acceptance and
/// names no such licence in `head_provenance` has no terms a user could
/// have accepted, so it is refused by name.
fn terms<'a>(bundle: &str, manifest: &'a Manifest) -> Result<Vec<Term<'a>>, Failure> {
    let mut found: Vec<Term<'a>> = Vec::new();
    let mut add = |licence: Licence, head: Option<&'a str>| {
        if needs_acceptance(licence.class()) && !found.iter().any(|t| t.licence == licence) {
            found.push(Term { licence, head });
        }
    };
    if let Ok(licence) = manifest.model.license.parse::<Licence>() {
        add(licence, None);
    }
    for p in &manifest.head_provenance {
        if let Ok(licence) = p.spdx.parse::<Licence>() {
            add(licence, Some(p.head.as_str()));
        }
    }
    for head in &manifest.heads {
        let Some(class) = head.license_class.map(recorded).filter(|c| needs_acceptance(*c)) else { continue };
        let named = manifest
            .head_provenance
            .iter()
            .filter(|p| p.head == head.name)
            .any(|p| p.spdx.parse::<Licence>().is_ok_and(|l| needs_acceptance(l.class())));
        if !named {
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

fn accepted(acceptances: &Acceptances, who: &UserId, licence: Licence) -> bool {
    match Requirement::of(licence) {
        Some(r) => acceptances.has(who, &r),
        // Restricted terms are each host's own and the manifest names no
        // host, so any of the user's acceptances under the licence counts.
        None => acceptances.of_user(who).any(|a| a.license == licence),
    }
}

/// Refuse loading the bundle at `bundle` for `user` when its manifest
/// names a licence the zoo fetches only after acceptance, for the model
/// or for what a head was trained on, and `user` has not accepted it. A
/// bundle whose manifest cannot be read, or a licence the zoo does not
/// know, is left to the loader, which refuses or loads it as before.
/// `field` is the request's user field.
pub(crate) fn check_load(catalog: &Catalog, bundle: &str, user: &str, field: u32) -> Result<(), Failure> {
    let Ok(bytes) = std::fs::read(Path::new(bundle).join("manifest.json")) else { return Ok(()) };
    let Ok(manifest) = Manifest::parse(&bytes) else { return Ok(()) };
    let terms = terms(bundle, &manifest)?;
    let Some(first) = terms.first() else { return Ok(()) };
    let text = |l: Licence| Requirement::of(l).map_or_else(|| "its host's terms".to_owned(), |r| r.text);
    if user.is_empty() {
        return Err(Failure::new(
            TURBO_E_INVALID_STATE,
            field,
            format!(
                "{bundle}: {} is {}; name the user who accepted {}",
                first.named(),
                first.licence.class(),
                text(first.licence)
            ),
        ));
    }
    let who: UserId = user.parse().map_err(|e: String| Failure::new(TURBO_E_INVALID_ARGUMENT, field, e))?;
    let acceptances = catalog.acceptances().map_err(|e| Failure::new(TURBO_E_INVALID_STATE, 0, e.to_string()))?;
    match terms.iter().find(|t| !accepted(&acceptances, &who, t.licence)) {
        None => Ok(()),
        Some(t) => Err(Failure::new(
            TURBO_E_INVALID_STATE,
            0,
            format!(
                "{bundle}: {} is {}, and {who} has not accepted it: read {}, then accept it",
                t.named(),
                t.licence.class(),
                text(t.licence)
            ),
        )),
    }
}
