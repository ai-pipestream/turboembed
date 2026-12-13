//! A catalogue recipe sealed by the server itself: a static model, whose
//! reference the bundle tool computes in Rust with no container
//! (bundle/src/static_reference.rs). Any other recipe needs its reference
//! run in the reference container and is refused before anything is
//! fetched, naming the bundle tool's command.
//!
//! The bundle is kept under the zoo home at `bundles/<model>-<sha256>`,
//! where `<sha256>` is the recipe's SHA-256: the recipe pins the SHA-256
//! of every file it fetches, the weights among them, so another recipe or
//! other weights never share a directory. It is made in a directory of
//! its own beside it (`.partial.<pid>.<n>`), the upstream files fetched
//! there and checked against their pins, the bundle staged, referenced,
//! sealed and verified, and only then renamed into place whole. A start
//! that finds the directory verifies it with the bundle tool's own check
//! and fetches nothing.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use turbo_bundle::recipe::Recipe;
use turbo_zoo::{LicenceClass, Policy, Requirement, Sha256, Url};

use super::ById;

/// The directory under the zoo home that holds the sealed recipes.
pub const BUNDLES: &str = "bundles";

/// The bundle directory of the catalogue model `id`, whose recipe is
/// `json`: the licence check, then the sealed bundle, sealed now when the
/// cache has none.
pub(super) fn serve(by: &ById<'_>, id: &str, json: &str) -> Result<PathBuf, String> {
    let r = Recipe::parse(id, json.as_bytes())?;
    sealable(id, &r)?;
    let (needed, unrecorded) = terms(&r)?;
    by.admit(id, &needed, unrecorded.as_deref())?;
    let root = by.catalog.home.join(BUNDLES);
    let dir = root.join(key(id, json));
    if fs::symlink_metadata(dir.join("manifest.json")).is_ok() {
        turbo_bundle::seal::verify(&dir).map_err(|e| {
            format!("{id}: the bundle sealed in {} does not verify ({e}); remove it to seal it again", dir.display())
        })?;
        return Ok(dir);
    }
    seal(by, &r, &root, &dir).map_err(|e| format!("{id}: {e}"))?;
    eprintln!("turbo-kserve: {id}: sealed into {}", dir.display());
    Ok(dir)
}

/// Refuses a recipe the server cannot seal on its own, before anything
/// is fetched.
fn sealable(id: &str, r: &Recipe) -> Result<(), String> {
    if r.manifest.get("static_embedding").is_none() {
        return Err(format!(
            "{id}: its recipe is sealed with a reference run in the reference container, which the server does \
             not run; make it once with `turbo-bundle make {id} <upstream-dir> <bundle-dir>` and serve \
             bundle=<bundle-dir>, or serve a sealed bundle of it from the zoo (`turbo-zoo import-bundle`, \
             --catalog-index)"
        ));
    }
    let why = if r.distill.is_some() {
        Some("is distilled from a base bundle (`turbo-bundle distill`)".to_owned())
    } else if !r.local.is_empty() {
        Some("reads a file beside its recipe".to_owned())
    } else if r.upstream_written_by.is_some() {
        Some("has its upstream directory written by a script".to_owned())
    } else {
        r.upstream.iter().find(|u| u.sha256.is_none()).map(|u| format!("does not pin {} by SHA-256", u.path))
    };
    match why {
        Some(why) => Err(format!("{id}: the server seals no recipe that {why}")),
        None => Ok(()),
    }
}

/// What the recipe's licence and notice ask to be accepted, as the
/// bundle tool asks it (bundle/src/licence.rs): the licence's text when
/// its class needs acceptance, and the notice's `notice_terms`. Terms
/// with no address to record are returned apart. A refused licence is
/// an error.
fn terms(r: &Recipe) -> Result<(Vec<Requirement>, Option<String>), String> {
    let (licence, class) = turbo_bundle::licence::of(&r.manifest)?;
    if class == LicenceClass::Refused {
        return Err(turbo_bundle::licence::manifest_class(&r.manifest).err().unwrap_or_default());
    }
    let (mut needed, mut unrecorded) = (Vec::new(), None);
    if class.needs_acceptance(Policy::default()) {
        match Requirement::of(licence) {
            Some(req) => needed.push(req),
            None => unrecorded = Some(format!("{licence}, whose terms are each host's own")),
        }
    }
    match turbo_bundle::licence::notice_requirement(r)? {
        Some(req) => needed.push(req),
        None => unrecorded = unrecorded.or_else(|| r.notice.clone()),
    }
    Ok((needed, unrecorded))
}

/// `<model>-<sha256 of the recipe>`, the model id's `/` and any other
/// byte outside `A-Z a-z 0-9 . _ -` written as `-`.
pub(super) fn key(id: &str, json: &str) -> String {
    let safe = |c: char| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' };
    format!("{}-{}", id.chars().map(safe).collect::<String>(), Sha256::of(json.as_bytes()))
}

/// Fetches, makes and verifies the bundle in a directory of its own under
/// `root`, then renames it to `dir`. The directory is removed after,
/// whether the seal succeeded or not.
fn seal(by: &ById<'_>, r: &Recipe, root: &Path, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let work = fresh(root)?;
    let made = (|| {
        let upstream = work.join("upstream");
        let get = |url: &str| {
            let at: Url = url.parse()?;
            by.upstream.get(&at, u64::MAX).map_err(|e| format!("GET {url}: {e}"))
        };
        turbo_bundle::fetch::download(r, &upstream, &get)?;
        let staged = work.join("bundle");
        turbo_bundle::make(r, &upstream, &staged)?;
        publish(&staged, dir)
    })();
    let _ = fs::remove_dir_all(&work);
    made
}

/// A new, empty directory under `root` that is this seal's own: the next
/// `n` when the name is taken, so a directory left by a killed start is
/// neither used nor removed.
fn fresh(root: &Path) -> Result<PathBuf, String> {
    static SEALS: AtomicU64 = AtomicU64::new(0);
    loop {
        let n = SEALS.fetch_add(1, Ordering::Relaxed);
        let work = root.join(format!(".partial.{}.{n}", std::process::id()));
        match fs::create_dir(&work) {
            Ok(()) => return Ok(work),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("{}: {e}", work.display())),
        }
    }
}

/// Renames the sealed bundle to `dir`. When another start sealed the same
/// recipe first, its bundle stays, if it verifies.
fn publish(staged: &Path, dir: &Path) -> Result<(), String> {
    match fs::rename(staged, dir) {
        Ok(()) => Ok(()),
        Err(_) if fs::symlink_metadata(dir.join("manifest.json")).is_ok() => turbo_bundle::seal::verify(dir),
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}
