//! A catalogue recipe sealed by the server itself: a static model, whose
//! reference the bundle tool computes in Rust with no container
//! (bundle/src/static_reference.rs). Any other recipe needs its reference
//! run in the reference container and is refused before anything is
//! fetched, naming the bundle tool's command.
//!
//! The bundle is kept under the catalog directory, else the zoo home, at
//! `bundles/<model>-<sha256>`, where `<sha256>` is the recipe's SHA-256:
//! the recipe pins the SHA-256 of every file it fetches, the weights among
//! them, so another recipe or other weights never share a directory. It is
//! made in a directory of its own beside it (`.partial.<pid>.<n>`, see
//! `work.rs`), each pinned upstream file read from `--catalog-store` or
//! the appropriate side of `--catalog-data` first when configured and
//! the model's class allows redistribution. On a miss or bad blob the
//! verified download is kept in the store. The bundle is staged, referenced,
//! sealed and verified, and only then renamed into place whole. A start
//! that finds the directory verifies it with the bundle tool's own check
//! and fetches nothing.

use std::fs;
use std::path::{Path, PathBuf};

use turbo_bundle::fetch::FetchFile;
use turbo_bundle::recipe::Recipe;
use turbo_zoo::{Keep, LicenceClass, Policy, Requirement, Sha256, Url};

use super::ById;

/// The directory under the zoo home that holds the sealed recipes.
pub const BUNDLES: &str = "bundles";

/// The bundle directory of the catalogue model `id`, whose recipe is
/// `json`: the licence check, then the sealed bundle, sealed now when the
/// cache has none.
pub(super) fn serve(by: &ById<'_>, id: &str, json: &str) -> Result<PathBuf, String> {
    let r = Recipe::parse(id, json.as_bytes())?;
    sealable(id, &r)?;
    let (class, needed, unrecorded) = terms(&r)?;
    by.admit(id, &needed, unrecorded.as_deref())?;
    let root = by.catalog.home.join(BUNDLES);
    let dir = root.join(key(id, json));
    if fs::symlink_metadata(&dir).is_ok() {
        turbo_bundle::from_recipe::check(&r, &dir).map_err(|e| {
            format!("{id}: the bundle sealed in {} does not verify ({e}); remove it to seal it again", dir.display())
        })?;
        return Ok(dir);
    }
    seal(by, &r, class, &root, &dir).map_err(|e| format!("{id}: {e}"))?;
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

/// The effective licence class of `r` and what its licence and notice ask
/// to be accepted, as the bundle tool asks it (bundle/src/licence.rs): the
/// licence's text when its class needs acceptance, and the notice's
/// `notice_terms`. Terms with no address to record are returned apart. A
/// refused licence is an error.
pub(super) fn terms(r: &Recipe) -> Result<(LicenceClass, Vec<Requirement>, Option<String>), String> {
    let (licence, mut class) = turbo_bundle::licence::of(&r.manifest)?;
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
        Some(req) => {
            class = class.max(req.licence.class());
            needed.push(req);
        }
        None if r.notice.is_some() => {
            class = class.max(LicenceClass::LocalOnly);
            unrecorded = unrecorded.or_else(|| r.notice.clone());
        }
        None => {}
    }
    Ok((class, needed, unrecorded))
}

/// `<model>-<sha256 of the recipe>`, the model id's `/` and any other
/// byte outside `A-Z a-z 0-9 . _ -` written as `-`.
pub(super) fn key(id: &str, json: &str) -> String {
    let safe = |c: char| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' };
    format!("{}-{}", id.chars().map(safe).collect::<String>(), Sha256::of(json.as_bytes()))
}

/// Fetches, makes and verifies the bundle in a directory of its own under
/// `root`, then renames it to `dir`. The directory is removed after,
/// whether the seal succeeded or not; one a killed start left is removed
/// by the next seal's sweep (`work.rs`).
fn seal(by: &ById<'_>, r: &Recipe, class: LicenceClass, root: &Path, dir: &Path) -> Result<(), String> {
    fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    super::work::sweep(root);
    let work = super::work::Work::new(root)?;
    let upstream = work.dir.join("upstream");
    let keeper = by.catalog.transport.keeper(class);
    let warn = |m: &str| eprintln!("turbo-kserve: {m}");
    turbo_bundle::fetch::download(r, &upstream, &|u| fetch_file(by, keeper, u, &warn))?;
    let staged = work.dir.join("bundle");
    turbo_bundle::make(r, &upstream, &staged)?;
    publish(r, &staged, dir)
}

/// Reads `u` from `keeper` (`blobs/sha256/<hex>`) first when one applies,
/// bounded by `by.upstream_cap` and verified against `u.sha256`. On a miss
/// or bad blob it fetches `u.url` from `by.upstream`, verifies the pinned
/// SHA-256, and keeps the verified bytes in the store. A bad entry the
/// download replaces (bytes that are not the pinned file, or an entry the
/// store cannot read as a blob), and then a keep that fails, are told to
/// `warn`, so a corrupt or tampered store does not go unnoticed; a miss is
/// not.
fn fetch_file(
    by: &ById<'_>,
    keeper: Option<(&str, &(dyn Keep + Send + Sync))>,
    u: &FetchFile,
    warn: &dyn Fn(&str),
) -> Result<Vec<u8>, String> {
    let pin = u.sha256.as_deref().ok_or_else(|| format!("does not pin {} by SHA-256", u.path))?;
    let want: Sha256 = pin.parse()?;
    let cap = by.upstream_cap;
    let Some((store_name, store)) = keeper else {
        return from_upstream(by, &u.url);
    };
    // Anything the store holds under the pin that is not the pinned file is
    // a bad entry: bytes over the cap or with another SHA-256, or an entry
    // it cannot read as a blob. Only a miss is not.
    let (store_err, bad_entry) = match store.get_blob(&want, cap) {
        Ok(Some(bytes)) if bytes.len() as u64 > cap => {
            (format!("{store_name}: {}: more than {cap} bytes, the most read of one file", u.path), true)
        }
        Ok(Some(bytes)) => {
            let got = Sha256::of(&bytes);
            if got == want {
                return Ok(bytes);
            }
            (format!("{store_name}: {}: SHA-256 is {got}, the recipe pins {want}", u.path), true)
        }
        Ok(None) => (format!("{store_name}: {}: no blob is kept under {want}", u.path), false),
        Err(e) => (format!("{store_name}: {}: {e}", u.path), true),
    };
    let bytes = from_upstream(by, &u.url).map_err(|up| format!("{store_err}; {up}"))?;
    let got = Sha256::of(&bytes);
    if got != want {
        return Err(format!("{store_err}; {}: SHA-256 is {got}, the recipe pins {want}", u.path));
    }
    if bad_entry {
        warn(&format!("{store_err}; using the verified download of {} and keeping it in its place", u.url));
    }
    if let Err(e) = store.keep(&bytes) {
        warn(&format!("{store_name}: {}: keeping the fetched file failed: {e}", u.path));
    }
    Ok(bytes)
}

fn from_upstream(by: &ById<'_>, url: &str) -> Result<Vec<u8>, String> {
    if let Some(data) = &by.catalog.data {
        data.check_upstream()?;
    }
    let cap = by.upstream_cap;
    let at: Url = url.parse()?;
    let bytes =
        by.upstream.get(&at, cap).map_err(|e| format!("GET {url}: {e} (at most {cap} bytes are read of one file)"))?;
    match bytes.len() as u64 > cap {
        true => Err(format!("GET {url}: more than {cap} bytes, the most read of one file")),
        false => Ok(bytes),
    }
}

/// Renames the sealed bundle to `dir`. When another start sealed the same
/// recipe first, its bundle stays, if it is the one this recipe makes.
fn publish(r: &Recipe, staged: &Path, dir: &Path) -> Result<(), String> {
    match fs::rename(staged, dir) {
        Ok(()) => Ok(()),
        Err(_) if fs::symlink_metadata(dir).is_ok() => turbo_bundle::from_recipe::check(r, dir),
        Err(e) => Err(format!("{}: {e}", dir.display())),
    }
}

#[cfg(test)]
mod tests;
