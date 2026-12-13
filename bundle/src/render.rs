//! A manifest as the bundle tool writes it, shared by `seal::write_manifest`
//! (which lists the files on disk) and `from_recipe::check` (which renders
//! the manifest a recipe seals to compare a cached bundle with it).

use std::path::Path;

use serde_json::Value;
use turbo::manifest::Manifest;

use crate::Result;

/// Manifest `m` as sealing writes it into `bundle`: the added tokens of
/// the bundle's tokenizer file and the licence class filled in, `files`
/// set to what `files` gives for the manifest so far, in the core's
/// canonical form ([`canonical`]).
pub fn manifest(m: &Value, bundle: &Path, files: impl FnOnce(&Value) -> Result<Value>) -> Result<Vec<u8>> {
    let mut m = m.clone();
    crate::added_tokens::fill(&mut m, bundle)?;
    m["model"]["license_class"] = serde_json::to_value(crate::licence::manifest_class(&m)?).unwrap();
    m["files"] = files(&m)?;
    canonical(&m)
}

/// Manifest `m` through the core's own parser and back: only what the
/// loader accepts, in its canonical form, as the tool writes it.
pub fn canonical(m: &Value) -> Result<Vec<u8>> {
    let parsed = Manifest::parse(&serde_json::to_vec(m).unwrap()).map_err(|e| e.message)?;
    let mut bytes = serde_json::to_vec_pretty(&parsed).unwrap();
    bytes.push(b'\n');
    Ok(bytes)
}
