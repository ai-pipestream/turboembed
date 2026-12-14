//! A sealed bundle held to the recipe it was made from.
//!
//! `seal::verify` checks a bundle against its own manifest: every listed
//! file by its recorded hash. Those hashes come from the same manifest, so
//! a valid bundle of another model passes it wherever it lies. A cache
//! keyed by a recipe (`turbo-kserve --model id=...` keeps sealed recipes
//! under `bundles/<model>-<sha256 of the recipe>`) also needs the bundle to
//! be the one that recipe makes: [`check`].

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::Result;
use crate::recipe::Recipe;

/// Whether `bundle` is a bundle `recipe` makes: a directory itself, not a
/// link to one; sealed (`seal::verify`); its manifest, in the core's
/// canonical form, the one sealing writes from the recipe (`expected`),
/// key for key, with nothing added or changed; its `files` naming the paths
/// that manifest names, each once, in any order;
/// and each upstream file the recipe carries into the bundle at its `to`
/// path listed with the SHA-256 the recipe pins. Files the seal computes
/// (the reference outputs) are held to the manifest by `seal::verify`
/// only, and what a run records of itself (`produced_by`) is taken as
/// written.
pub fn check(recipe: &Recipe, bundle: &Path) -> Result<()> {
    let meta = fs::symlink_metadata(bundle).map_err(|e| format!("{}: {e}", bundle.display()))?;
    if !meta.is_dir() {
        return Err(format!("{}: not a directory but a link or a file", bundle.display()));
    }
    crate::seal::verify(bundle)?;
    let path = bundle.join("manifest.json");
    let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let manifest: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    // The model first, so a bundle of another model is named as one.
    if let Some(at) = says(&recipe.manifest["model"], &manifest["model"], "manifest.model") {
        return Err(format!("{}: {at} is not what sealing the recipe writes", bundle.display()));
    }
    let (want, named) = expected(recipe, bundle, &manifest)?;
    // The stored side in the same canonical form, so a field a newer core
    // writes by default compares equal to equal; a setting added by hand
    // survives the parse and is still compared.
    let stored: Value = serde_json::from_slice(&crate::render::canonical(&manifest)?).map_err(|e| e.to_string())?;
    if let Some(at) = differs(&want, &stored, "manifest") {
        return Err(format!("{}: {at} is not what sealing the recipe writes", bundle.display()));
    }
    let files = manifest["files"].as_array().map(Vec::as_slice).unwrap_or_default();
    let listed: Vec<&str> = files.iter().filter_map(|f| f["path"].as_str()).collect();
    // The same paths in another order are the same listing: sealing writes
    // sorted order, and nothing about a file rides on where it is listed.
    // The count must still match, so a path listed twice is refused here
    // and not only by the loader's own validation.
    if let Some(why) = files_diff(&listed, &named) {
        return Err(format!("{}: manifest.files {why}", bundle.display()));
    }
    for u in &recipe.upstream {
        let (Some(to), Some(pin)) = (&u.to, &u.sha256) else { continue };
        let listed = files.iter().find(|f| f["path"] == to.as_str()).and_then(|f| f["sha256"].as_str());
        if listed != Some(pin.as_str()) {
            return Err(format!("{}: {to} is not the {} the recipe pins by SHA-256", bundle.display(), u.path));
        }
    }
    Ok(())
}

/// Why `listed` is not the listing sealing writes, naming the difference:
/// the listed paths the manifest does not name, the named paths it omits,
/// and the paths it lists more than once, each in sorted order so the
/// refusal reads the same however many paths differ. `None` when the
/// listing matches; only the comparison sets are built on that path.
fn files_diff(listed: &[&str], named: &BTreeSet<String>) -> Option<String> {
    let listed_set: BTreeSet<&str> = listed.iter().copied().collect();
    let named_set: BTreeSet<&str> = named.iter().map(String::as_str).collect();
    if listed.len() == named.len() && listed_set == named_set {
        return None;
    }
    let mut why = Vec::new();
    let extra: Vec<&str> = listed_set.difference(&named_set).copied().collect();
    if !extra.is_empty() {
        let noun = if extra.len() == 1 { "path" } else { "paths" };
        why.push(format!("lists {noun} the manifest does not name: {}", extra.join(", ")));
    }
    let missing: Vec<&str> = named_set.difference(&listed_set).copied().collect();
    if !missing.is_empty() {
        let noun = if missing.len() == 1 { "path" } else { "paths" };
        why.push(format!("does not list {noun} the manifest names: {}", missing.join(", ")));
    }
    if listed.len() != named.len() {
        let mut counts = std::collections::BTreeMap::new();
        for &path in listed {
            *counts.entry(path).or_insert(0usize) += 1;
        }
        let dupes: Vec<(&str, usize)> = counts.into_iter().filter(|&(_, n)| n > 1).collect();
        if !dupes.is_empty() {
            let detail = dupes.iter().map(|(path, n)| format!("{path} ({n} times)")).collect::<Vec<_>>().join(", ");
            why.push(format!("lists a path more than once: {detail}"));
        }
    }
    Some(why.join("; "))
}

/// The manifest sealing `recipe` writes into `bundle`
/// (`render::manifest`, as `seal::write_manifest` renders it), with
/// the run records and file list of `stored` (each `produced_by`, and
/// `files`), which the recipe cannot say; and the paths that manifest
/// names, which `files` must list.
fn expected(recipe: &Recipe, bundle: &Path, stored: &Value) -> Result<(Value, BTreeSet<String>)> {
    let mut m = recipe.manifest.clone();
    if let Some(pb) = stored["reference"].get("produced_by") {
        m["reference"]["produced_by"] = pb.clone();
    }
    if let (Some(want), Some(got)) = (m["artifacts"].as_array_mut(), stored["artifacts"].as_array()) {
        for (w, g) in want.iter_mut().zip(got) {
            if let Some(pb) = g.get("produced_by") {
                w["produced_by"] = pb.clone();
            }
        }
    }
    let mut named = BTreeSet::new();
    let bytes = crate::render::manifest(&m, bundle, |m| {
        named = crate::seal::named_paths(m)?;
        Ok(stored["files"].clone())
    })?;
    Ok((serde_json::from_slice(&bytes).map_err(|e| e.to_string())?, named))
}

/// The first place, as a path such as `manifest.model.id`, where `got`
/// does not say what `want` says: each key of an object in `want` must be
/// in `got` and agree, and any other value must be equal. Keys `got` adds
/// are not compared here; [`differs`] compares them.
fn says(want: &Value, got: &Value, at: &str) -> Option<String> {
    match (want, got) {
        (Value::Object(w), Value::Object(g)) => w.iter().find_map(|(k, v)| match g.get(k) {
            Some(gv) => says(v, gv, &format!("{at}.{k}")),
            None => Some(format!("{at}.{k}")),
        }),
        _ if want == got => None,
        _ => Some(at.to_owned()),
    }
}

/// The first place, as a path such as `manifest.model.source.commit`, where
/// `got` does not say exactly what `want` says: an object must have the
/// same keys, each agreeing, an array must be as long and agree element by
/// element, and any other value must be equal.
fn differs(want: &Value, got: &Value, at: &str) -> Option<String> {
    match (want, got) {
        (Value::Object(w), Value::Object(g)) => {
            let keys: BTreeSet<&String> = w.keys().chain(g.keys()).collect();
            keys.into_iter().find_map(|k| match (w.get(k), g.get(k)) {
                (Some(wv), Some(gv)) => differs(wv, gv, &format!("{at}.{k}")),
                _ => Some(format!("{at}.{k}")),
            })
        }
        (Value::Array(w), Value::Array(g)) if w.len() == g.len() => {
            w.iter().zip(g).enumerate().find_map(|(i, (a, b))| differs(a, b, &format!("{at}[{i}]")))
        }
        _ if want == got => None,
        _ => Some(at.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::{differs, files_diff, says};

    fn named(paths: &[&str]) -> BTreeSet<String> {
        paths.iter().map(|p| p.to_string()).collect()
    }

    #[test]
    fn a_files_listing_match_names_no_difference() {
        // The same paths in another order are the same listing.
        assert_eq!(files_diff(&["b.bin", "a.bin"], &named(&["a.bin", "b.bin"])), None);
        assert_eq!(files_diff(&["a.bin"], &named(&["a.bin"])), None);
        assert_eq!(files_diff(&[], &named(&[])), None);
    }

    #[test]
    fn an_extra_listed_path_is_named() {
        assert_eq!(
            files_diff(&["a.bin", "extra.bin"], &named(&["a.bin"])).as_deref(),
            Some("lists path the manifest does not name: extra.bin")
        );
    }

    #[test]
    fn a_missing_listed_path_is_named() {
        assert_eq!(
            files_diff(&["a.bin"], &named(&["a.bin", "weights.bin"])).as_deref(),
            Some("does not list path the manifest names: weights.bin")
        );
    }

    #[test]
    fn several_differences_read_in_sorted_order() {
        // Sorted whatever order the manifest and the listing name them.
        assert_eq!(
            files_diff(&["zz.bin", "b.bin", "a.bin"], &named(&["b.bin", "c.bin", "a.bin"])).as_deref(),
            Some("lists path the manifest does not name: zz.bin; does not list path the manifest names: c.bin")
        );
    }

    #[test]
    fn a_path_listed_twice_is_named_with_its_count() {
        assert_eq!(
            files_diff(&["a.bin", "a.bin"], &named(&["a.bin"])).as_deref(),
            Some("lists a path more than once: a.bin (2 times)")
        );
        assert_eq!(
            files_diff(&["b.bin", "a.bin", "b.bin", "a.bin"], &named(&["a.bin", "b.bin"])).as_deref(),
            Some("lists a path more than once: a.bin (2 times), b.bin (2 times)")
        );
    }

    #[test]
    fn a_manifest_must_say_exactly_what_was_expected_neither_more_nor_less() {
        let want = json!({"model": {"id": "a/b", "source": {"commit": "c1"}}, "artifacts": [{"name": "x"}]});
        assert_eq!(differs(&want, &want.clone(), "manifest"), None);
        let added = json!({"model": {"id": "a/b", "source": {"commit": "c1"}}, "artifacts": [{"name": "x"}],
            "embed": {"prefix_document": "poison "}});
        assert_eq!(differs(&want, &added, "manifest").as_deref(), Some("manifest.embed"));
        let other = json!({"model": {"id": "a/b", "source": {"commit": "c2"}}, "artifacts": [{"name": "x"}]});
        assert_eq!(differs(&want, &other, "manifest").as_deref(), Some("manifest.model.source.commit"));
        let dropped = json!({"model": {"id": "a/b"}, "artifacts": [{"name": "x"}]});
        assert_eq!(differs(&want, &dropped, "manifest").as_deref(), Some("manifest.model.source"));
        let longer = json!({"model": {"id": "a/b", "source": {"commit": "c1"}}, "artifacts": [{"name": "x"}, {}]});
        assert_eq!(differs(&want, &longer, "manifest").as_deref(), Some("manifest.artifacts"));
        // `says` lets the other side add, and still names a change.
        let model = json!({"id": "a/b", "source": {"commit": "c1"}, "license_class": "CLASS_PERMISSIVE"});
        assert_eq!(says(&want["model"], &model, "manifest.model"), None);
        assert_eq!(
            says(&want["model"], &other["model"], "manifest.model").as_deref(),
            Some("manifest.model.source.commit")
        );
    }
}
