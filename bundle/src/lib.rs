//! The bundle tool: makes a bundle directory from a recipe, as
//! docs/bundle.md describes it, and checks one with the core's own loader.
//!
//! A recipe is a manifest without `files`, plus the upstream files to fetch
//! at the manifest's `model.source.commit`. The tool fetches them, copies
//! the ones the bundle carries, runs the reference pipeline in its pinned
//! container and makes the converted artifacts there, fills in `files`
//! and each `produced_by` from what actually ran, writes the manifest, and
//! loads the result through the core. Nothing it writes is typed by hand.

#![deny(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::bare_urls,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]

pub mod added_tokens;
pub mod api;
pub mod bpe_files;
pub mod catalogue;
pub mod convert;
pub mod deberta;
pub mod distill;
pub mod fetch;
pub mod from_recipe;
pub mod gliner2;
pub mod glirel;
pub mod import;
pub mod licence;
pub mod lookahead;
pub mod matryoshka;
pub mod postag;
pub mod qa;
pub mod recipe;
pub mod reference;
pub mod render;
pub mod rotary;
pub mod seal;
pub mod sparse;
pub mod static_reference;
pub mod torch;

use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

/// A bundle or upstream path: relative, `/`-separated, no `..`, and no
/// Windows drive prefix (`C:` or `C:/...`, including after another
/// component). A drive prefix is absolute on Windows, where `Path::join`
/// replaces the directory with it.
pub fn check_rel(path: &str) -> Result<()> {
    if path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.split('/').any(|p| p.is_empty() || p == "." || p == ".." || drive_prefix(p))
    {
        return Err(format!("{path:?} is not a relative path inside the directory"));
    }
    Ok(())
}

/// `C:` at the start of a component, the form Windows treats as a drive.
fn drive_prefix(component: &str) -> bool {
    let b = component.as_bytes();
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

/// Make a bundle from upstream files already fetched: stage, reference,
/// convert, seal and verify. A local file that only a conversion read is
/// not sealed in.
pub fn make(r: &recipe::Recipe, upstream: &Path, bundle: &Path) -> Result<()> {
    if bundle.join("manifest.json").exists() {
        return Err(format!("{} already holds a bundle; make it into an empty directory", bundle.display()));
    }
    seal::stage(r, upstream, bundle)?;
    if r.manifest.get("static_embedding").is_some() {
        static_reference::make(r, upstream, bundle)?;
        println!("{}: verified", bundle.display());
        return Ok(());
    }
    let produced_by = reference::run(r, upstream, bundle)?;
    let converted = convert::run(r, upstream, bundle)?;
    seal::drop_unnamed_local(r, bundle)?;
    seal::seal(r, bundle, produced_by, converted)?;
    println!("{}: verified", bundle.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_rel_accepts_clean_relative_paths_and_refuses_bad_ones() {
        assert!(check_rel("model.safetensors").is_ok());
        assert!(check_rel("onnx/model.onnx").is_ok());
        assert!(check_rel("reference/cases.json").is_ok());
        for bad in [
            "",
            "/abs/path",
            "a//b",
            "./file",
            "a/./b",
            "../escape",
            "a/../b",
            "dir\\file.bin",
            "..\\escape",
            "C:/abs.bin",
            "C:rel.bin",
            "nested/D:/out.bin",
        ] {
            assert!(check_rel(bad).is_err(), "expected {bad:?} to be rejected");
        }
    }
}

pub mod gliner;
