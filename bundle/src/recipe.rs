//! The recipe a bundle is made from.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::{Result, check_rel};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// The manifest, without `files`: the tool adds it.
    pub manifest: Value,
    /// Terms the upstream model carries beyond its licence, shown before
    /// its files are fetched.
    #[serde(default)]
    pub notice: Option<String>,
    /// The `https://` address of the `notice` terms, recorded in the
    /// zoo's acceptance file under `LicenseRef-RestrictedPublic`.
    #[serde(default)]
    pub notice_terms: Option<String>,
    /// When present, the upstream directory is written locally by this
    /// repository script rather than fetched from `model.source` (for
    /// example an encoder extracted from a full checkpoint). `fetch` and
    /// `make` refuse the recipe and point callers to this script and
    /// `turbo-bundle reference`.
    #[serde(default)]
    pub upstream_written_by: Option<String>,
    /// Files fetched from `model.source` at its commit.
    pub upstream: Vec<Upstream>,
    /// Files that come with the recipe rather than from upstream: a
    /// compiled artifact's calibration texts, say.
    #[serde(default)]
    pub local: Vec<Local>,
    /// For a byte-level BPE repository with no `tokenizer.json`: the
    /// upstream vocabulary and merges it is made from (bpe_files.rs).
    #[serde(default)]
    pub bpe_tokenizer: Option<crate::bpe_files::BpeFiles>,
    /// For a static model: how it is distilled from a base bundle
    /// (distill.rs).
    #[serde(default)]
    pub distill: Option<crate::distill::Spec>,
    /// The pooling a model with an MLM head serves as a learned sparse
    /// output, read off its card and pinned here: the tool checks it and
    /// copies it into `manifest.embed.sparse` (sparse.rs), and the
    /// manifest's `artifacts[].tensor_names` names the head's tensors.
    /// Absent when the model declares none.
    #[serde(default)]
    pub sparse: Option<crate::sparse::SparseDecl>,
    /// The widths a model trained with the Matryoshka objective is cut to,
    /// read off its model card and pinned here: the tool checks the list
    /// and copies it into `manifest.embed.output_dims` (matryoshka.rs).
    /// Absent when the model declares none.
    #[serde(default)]
    pub matryoshka: Option<Vec<u32>>,
    /// The directory the recipe was read from, which `local` paths are
    /// relative to.
    #[serde(skip)]
    pub dir: std::path::PathBuf,
    /// Set on the catalogue's recipe of a model, made by name: it has no
    /// directory, and each `local` file is the catalogue's copy
    /// (`catalogue::LOCAL`).
    #[serde(skip)]
    pub by_name: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Local {
    /// The path beside the recipe.
    pub path: String,
    /// Where the bundle carries it.
    pub to: String,
    /// The bytes must have this SHA-256.
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upstream {
    /// The path in the upstream repository.
    pub path: String,
    /// Where the bundle carries it. Absent: the file is read only by the
    /// reference pipeline (the upstream model's configuration).
    #[serde(default)]
    pub to: Option<String>,
    /// The `https://` repository this file is fetched from, when it comes
    /// from another repository than `manifest.model.source` (such as a
    /// base model's `tokenizer.json`). Given together with `commit`.
    #[serde(default)]
    pub repository: Option<String>,
    /// The 40-hex commit in `repository` this file is fetched at. Given
    /// together with `repository`.
    #[serde(default)]
    pub commit: Option<String>,
    /// When present, the fetched bytes must have this SHA-256.
    #[serde(default)]
    pub sha256: Option<String>,
}

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

impl Recipe {
    /// The recipe at `path`, or, when no file is there, the catalogue's
    /// recipe for the model id `path` names (crate::catalogue).
    pub fn load(path: &Path) -> Result<Recipe> {
        let (bytes, by_name) = match fs::read(path) {
            Ok(b) => (b, false),
            Err(e) => match path.to_str().and_then(crate::catalogue::recipe) {
                Some(json) => (json.as_bytes().to_vec(), true),
                None => return Err(format!("{}: {e}, and no model of the catalogue has that id", path.display())),
            },
        };
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut r = Recipe::parse_in(&path.display().to_string(), &bytes, dir)?;
        r.by_name = by_name;
        Ok(r)
    }

    /// The bytes of the `local` file `l`: the file beside the recipe, or,
    /// for a recipe made by name, the catalogue's copy of it. Staging
    /// checks them against the recipe's pin either way.
    pub fn local_bytes(&self, l: &Local) -> Result<std::borrow::Cow<'static, [u8]>> {
        if self.by_name {
            return crate::catalogue::local(&l.path).map(std::borrow::Cow::Borrowed).ok_or_else(|| {
                format!("local {}: a recipe made by name reads only the files the catalogue carries", l.path)
            });
        }
        let from = self.dir.join(&l.path);
        fs::read(&from).map(std::borrow::Cow::Owned).map_err(|e| format!("local {}: {e}", from.display()))
    }

    /// The recipe whose text is `bytes`, held to every rule [`Recipe::load`]
    /// holds a file to, with no directory beside it: a recipe that reads a
    /// `local` file is refused when it is made. `label` names it in errors.
    pub fn parse(label: &str, bytes: &[u8]) -> Result<Recipe> {
        Recipe::parse_in(label, bytes, std::path::PathBuf::new())
    }

    fn parse_in(label: &str, bytes: &[u8], dir: std::path::PathBuf) -> Result<Recipe> {
        // Through serde_path_to_error, so a malformed field is named, as
        // the core's manifest parse names one.
        let mut r = parse_recipe(bytes).map_err(|e| format!("{label}: {e}"))?;
        r.dir = dir;
        if r.manifest.get("files").is_some() {
            return Err(format!("{label}: manifest.files is written by the tool, not the recipe"));
        }
        let (_, commit) = r.source()?;
        if !is_hex40(commit) {
            return Err(format!("model.source.commit {commit:?} is not a 40-hex commit"));
        }
        // Every path the manifest names, and every conversion, before
        // anything is fetched.
        crate::licence::notice_requirement(&r)?;
        if let Some(script) = &r.upstream_written_by {
            check_rel(script)?;
        }
        crate::seal::named_paths(&r.manifest)?;
        crate::convert::conversions(&r)?;
        for l in &r.local {
            check_rel(&l.path)?;
            check_rel(&l.to)?;
            if l.sha256.len() != 64 || !l.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
                return Err(format!("local {}: sha256 {:?} is not 64 lowercase hex", l.path, l.sha256));
            }
        }
        for u in &r.upstream {
            check_rel(&u.path)?;
            if let Some(to) = &u.to {
                check_rel(to)?;
            }
            match (&u.repository, &u.commit) {
                (None, None) => {}
                (Some(repo), Some(commit)) => {
                    if !repo.starts_with("https://") || repo.len() <= "https://".len() {
                        return Err(format!("upstream {}: repository {repo:?} is not an https:// address", u.path));
                    }
                    if !is_hex40(commit) {
                        return Err(format!("upstream {}: commit {commit:?} is not a 40-hex commit", u.path));
                    }
                }
                _ => return Err(format!("upstream {}: repository and commit must be given together", u.path)),
            }
            if let Some(h) = &u.sha256
                && (h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()))
            {
                return Err(format!("upstream {}: sha256 {h:?} is not 64 lowercase hex", u.path));
            }
        }
        // The declared learned sparse output, checked and filled into the
        // manifest, before anything is fetched.
        crate::sparse::declare(&mut r)?;
        // The declared Matryoshka widths, checked and filled into the
        // manifest, before anything is fetched.
        crate::matryoshka::declare(&mut r)?;
        Ok(r)
    }

    /// `model.source.repository` and `.commit`.
    pub fn source(&self) -> Result<(&str, &str)> {
        let s = &self.manifest["model"]["source"];
        match (s["repository"].as_str(), s["commit"].as_str()) {
            (Some(r), Some(c)) => Ok((r, c)),
            _ => Err("manifest.model.source needs repository and commit".into()),
        }
    }

    /// Where `u` is fetched from: its own `repository` and `commit` when
    /// given, otherwise `manifest.model.source`.
    pub fn upstream_source<'a>(&'a self, u: &'a Upstream) -> Result<(&'a str, &'a str)> {
        match (&u.repository, &u.commit) {
            (Some(r), Some(c)) => Ok((r.as_str(), c.as_str())),
            (None, None) => self.source(),
            _ => Err(format!("upstream {}: repository and commit must be given together", u.path)),
        }
    }

    pub fn str_at<'a>(&'a self, pointer: &str) -> Result<&'a str> {
        self.manifest.pointer(pointer).and_then(Value::as_str).ok_or_else(|| format!("manifest{pointer}: missing"))
    }
}

/// The recipe JSON, with the field path in every parse error, as the
/// core's manifest parse does (turbo::manifest::Manifest::parse).
fn parse_recipe(bytes: &[u8]) -> std::result::Result<Recipe, String> {
    let de = &mut serde_json::Deserializer::from_slice(bytes);
    let r: Recipe = serde_path_to_error::deserialize(&mut *de).map_err(|e| format!("{}: {}", e.path(), e.inner()))?;
    de.end().map_err(|e| e.to_string())?;
    Ok(r)
}
