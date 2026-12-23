//! `turbo-bundle import DIR OUT`: a checkpoint directory of a supported
//! encoder family (BERT, RoBERTa and XLM-RoBERTa, ModernBERT, nomic-bert,
//! DeBERTa-v2) made into a sealed bundle with no hand-written recipe
//! (docs/setup/bundles.md, "Importing a checkpoint").
//!
//! The recipe is derived from the files: the architecture from config.json
//! (arch.rs, the same reader the seal checks a recipe with), the tokenizer
//! block from tokenizer.json and its config (tokenizer.rs), or a DeBERTa-v2
//! checkpoint's spm.model when it has one (spm.rs), the embed block
//! from the sentence-transformers files or the command line (embed.rs),
//! the tensor names from the weights (weights.rs). Nothing is guessed: a
//! value no file states and no flag gives is an error naming it. The
//! reference is this library's CPU answer, marked as such (reference.rs).
//! The bundle is staged beside OUT and moved there only once it verifies,
//! so a refusal leaves nothing behind; the derived recipe, with the digest
//! of every file read, is written to `OUT.recipe.json`.

mod arch;
mod cli;
mod embed;
mod reference;
mod spm;
mod tokenizer;
mod weights;

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo::bundle::sha256_hex;
use turbo_zoo::Licence;

use crate::Result;
pub use arch::architecture;
pub use cli::run as cli;
pub use tokenizer::{Named, tokenizer};
pub use weights::{Tensors, tensor_names};

/// What the command line adds to the files.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// `model.id`; absent, `local/` and the directory's name.
    pub id: Option<String>,
    /// `model.revision`; absent, `1`.
    pub revision: Option<String>,
    /// `model.source`: an `https://` repository and its 40-hex commit.
    pub source: Option<(String, String)>,
    /// `model.license` as an SPDX identifier the zoo knows.
    pub license: Option<String>,
    /// `cls`, `mean` or `last`; required without modules.json.
    pub pooling: Option<String>,
    /// `l2` or `none`; required without modules.json.
    pub normalize: Option<String>,
    pub max_seq: Option<u32>,
    pub max_batch: Option<u32>,
    pub prefix_query: Option<String>,
    pub prefix_document: Option<String>,
    /// The mask token, when no tokenizer file names one.
    pub mask_token: Option<String>,
}

/// The checkpoint directory, and the SHA-256 of every file read from it.
pub struct Dir {
    root: PathBuf,
    read: RefCell<BTreeMap<String, String>>,
}

impl Dir {
    pub fn new(root: &Path) -> Dir {
        Dir { root: root.to_path_buf(), read: RefCell::new(BTreeMap::new()) }
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.root.join(rel)
    }

    fn has(&self, rel: &str) -> bool {
        self.path(rel).is_file()
    }

    /// The file's bytes, or `None` when it is absent; its digest is kept.
    pub fn bytes(&self, rel: &str) -> Result<Option<Vec<u8>>> {
        crate::check_rel(rel)?;
        let path = self.path(rel);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(|e| format!("{rel}: {e}"))?;
        self.read.borrow_mut().insert(rel.to_owned(), sha256_hex(&bytes));
        Ok(Some(bytes))
    }

    /// The file as JSON, or `None` when it is absent.
    pub fn json(&self, rel: &str) -> Result<Option<Value>> {
        let Some(bytes) = self.bytes(rel)? else { return Ok(None) };
        serde_json::from_slice(&bytes).map(Some).map_err(|e| format!("{rel}: {e}"))
    }

    /// The file's bytes read again, refused unless they are the bytes
    /// whose digest the first read kept.
    fn again(&self, rel: &str) -> Result<Vec<u8>> {
        let bytes = fs::read(self.path(rel)).map_err(|e| format!("{rel}: {e}"))?;
        if self.read.borrow().get(rel).map(String::as_str) != Some(sha256_hex(&bytes).as_str()) {
            return Err(format!("{rel} changed while the import read it"));
        }
        Ok(bytes)
    }

    /// Every file read so far and its SHA-256, by path.
    pub fn digests(&self) -> Vec<(String, String)> {
        self.read.borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect()
    }
}

/// The manifest, without `files` or the reference's `produced_by`, that
/// the checkpoint in `dir` gives with `opts`, `tensors` its weights.
/// Everything is checked here, the licence too, before anything is written.
pub fn derive(dir: &Dir, tensors: &Tensors, opts: &Options) -> Result<Value> {
    let cfg = dir.json("config.json")?.ok_or("the checkpoint has no config.json")?;
    let architecture = arch::architecture(&cfg)?;
    let deberta = architecture["family"] == "FAMILY_DEBERTA_V2";
    let tokenizer =
        if deberta && dir.has("spm.model") { spm::tokenizer(dir)? } else { fast_tokenizer(dir, &cfg, opts, deberta)? };
    let embed = embed::embed(dir, opts, &architecture, &tokenizer)?;
    let names = weights::tensor_names(&architecture, tensors)?;
    let encoder = tensors.iter().filter(|(k, _)| names.as_object().is_some_and(|n| n.values().any(|v| covers(v, k))));
    let float = |d: &turbo::safetensors::Dtype| {
        use turbo::safetensors::Dtype::{Bf16, F16, F32};
        matches!(d, F32 | F16 | Bf16)
    };
    if let Some((k, (d, _))) = encoder.into_iter().find(|(_, (d, _))| !float(d)) {
        return Err(format!("the weights' {k} is {}; encoder weights are F32, F16 or BF16", d.name()));
    }
    let (license, _) = licence(dir, opts)?;
    let m = json!({
        "bundle_version": 1,
        "model": {
            "id": opts.id.clone().unwrap_or_else(|| format!("local/{}", dir_name(&dir.root))),
            "revision": opts.revision.clone().unwrap_or_else(|| "1".to_owned()),
            "source": source(dir, opts),
            "license": license,
        },
        "task": "TASK_EMBED",
        "embed": embed,
        "tokenizer": tokenizer,
        "architecture": architecture,
        "artifacts": [{
            "name": "weights-f32",
            "format": "FORMAT_SAFETENSORS",
            "files": ["weights/model.safetensors"],
            "backends": ["cuda", "metal", "levelzero", "cpu"],
            "graph_input": "INPUT_TOKEN_IDS",
            "graph_output": "OUTPUT_HIDDEN_STATES",
            "tensor_names": names,
        }],
        "reference": { "file": "reference/reference.safetensors", "cases": reference::cases() },
    });
    crate::licence::manifest_class(&m)?;
    Ok(m)
}

/// The tokenizer block from tokenizer.json, the fast tokenizer's file.
/// For a DeBERTa-v2 checkpoint, which has no spm.model when this is read,
/// a refusal says that spm.model imports instead.
fn fast_tokenizer(dir: &Dir, cfg: &Value, opts: &Options, deberta: bool) -> Result<Value> {
    let hint = |e: String| match deberta {
        true => format!("{e}; a DeBERTa-v2 checkpoint imports from its spm.model, which save_pretrained writes"),
        false => e,
    };
    let tok = dir.json("tokenizer.json")?.ok_or_else(|| {
        hint(
            "the checkpoint has no tokenizer.json; save the tokenizer with transformers' fast tokenizer \
              (save_pretrained) first"
                .to_owned(),
        )
    })?;
    let (config, map) = (dir.json("tokenizer_config.json")?, dir.json("special_tokens_map.json")?);
    let named = tokenizer::Named {
        config: config.as_ref(),
        map: map.as_ref(),
        model: Some(cfg),
        mask: opts.mask_token.as_deref(),
    };
    tokenizer::tokenizer(&tok, named).map_err(hint)
}

/// Whether the tensor name pattern `v` (`{layer}` for a layer number)
/// names `k`.
pub(crate) fn covers(v: &Value, k: &str) -> bool {
    let Some(p) = v.as_str() else { return false };
    match p.split_once("{layer}") {
        None => p == k,
        Some((a, b)) => k.strip_prefix(a).and_then(|r| r.strip_suffix(b)).is_some_and(|n| n.parse::<u32>().is_ok()),
    }
}

fn dir_name(root: &Path) -> String {
    fs::canonicalize(root)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "checkpoint".to_owned())
}

/// `model.source`: the one the command line gives, or for a local
/// checkpoint `local` and the first 40 hex digits of the SHA-256 of its
/// files' digests, so the same files give the same commit.
fn source(dir: &Dir, opts: &Options) -> Value {
    if let Some((repository, commit)) = &opts.source {
        return json!({ "repository": repository, "commit": commit });
    }
    let listed: String = dir.digests().iter().map(|(p, s)| format!("{s}  {p}\n")).collect();
    json!({ "repository": "local", "commit": &sha256_hex(listed.as_bytes())[..40] })
}

/// The licence: `--license`, or the model card's (`README.md` front
/// matter `license:`) when the zoo knows it. Unstated or unknown, the
/// bundle is `LicenseRef-RestrictedPublic`: local-only, never
/// redistributed, never silently permissive. The note says which.
pub fn licence(dir: &Dir, opts: &Options) -> Result<(String, Option<String>)> {
    if let Some(l) = &opts.license {
        let licence: Licence = l.parse().map_err(|e| format!("--license: {e}"))?;
        return Ok((licence.spdx().to_owned(), None));
    }
    let card = dir.bytes("README.md")?.map(|b| String::from_utf8_lossy(&b).into_owned());
    let stated = card.as_deref().and_then(front_matter_licence);
    if let Some(s) = &stated
        && let Some(l) = Licence::ALL.iter().find(|l| l.spdx().eq_ignore_ascii_case(s))
    {
        return Ok((l.spdx().to_owned(), None));
    }
    let why = match stated {
        Some(s) => format!("README.md states licence {s:?}, which the zoo does not know"),
        None => "the checkpoint states no licence".to_owned(),
    };
    let note = format!(
        "{why}: the bundle is LicenseRef-RestrictedPublic, local-only and never redistributed; give --license to \
         name its licence"
    );
    Ok((Licence::RestrictedPublic.spdx().to_owned(), Some(note)))
}

/// The `license:` of a model card's YAML front matter, as one value.
fn front_matter_licence(card: &str) -> Option<String> {
    let mut lines = card.lines();
    if lines.next()?.trim() != "---" {
        return None;
    }
    for line in lines.take_while(|l| l.trim() != "---") {
        if let Some(v) = line.strip_prefix("license:") {
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
            return (!v.is_empty() && !v.starts_with('[')).then(|| v.to_owned());
        }
    }
    None
}

/// Import the checkpoint in `dir` as the bundle `out`, which must not
/// exist or be an empty directory.
pub fn import(dir: &Path, out: &Path, opts: &Options) -> Result<()> {
    if out.join("manifest.json").exists() || fs::read_dir(out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!("{} is not empty; import into a new directory", out.display()));
    }
    let recipe_at = recipe_path(out);
    if recipe_at.exists() {
        return Err(format!("{} exists; import into a new directory", recipe_at.display()));
    }
    let d = Dir::new(dir);
    let w = weights::load(&d)?;
    let mut m = derive(&d, &w.tensors, opts)?;
    let (w, left_out) = weights::untied(w, &m["artifacts"][0]["tensor_names"])?;
    if let (_, Some(note)) = licence(&d, opts)? {
        println!("import: {note}");
    }
    let sources = d.digests();
    let carried = w.carried;
    m["reference"]["produced_by"] = reference::produced_by(&sources);
    let mut recipe_manifest = m.clone();
    if !w.carried {
        let mut args = vec!["import".to_owned(), w.source.clone(), "weights/model.safetensors".to_owned()];
        if w.widened {
            args.push("dtype=float32".to_owned());
        }
        args.extend(left_out.iter().map(|(alias, kept)| format!("tied: {alias} left out, {kept} kept")));
        m["artifacts"][0]["produced_by"] = json!({
            "tool": "turbo-bundle import",
            "tool_version": m["reference"]["produced_by"]["tool_version"],
            "container": "host",
            "args": args,
            "reproducible": true,
        });
        let mut pb = json!({ "upstream": w.source });
        if w.widened {
            pb["dtype"] = "DTYPE_F32".into();
        }
        if !left_out.is_empty() {
            pb["tied_left_out"] = json!(left_out.iter().map(|(alias, _)| alias).collect::<Vec<_>>());
        }
        recipe_manifest["artifacts"][0]["produced_by"] = pb;
    }
    let stage = staging(out)?;
    let tok_file = m["tokenizer"]["file"].as_str().unwrap_or_default().to_owned();
    // The recipe is written before the bundle moves into place, so a
    // failure leaves neither, and a bundle never stands without its recipe.
    let made = (|| {
        crate::fetch::write_atomic(&stage.join(&tok_file), &d.again(&tok_file)?)?;
        crate::fetch::write_atomic(&stage.join("weights/model.safetensors"), &w.bytes)?;
        drop(w);
        reference::write(&mut m, &stage)?;
        crate::seal::seal_manifest(m.clone(), &stage)?;
        recipe_manifest["reference"] = m["reference"].clone();
        crate::fetch::write_atomic(&recipe_at, &recipe(recipe_manifest, &sources, &tok_file, carried))?;
        if out.is_dir() {
            fs::remove_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
        }
        fs::rename(&stage, out).map_err(|e| format!("{}: {e}", out.display()))
    })();
    if made.is_err() {
        let _ = fs::remove_dir_all(&stage);
        let _ = fs::remove_file(&recipe_at);
    }
    made?;
    println!("{}: verified; recipe {}", out.display(), recipe_at.display());
    Ok(())
}

/// The derived recipe's JSON: its manifest, and every file read with its
/// SHA-256, `to` naming where the bundle carries it unchanged: the
/// tokenizer file `tok_file` at the bundle's root, and the weights when
/// they are `carried`.
fn recipe(manifest: Value, sources: &[(String, String)], tok_file: &str, carried: bool) -> Vec<u8> {
    let upstream: Vec<Value> = sources
        .iter()
        .map(|(path, sha)| {
            let mut u = json!({ "path": path, "sha256": sha });
            match path.as_str() {
                p if p == tok_file => u["to"] = tok_file.into(),
                "model.safetensors" if carried => u["to"] = "weights/model.safetensors".into(),
                _ => {}
            }
            u
        })
        .collect();
    let mut bytes = serde_json::to_vec_pretty(&json!({ "manifest": manifest, "upstream": upstream })).expect("JSON");
    bytes.push(b'\n');
    bytes
}

/// `OUT.recipe.json`, beside the bundle.
pub fn recipe_path(out: &Path) -> PathBuf {
    let name = out.file_name().map_or_else(|| "bundle".into(), |n| n.to_string_lossy().into_owned());
    out.with_file_name(format!("{name}.recipe.json"))
}

/// An empty directory beside `out` the bundle is made in.
fn staging(out: &Path) -> Result<PathBuf> {
    let name = out.file_name().map_or_else(|| "bundle".into(), |n| n.to_string_lossy().into_owned());
    let stage = out.with_file_name(format!(".{name}.import-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("{}: {e}", stage.display()))?;
    Ok(stage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_read_again_must_be_the_bytes_first_read() {
        let root = std::env::temp_dir().join(format!("turbo-import-again-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("tokenizer.json"), b"{}").unwrap();
        let d = Dir::new(&root);
        d.bytes("tokenizer.json").unwrap();
        assert_eq!(d.again("tokenizer.json").unwrap(), b"{}");
        fs::write(root.join("tokenizer.json"), b"{ }").unwrap();
        assert_eq!(d.again("tokenizer.json").unwrap_err(), "tokenizer.json changed while the import read it");
        fs::remove_file(root.join("tokenizer.json")).unwrap();
        assert!(d.again("tokenizer.json").is_err());
        fs::remove_dir_all(&root).unwrap();
    }
}
