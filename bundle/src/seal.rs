//! Putting the bundle together: the upstream files it carries, the
//! `files` list, the manifest, and the check that the core loads it.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use turbo::bundle::{Bundle, sha256_hex};
use turbo::head::Head;
use turbo::manifest::{ClassifierKind, Normalize};
use turbo::mlm::MlmHead;
use turbo::safetensors::{self, Dtype};
use turbo::tokenizer::Tokenizer;

use crate::recipe::Recipe;
use crate::{Result, check_rel};

/// Copy the upstream files the bundle carries from `upstream` into `bundle`.
pub fn stage(recipe: &Recipe, upstream: &Path, bundle: &Path) -> Result<()> {
    stage_named(recipe, upstream, bundle, None)
}

/// As `stage`, copying a local file only when `keep` names its bundle path; `None` copies every local file.
fn stage_named(recipe: &Recipe, upstream: &Path, bundle: &Path, keep: Option<&BTreeSet<String>>) -> Result<()> {
    check_classifier_config(recipe, upstream, keep.is_none())?;
    crate::lookahead::check(recipe, upstream)?;
    crate::deberta::check_profile(recipe, upstream)?;
    crate::rotary::check_profile(recipe, upstream)?;
    for u in &recipe.upstream {
        if let Some(to) = &u.to {
            if keep.is_some_and(|k| !k.contains(to)) {
                continue;
            }
            let bytes = fs::read(upstream.join(&u.path)).map_err(|e| format!("upstream {}: {e}", u.path))?;
            crate::fetch::write_atomic(&bundle.join(to), &bytes)?;
        }
    }
    if let Some(b) = &recipe.bpe_tokenizer
        && keep.is_none_or(|k| k.contains(&b.to))
    {
        let read = |p: &str| fs::read(upstream.join(p)).map_err(|e| format!("upstream {p}: {e}"));
        let merges = String::from_utf8(read(&b.merges)?).map_err(|e| format!("upstream {}: {e}", b.merges))?;
        let bytes = crate::bpe_files::tokenizer_json(&read(&b.vocab)?, &merges, &recipe.manifest)?;
        crate::fetch::write_atomic(&bundle.join(&b.to), &bytes)?;
    }
    // The recipe's own files, each checked against its pinned hash.
    for l in &recipe.local {
        if keep.is_some_and(|k| !k.contains(&l.to)) {
            continue;
        }
        let from = recipe.dir.join(&l.path);
        let bytes = fs::read(&from).map_err(|e| format!("local {}: {e}", from.display()))?;
        let got = sha256_hex(&bytes);
        if got != l.sha256 {
            return Err(format!("local {}: sha256 {got}, the recipe pins {}", l.path, l.sha256));
        }
        crate::fetch::write_atomic(&bundle.join(&l.to), &bytes)?;
    }
    Ok(())
}

/// When the recipe's manifest carries a `classifier` block and `upstream`
/// has `config.json`, verify that `id2label` in `config.json` matches
/// `manifest.classifier.labels` in id order `0..n`.
pub fn check_classifier_config(recipe: &Recipe, upstream: &Path, require_listed: bool) -> Result<()> {
    // QA output columns mean start/end, independent of generic id2label names.
    if recipe.manifest["task"] == "TASK_EXTRACTIVE_QA" {
        return Ok(());
    }
    let Some(c) = recipe.manifest.get("classifier").filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let labels = c["labels"]
        .as_array()
        .ok_or("manifest.classifier.labels: missing or not a list")?
        .iter()
        .enumerate()
        .map(|(i, v)| v.as_str().ok_or_else(|| format!("manifest.classifier.labels[{i}]: not a string")))
        .collect::<Result<Vec<_>>>()?;
    let config_path = upstream.join("config.json");
    let listed = recipe.upstream.iter().any(|u| u.path == "config.json");
    if !config_path.is_file() {
        if require_listed && listed {
            return Err(format!("upstream config.json: {} is missing", config_path.display()));
        }
        return Ok(());
    }
    let cfg = read_json(&config_path)?;
    let Some(id2label) = cfg.get("id2label").and_then(Value::as_object) else {
        return Err("upstream config.json: id2label is missing or not an object".into());
    };
    if id2label.len() != labels.len() {
        return Err(format!(
            "upstream config.json: id2label has {} entries, manifest.classifier.labels has {}",
            id2label.len(),
            labels.len()
        ));
    }
    for (i, &want) in labels.iter().enumerate() {
        let key = i.to_string();
        let Some(got) = id2label.get(&key).and_then(Value::as_str) else {
            return Err(format!("upstream config.json: id2label[{key:?}] is missing or not a string"));
        };
        if got != want {
            return Err(format!(
                "upstream config.json: id2label[{key:?}] is {got:?}, manifest.classifier.labels[{i}] is {want:?}"
            ));
        }
    }
    Ok(())
}

/// Seal a bundle from files already in `bundle`, without running a
/// container. The reference file and its report must already be there,
/// and that report names the image that wrote it. A conversion whose
/// files are absent is left out of the manifest. One whose files are
/// present must bring a report that names the image that produced them.
/// `container` `host` is refused: a vendor tool runs in the pinned
/// image, and a machine without Docker copies a bundle sealed where
/// that image runs. A report is `<file>.report.json`, or `report.json`
/// in the output file's directory when that named report is absent.
/// The named file wins, so two IRs in one directory do not share a
/// receipt. The report is not left in the bundle.
pub fn seal_staged(recipe: &mut Recipe, upstream: &Path, bundle: &Path) -> Result<()> {
    if bundle.join("manifest.json").exists() {
        return Err(format!("{} already holds a bundle; make it into an empty directory", bundle.display()));
    }
    let reference_file = recipe.str_at("/reference/file")?;
    if !bundle.join(reference_file).is_file() {
        return Err(format!(
            "{reference_file} is not in the bundle. The loader checks the reference, and this command does not run \
             the container that writes it: copy the file, and reference/report.json holding its produced_by \
             (including container), from a bundle sealed with the pinned image (docs/npu.md)"
        ));
    }
    let reference_report = find_report(bundle, reference_file).ok_or_else(|| {
        format!(
            "{reference_file}: no report ({reference_file}.report.json, or report.json in its directory). Copy \
             reference.produced_by from a bundle sealed with the pinned image"
        )
    })?;

    let mut manifest = recipe.manifest.clone();
    let mut made = Vec::new();
    let mut drop_names = Vec::new();
    let mut reports = vec![reference_report];
    for c in crate::convert::conversions(recipe)? {
        match staged_outputs(bundle, &c)? {
            Staged::Absent => {
                // The files are what a container run left. An IR that was
                // not produced is omitted, the same as a missing HEF. A
                // partial pair is still an error, from staged_outputs.
                println!("seal: omitted {} ({} is not in the bundle)", c.name, c.file);
                drop_names.push(c.name);
            }
            Staged::Ready(report_path) => {
                let reported: Value = read_json(&report_path)?;
                require_ir_report(&c, &report_path, &reported)?;
                require_hef_report(recipe, &c, &reported)?;
                made.push((c.name.clone(), conversion_produced_by(&reported, &c)?));
                reports.push(report_path);
            }
        }
    }
    let arts = manifest["artifacts"].as_array_mut().ok_or("manifest.artifacts: missing")?;
    arts.retain(|a| a["name"].as_str().is_none_or(|n| !drop_names.iter().any(|d| d == n)));
    recipe.manifest = manifest;

    let reported = read_json(&reports[0])?;
    let container = image_container("reference", reported["container"].as_str())?;
    let produced_by = crate::reference::produced_by(&reported, &container)?;
    for path in &reports {
        fs::remove_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    }

    let keep = named_paths(&recipe.manifest)?;
    stage_named(recipe, upstream, bundle, Some(&keep))?;
    seal(recipe, bundle, produced_by, made)
}

fn read_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|e| format!("{}: {e}", path.display()))
}

enum Staged {
    Absent,
    Ready(std::path::PathBuf),
}

/// Both outputs present, or neither. One of the two is an error.
fn staged_outputs(bundle: &Path, c: &crate::convert::Conversion) -> Result<Staged> {
    let primary = bundle.join(&c.file).is_file();
    let secondary = match &c.file2 {
        Some(f) => bundle.join(f).is_file(),
        None => primary,
    };
    if primary != secondary {
        let missing = match &c.file2 {
            Some(f) if !bundle.join(f).is_file() => f.as_str(),
            _ => c.file.as_str(),
        };
        return Err(format!("{}: {missing} is not in the bundle, and the other output is", c.name));
    }
    if !primary {
        return Ok(Staged::Absent);
    }
    Ok(Staged::Ready(find_report(bundle, &c.file).ok_or_else(|| {
        format!(
            "{}: no report for {} ({}.report.json, or report.json in its directory). Copy the report the container \
             wrote; this command does not run docker",
            c.name, c.file, c.file
        )
    })?))
}

fn find_report(bundle: &Path, file: &str) -> Option<std::path::PathBuf> {
    let path = bundle.join(file);
    // `<file>.report.json` keeps the original suffix: embeddings.xml.report.json.
    // It is this output's own report. `report.json` beside it is the
    // fallback for a directory that holds one conversion, which is how
    // the token-id IR's openvino/report.json is found when
    // model.xml.report.json is absent.
    let mut named = path.clone().into_os_string();
    named.push(".report.json");
    let named = std::path::PathBuf::from(named);
    if named.is_file() {
        return Some(named);
    }
    path.parent().map(|d| d.join("report.json")).filter(|p| p.is_file())
}

/// The strings a script report or a copied produced_by carries.
fn report_strings(name: &str, reported: &Value) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for key in ["settings", "args"] {
        let Some(arr) = reported.get(key).filter(|v| !v.is_null()) else { continue };
        let arr = arr.as_array().ok_or(format!("{name}: the report's {key} is not a list"))?;
        for v in arr {
            out.push(v.as_str().ok_or(format!("{name}: a report {key} entry is not a string"))?.to_owned());
        }
    }
    if out.is_empty() {
        return Err(format!("{name}: the report has no settings or args"));
    }
    Ok(out)
}

fn require_hef_report(recipe: &Recipe, c: &crate::convert::Conversion, reported: &Value) -> Result<()> {
    if c.script != crate::convert::HEF_COMPILE {
        return Ok(());
    }
    let refuse = |field: &str| format!("{}: the HEF report must match the recipe's {field}", c.name);
    if reported["tool"] != "hailo-dataflow-compiler" {
        return Err(refuse("HEF compiler"));
    }
    if reported["container"].as_str() != c.container.as_deref() {
        return Err(refuse("compiler container"));
    }
    let calibration =
        recipe.local.iter().find(|l| l.to == c.inputs[0]).ok_or_else(|| refuse("pinned local calibration file"))?;
    let (args, _) = c.args.as_chunks::<2>();
    let arg = |flag: &str| args.iter().find(|[key, _]| key == flag).map(|[_, value]| value.as_str());
    let list = reported.get("settings").unwrap_or(&reported["args"]);
    let fields = list.as_array().ok_or_else(|| refuse("compiler settings"))?;
    let mut expected_rows: Vec<(&str, Option<&str>)> = vec![
        ("calibration_sha256", Some(calibration.sha256.as_str())),
        ("hw_arch", arg("--target")),
        ("seq", arg("--seq")),
        ("heads", arg("--heads")),
        ("compiler_optimization", Some(arg("--compiler-optimization").unwrap_or("default"))),
    ];
    if recipe.manifest.get("classifier").is_some_and(|v| !v.is_null()) {
        expected_rows.push(("output", Some("classifier_input")));
    }
    // A report from before the setting existed names no level: it is
    // checked only for a HEF whose recipe names one.
    if let Some(level) = arg("--optimization-level") {
        expected_rows.push(("optimization_level", Some(level)));
    }
    for (key, expected) in expected_rows {
        let mut values =
            fields.iter().filter_map(|field| field.as_str()?.split_once('=')).filter(|(name, _)| *name == key);
        if expected.is_none() || values.next().map(|(_, value)| value) != expected || values.next().is_some() {
            return Err(refuse(key));
        }
    }
    Ok(())
}

/// Two OpenVINO IRs in one directory must not share a receipt. The
/// embeddings artifact's report carries `cut=embeddings` and
/// `cut_max_abs_diff`. The token-id IR's report carries neither.
fn require_ir_report(c: &crate::convert::Conversion, report: &Path, reported: &Value) -> Result<()> {
    if c.script != crate::convert::ONNX_TO_OPENVINO_IR {
        return Ok(());
    }
    let fields = report_strings(&c.name, reported)?;
    let embeddings = c.args.iter().any(|a| a == "embeddings");
    let has_cut = fields.iter().any(|s| s == "cut=embeddings");
    let has_diff = fields.iter().any(|s| s.starts_with("cut_max_abs_diff="));
    let path = report.display();
    if embeddings && !(has_cut && has_diff) {
        return Err(format!(
            "{}: {path} is not the embeddings cut. The report needs cut=embeddings and cut_max_abs_diff. This \
             artifact's report is {}.report.json",
            c.name, c.file
        ));
    }
    if !embeddings && (has_cut || has_diff) {
        return Err(format!(
            "{}: {path} is an embeddings cut (it has cut=embeddings or cut_max_abs_diff). The token-id IR's report \
             does not",
            c.name
        ));
    }
    Ok(())
}

/// The image a report names. Absent, empty, or the word `host`, is a
/// refusal: the files were written in a pinned image, or they are not
/// sealed from here.
fn image_container(name: &str, container: Option<&str>) -> Result<String> {
    match container {
        Some(container) if container != "host" && !container.is_empty() => Ok(container.to_owned()),
        _ => Err(format!(
            "{name}: the report has no container. The files were written in a pinned image and the report names \
             that image. A machine without Docker copies a bundle sealed where the image runs"
        )),
    }
}

/// A script report (`tool`, `tool_version`, `settings`) or a finished
/// `produced_by`. The report names the image that ran. `host` is not an
/// image.
fn conversion_produced_by(reported: &Value, c: &crate::convert::Conversion) -> Result<Value> {
    if reported.get("settings").is_some() {
        let container = image_container(&c.name, reported["container"].as_str())?;
        let reproducible = reported["reproducible"]
            .as_bool()
            .ok_or(format!("{}: the report does not say whether the conversion is reproducible", c.name))?;
        return crate::convert::produced_by(reported, &container, c, reproducible);
    }
    // A produced_by copied from a bundle already sealed. Its args stay as
    // that seal wrote them.
    let tool = reported["tool"].as_str().ok_or(format!("{}: the report has no tool", c.name))?;
    let tool_version =
        reported["tool_version"].as_str().ok_or(format!("{}: the report has no tool_version", c.name))?;
    let container = image_container(&c.name, reported["container"].as_str())?;
    let args = reported["args"].as_array().ok_or(format!("{}: the report has no args or settings", c.name))?;
    let mut pb = json!({
        "tool": tool,
        "tool_version": tool_version,
        "container": container,
        "args": args,
        "reproducible": reported["reproducible"].as_bool().ok_or(format!(
            "{}: the report does not say whether the conversion is reproducible",
            c.name
        ))?,
    });
    if !c.from.is_empty() {
        pb["from"] = json!(c.from);
    }
    if !c.inputs.is_empty() {
        pb["inputs"] = json!(c.inputs);
    }
    Ok(pb)
}

/// Every path the manifest names, which is what `files` must list.
pub fn named_paths(manifest: &Value) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    let mut add = |v: &Value, what: &str| -> Result<()> {
        let p = v.as_str().ok_or(format!("manifest.{what}: not a path"))?;
        check_rel(p)?;
        out.insert(p.to_owned());
        Ok(())
    };
    add(&manifest["tokenizer"]["file"], "tokenizer.file")?;
    add(&manifest["reference"]["file"], "reference.file")?;
    if let Some(l) = manifest["model"].get("license_file") {
        add(l, "model.license_file")?;
    }
    if let Some(t) = manifest.pointer("/static_embedding/quality/texts") {
        add(t, "static_embedding.quality.texts")?;
    }
    for (i, a) in manifest["artifacts"].as_array().ok_or("manifest.artifacts: missing")?.iter().enumerate() {
        for f in a["files"].as_array().ok_or(format!("manifest.artifacts[{i}].files: missing"))? {
            add(f, &format!("artifacts[{i}].files"))?;
        }
        for f in a["produced_by"]["inputs"].as_array().into_iter().flatten() {
            add(f, &format!("artifacts[{i}].produced_by.inputs"))?;
        }
    }
    Ok(out)
}

/// Write `manifest.json` for the files now in `bundle`, then verify it.
/// `produced_by` is the reference's, from the run, and `converted` each
/// converted artifact's name and `produced_by`, from its run.
pub fn seal(recipe: &Recipe, bundle: &Path, produced_by: Value, converted: Vec<(String, Value)>) -> Result<()> {
    let mut m = recipe.manifest.clone();
    m["reference"]["produced_by"] = produced_by;
    let made: Vec<String> = converted.iter().map(|(n, _)| n.clone()).collect();
    let want: Vec<String> = crate::convert::conversions(recipe)?.into_iter().map(|c| c.name).collect();
    if made != want {
        return Err(format!("the recipe converts {want:?}, and the runs made {made:?}"));
    }
    for (name, pb) in converted {
        let artifacts = m["artifacts"].as_array_mut().ok_or("manifest.artifacts: missing")?;
        let a = artifacts.iter_mut().find(|a| a["name"] == name.as_str()).ok_or(format!("no artifact {name}"))?;
        a["produced_by"] = pb;
    }
    seal_manifest(m, bundle)
}

/// Fill `files` of manifest `m` for the files now in `bundle`, write it,
/// then verify the bundle.
pub fn seal_manifest(m: Value, bundle: &Path) -> Result<()> {
    write_manifest(&m, bundle, None)?;
    verify(bundle)
}

/// Fill `files` of manifest `m` for the files now in `bundle` and write
/// it. `unwritten` names a file the manifest names that is not written
/// yet, listed as empty: a static bundle's reference, which the tool
/// computes with the bundle's tokenizer, loaded through this manifest.
pub fn write_manifest(m: &Value, bundle: &Path, unwritten: Option<&str>) -> Result<()> {
    let bytes = crate::render::manifest(m, bundle, |m| {
        let mut files = Vec::new();
        for p in named_paths(m)? {
            let bytes = if unwritten == Some(p.as_str()) {
                Vec::new()
            } else {
                fs::read(bundle.join(&p)).map_err(|e| format!("{p}: {e}"))?
            };
            files.push(json!({ "path": p, "size": bytes.len(), "sha256": sha256_hex(&bytes) }));
        }
        Ok(Value::Array(files))
    })?;
    crate::fetch::write_atomic(&bundle.join("manifest.json"), &bytes)
}

/// Check a bundle the way a machine will: loader rules 1 to 5 through the
/// core (the core's tokenizer must give the reference's ids exactly), every
/// listed file by size and hash, nothing unlisted in the directory, and a
/// reference whose vectors are real.
pub fn verify(bundle: &Path) -> Result<()> {
    let b = Bundle::open(bundle).map_err(|e| e.message)?;
    Tokenizer::load(&b).map_err(|e| e.message)?;
    let m = &b.manifest;
    crate::licence::check_recorded(m)?;
    let listed: BTreeSet<String> = m.files.iter().map(|f| f.path.clone()).collect();
    for p in &listed {
        b.read_verified(p).map_err(|e| e.message)?;
    }
    for p in walk(bundle, bundle)? {
        if p != "manifest.json" && !listed.contains(&p) {
            return Err(format!("{p} is in the bundle directory but not in files"));
        }
    }

    if m.qa.is_some() {
        return crate::qa::verify(bundle, &b);
    }
    let bytes = b.read_verified(&m.reference.file).map_err(|e| e.message)?;
    let st = safetensors::File::parse(&m.reference.file, &bytes).map_err(|e| e.message)?;
    if m.task == "TASK_RERANK" {
        Head::load(&b).map_err(|e| e.message)?;
        let scores = st.get("scores", Dtype::F32, 2).map_err(|e| e.message)?;
        if scores.shape != [m.reference.cases.len() as u64, 1] || scores.f32s().iter().any(|v| !v.is_finite()) {
            return Err("reference.scores: expected finite [pairs, 1] relevance logits".into());
        }
        return Ok(());
    }
    let emb = st.get("embeddings", Dtype::F32, 2).map_err(|e| e.message)?;
    let embed = m.embed();
    let (n, dim) = (m.reference.cases.len(), embed.dim as usize);
    if emb.shape != [n as u64, dim as u64] {
        return Err(format!("{}: embeddings are {:?}, not [{n}, {dim}]", m.reference.file, emb.shape));
    }
    let values = emb.f32s();
    // A static model's text of no tokens is the zero vector, and an F16
    // table's vectors are rounded to F16 after they are normalized.
    let is_static = m.static_embedding.is_some();
    let tolerance = if is_static { 2e-3 } else { 1e-4 };
    for (i, row) in values.chunks_exact(dim).enumerate() {
        let norm = row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        if !row.iter().all(|v| v.is_finite()) || (norm == 0.0 && !is_static) {
            return Err(format!("{}: case {i} has no real vector", m.reference.file));
        }
        if embed.normalize == Normalize::L2 && norm != 0.0 && (norm - 1.0).abs() > tolerance {
            return Err(format!("{}: case {i} has norm {norm}, and the bundle says NORMALIZE_L2", m.reference.file));
        }
    }
    if m.embed().sparse.is_some() {
        // The learned sparse output's head loads the way a classifier's
        // does; a bundle whose declaration the weights cannot serve is
        // refused here, at seal, with the tensor named.
        MlmHead::load(&b).map_err(|e| e.message)?;
    }
    if let Some(c) = &m.classifier {
        Head::load(&b).map_err(|e| e.message)?;
        let logits = st.get("logits", Dtype::F32, 2).map_err(|e| e.message)?;
        let want_rows = match c.kind {
            ClassifierKind::Sequence => n as u64,
            ClassifierKind::Token => {
                let lengths = st.get("lengths", Dtype::I32, 1).map_err(|e| e.message)?;
                lengths.i32s().into_iter().map(|l| l.max(0) as u64).sum()
            }
        };
        let want_cols = c.labels.len() as u64;
        if logits.shape != [want_rows, want_cols] {
            return Err(format!("{}: logits are {:?}, not [{want_rows}, {want_cols}]", m.reference.file, logits.shape));
        }
        if !logits.f32s().iter().all(|v| v.is_finite()) {
            return Err(format!("{}: logits contain non-finite values", m.reference.file));
        }
    }
    Ok(())
}

fn walk(root: &Path, dir: &Path) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = e.map_err(|e| e.to_string())?.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.is_dir() {
            out.extend(walk(root, &path)?);
        } else {
            let rel = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            out.push(rel);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod test {
    use super::*;

    fn dslim() -> (Recipe, crate::convert::Conversion) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes/dslim-bert-base-ner-hailo.json");
        let recipe = Recipe::load(&path).unwrap();
        let hef = crate::convert::conversions(&recipe)
            .unwrap()
            .into_iter()
            .find(|c| c.script == crate::convert::HEF_COMPILE)
            .unwrap();
        (recipe, hef)
    }

    fn report(recipe: &Recipe, c: &crate::convert::Conversion, output: &str) -> Value {
        let calibration = &recipe.local.iter().find(|l| l.to == c.inputs[0]).unwrap().sha256;
        let (pairs, _) = c.args.as_chunks::<2>();
        let arg = |flag: &str| pairs.iter().find(|[k, _]| k == flag).map(|[_, v]| v.as_str());
        json!({
            "tool": "hailo-dataflow-compiler",
            "container": c.container,
            "settings": [
                format!("calibration_sha256={calibration}"),
                format!("hw_arch={}", arg("--target").unwrap()),
                format!("seq={}", arg("--seq").unwrap()),
                format!("heads={}", arg("--heads").unwrap()),
                format!("compiler_optimization={}", arg("--compiler-optimization").unwrap_or("default")),
                format!("output={output}"),
            ],
        })
    }

    #[test]
    fn a_classifier_hef_must_stop_at_the_classifier_input() {
        let (recipe, hef) = dslim();
        let refused = require_hef_report(&recipe, &hef, &report(&recipe, &hef, "export")).unwrap_err();
        assert!(refused.contains("output"), "{refused}");
        require_hef_report(&recipe, &hef, &report(&recipe, &hef, "classifier_input")).unwrap();
    }

    #[test]
    fn a_hef_whose_recipe_names_a_level_must_report_it() {
        let (recipe, mut hef) = dslim();
        hef.args.extend(["--optimization-level".into(), "2".into()]);
        let mut r = report(&recipe, &hef, "classifier_input");
        let refused = require_hef_report(&recipe, &hef, &r).unwrap_err();
        assert!(refused.contains("optimization_level"), "{refused}");
        r["settings"].as_array_mut().unwrap().push(json!("optimization_level=0"));
        let refused = require_hef_report(&recipe, &hef, &r).unwrap_err();
        assert!(refused.contains("optimization_level"), "{refused}");
        *r["settings"].as_array_mut().unwrap().last_mut().unwrap() = json!("optimization_level=2");
        require_hef_report(&recipe, &hef, &r).unwrap();
    }

    #[test]
    fn a_hef_without_a_classifier_may_export() {
        let (mut recipe, hef) = dslim();
        recipe.manifest["classifier"] = Value::Null;
        require_hef_report(&recipe, &hef, &report(&recipe, &hef, "export")).unwrap();
    }
}
