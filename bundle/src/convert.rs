//! Artifacts the bundle makes from another one, or from an upstream file
//! it does not carry:
//!
//! - the F16 ONNX file, from the upstream F32 export, for the reference
//!   programs that build F16 only from a strongly typed graph (TensorRT's
//!   trtexec from 10 on), in the reference container the recipe pins;
//! - a HEF for a Hailo device, compiled from the upstream F32 export by
//!   Hailo's Dataflow Compiler (bundle/hailo), in the container the
//!   artifact's `produced_by.container` pins, calibrated on the files its
//!   `produced_by.inputs` names;
//! - the raw weights as safetensors, from an upstream PyTorch checkpoint
//!   (`pytorch_model.bin`) for a model that ships no safetensors file, in
//!   the reference container: every tensor as stored, a tied key with its
//!   own bytes, and nothing else but the tied aliases the recipe leaves
//!   out;
//! - a static-shape OpenVINO IR (two files, the xml then its weights)
//!   from the upstream F32 export, for the npu backend, in the reference
//!   container: the Intel NPU driver's compiler builds the graph from it
//!   on the machine, and the library links no OpenVINO (docs/npu.md).
//!
//! Each runs with no network, twice. The library never reads the ONNX
//! files or the checkpoint; it loads the HEF, the IR and the safetensors.
//! In the recipe an F16 file's and an IR's `produced_by` names only
//! `from`, with optional `calibration` for an embeddings IR. A HEF names `from`,
//! `container` and `inputs`, and may name `compiler_optimization`, `a16`
//! and `outliers`, and the weights' names `upstream` (the checkpoint's
//! upstream path, fetched and not carried) and may name `dtype`,
//! `container` and `tied_left_out` (tied aliases the bundle never reads,
//! left out). The rest comes from the run: what the container reports, the
//! container itself, the files and settings, and whether a second run gave
//! the same bytes.

use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::{Value, json};

use crate::recipe::Recipe;
use crate::reference::{current_user, present, scratch};
use crate::{Result, check_rel};

/// The script in the reference image that makes an F16 ONNX file.
pub const ONNX_F16: &str = "/onnx_f16.py";

/// The script in the Dataflow Compiler image that makes a HEF.
pub const HEF_COMPILE: &str = "/hef_compile.py";

/// The layer kinds `produced_by.a16` may name: hef_compile.py's A16_KINDS.
pub const A16_KINDS: [&str; 6] = ["ew_add", "normalization", "layer_normalization", "softmax", "matmul", "conv"];

/// The script in the reference image that writes a PyTorch checkpoint's
/// tensors as a safetensors file.
pub const BIN_TO_SAFETENSORS: &str = "/bin_to_safetensors.py";

/// The script in the reference image that converts the export to a
/// static-shape OpenVINO IR for the npu backend.
pub const ONNX_TO_OPENVINO_IR: &str = "/onnx_to_openvino_ir.py";

/// One artifact to make: its name, its file (and for an OpenVINO IR a
/// second, the weights beside the xml), the file it is made from (a
/// bundle file, or an upstream file the bundle does not carry) and that
/// artifact's name (empty for an upstream file), the script that makes
/// it, the pinned container it runs in (None: the reference container),
/// the bundle files it reads besides, and the arguments that follow the
/// files.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversion {
    pub name: String,
    pub file: String,
    pub file2: Option<String>,
    pub from: String,
    pub from_file: String,
    /// The source is `from_file` in the upstream directory, not the bundle.
    pub from_upstream: bool,
    pub script: &'static str,
    pub container: Option<String>,
    pub inputs: Vec<String>,
    pub args: Vec<String>,
}

fn one_file(a: &Value, name: &str) -> Result<String> {
    let Some([f]) = a["files"].as_array().map(Vec::as_slice) else {
        return Err(format!("artifact {name}: a converted artifact is one file"));
    };
    let f = f.as_str().ok_or(format!("artifact {name}: files are not paths"))?;
    check_rel(f)?;
    Ok(f.to_owned())
}

fn two_files(a: &Value, name: &str) -> Result<(String, String)> {
    let Some([x, w]) = a["files"].as_array().map(Vec::as_slice) else {
        return Err(format!("artifact {name}: an OpenVINO IR is two files, the xml then its weights"));
    };
    let x = x.as_str().ok_or(format!("artifact {name}: files are not paths"))?;
    let w = w.as_str().ok_or(format!("artifact {name}: files are not paths"))?;
    check_rel(x)?;
    check_rel(w)?;
    Ok((x.to_owned(), w.to_owned()))
}

/// A FORMAT_ONNX source's graph: its first file, the others being the
/// graph's external data beside it, which the converters read from the
/// bundle where they are staged.
fn graph_file(a: &Value, name: &str) -> Result<String> {
    let Some([f, ..]) = a["files"].as_array().map(Vec::as_slice) else {
        return Err(format!("artifact {name}: a source artifact has files"));
    };
    let f = f.as_str().ok_or(format!("artifact {name}: files are not paths"))?;
    check_rel(f)?;
    Ok(f.to_owned())
}

/// The recipe's artifacts with a `produced_by`, each one the tool can
/// make: a FORMAT_ONNX file in DTYPE_F16, a static-shape
/// FORMAT_OPENVINO_IR in DTYPE_F16, or a FORMAT_HEF in DTYPE_I8 from
/// INPUT_EMBEDDINGS, each from a FORMAT_ONNX file with no compute_dtype
/// that starts at INPUT_TOKEN_IDS (the upstream export); or
/// FORMAT_SAFETENSORS raw weights from an upstream PyTorch checkpoint
/// the recipe fetches and the bundle does not carry. Anything else is
/// refused, before anything runs.
pub fn conversions(recipe: &Recipe) -> Result<Vec<Conversion>> {
    let artifacts = recipe.manifest["artifacts"].as_array().ok_or("manifest.artifacts: missing")?;
    let mut out = Vec::new();
    for a in artifacts {
        let Some(pb) = a.get("produced_by") else { continue };
        let name = a["name"].as_str().ok_or("an artifact has no name")?;
        let mut keys: Vec<&str> = pb.as_object().map(|o| o.keys().map(String::as_str).collect()).unwrap_or_default();
        keys.sort_unstable();
        let (hef, weights) = (a["format"] == "FORMAT_HEF", a["format"] == "FORMAT_SAFETENSORS");
        if hef {
            keys.retain(|k| !["compiler_optimization", "a16", "outliers"].contains(k));
        } else if a["format"] == "FORMAT_OPENVINO_IR" && a["graph_input"] == "INPUT_EMBEDDINGS" {
            keys.retain(|k| *k != "calibration");
        } else if weights {
            keys.retain(|k| !["dtype", "container", "tied_left_out"].contains(k));
        }
        let (named, names) = if hef {
            (
                &["container", "from", "inputs"][..],
                "from, container and inputs, and optionally compiler_optimization, a16 and outliers",
            )
        } else if weights {
            (&["upstream"][..], "upstream, and optionally dtype, container and tied_left_out")
        } else {
            (&["from"][..], "only from")
        };
        if keys != named {
            return Err(format!(
                "artifact {name}: the recipe's produced_by names {names}; the rest comes from the run, not {keys:?}"
            ));
        }
        if weights {
            out.push(weights_conversion(recipe, a, name, pb)?);
            continue;
        }
        let from = pb["from"].as_str().ok_or(format!("artifact {name}: produced_by.from is not a name"))?;
        let src = artifacts
            .iter()
            .find(|s| s["name"] == from)
            .ok_or(format!("artifact {name}: produced_by.from names no artifact {from:?}"))?;
        let upstream_export = src["format"] == "FORMAT_ONNX"
            && src.get("compute_dtype").is_none()
            && src["graph_input"] == "INPUT_TOKEN_IDS";
        let from_file = graph_file(src, from)?;
        if !hef {
            if a["format"] == "FORMAT_OPENVINO_IR" {
                out.push(ir_conversion(recipe, a, name, from, from_file, upstream_export)?);
                continue;
            }
            if !(a["format"] == "FORMAT_ONNX" && a["compute_dtype"] == "DTYPE_F16" && upstream_export) {
                return Err(format!(
                    "artifact {name}: the bundle tool makes only a DTYPE_F16 FORMAT_ONNX file, a static-shape \
                     DTYPE_F16 FORMAT_OPENVINO_IR, or a FORMAT_HEF from the FORMAT_ONNX export with no \
                     compute_dtype"
                ));
            }
            out.push(Conversion {
                name: name.to_owned(),
                file: one_file(a, name)?,
                file2: None,
                from: from.to_owned(),
                from_file,
                from_upstream: false,
                script: ONNX_F16,
                container: None,
                inputs: Vec::new(),
                args: Vec::new(),
            });
            continue;
        }
        out.push(hef_conversion(recipe, a, name, pb, from, from_file, upstream_export)?);
    }
    Ok(out)
}

/// A FORMAT_SAFETENSORS artifact written from an upstream PyTorch
/// checkpoint: `produced_by.upstream` is the checkpoint's path in the
/// recipe's upstream list, fetched (so pinned or hashed) and not carried
/// (no `to`); the tensors come out as stored, in `produced_by.container`
/// or the reference container.
fn weights_conversion(recipe: &Recipe, a: &Value, name: &str, pb: &Value) -> Result<Conversion> {
    let refuse = |why: &str| format!("artifact {name}: {why}");
    let path = pb["upstream"].as_str().ok_or(refuse("produced_by.upstream is not a path"))?;
    check_rel(path)?;
    let u = recipe
        .upstream
        .iter()
        .find(|u| u.path == path)
        .ok_or(refuse(&format!("produced_by.upstream {path:?} is not in the recipe's upstream files")))?;
    if u.to.is_some() {
        return Err(refuse("the checkpoint the weights are written from is not carried: its upstream entry has no to"));
    }
    if a.get("compute_dtype").is_some() || a["graph_input"] != "INPUT_TOKEN_IDS" {
        return Err(refuse("raw weights have no compute_dtype and start at INPUT_TOKEN_IDS"));
    }
    let container = match pb.get("container") {
        None => None,
        Some(v) => {
            let c = v.as_str().ok_or(refuse("produced_by.container is not a string"))?;
            crate::reference::check_pinned(c)?;
            Some(c.to_owned())
        }
    };
    let mut args = match pb.get("dtype") {
        None => Vec::new(),
        Some(d) if d.as_str() == Some("DTYPE_F32") => vec!["float32".to_owned()],
        Some(d) => {
            return Err(refuse(&format!("produced_by.dtype {d} is not DTYPE_F32, the one cast the conversion makes")));
        }
    };
    let left_out = tied_left_out(a, pb).map_err(|e| refuse(&e))?;
    if !left_out.is_empty() && path.ends_with(".safetensors") {
        return Err(refuse("produced_by.tied_left_out names tied keys, which a safetensors file does not hold"));
    }
    args.extend(left_out.into_iter().map(|k| format!("tied_left_out={k}")));
    Ok(Conversion {
        name: name.to_owned(),
        file: one_file(a, name)?,
        file2: None,
        from: String::new(),
        from_file: path.to_owned(),
        from_upstream: true,
        script: BIN_TO_SAFETENSORS,
        container,
        inputs: Vec::new(),
        args,
    })
}

/// `produced_by.tied_left_out`: keys of the checkpoint tied to another
/// key (one storage), which the weights leave out rather than write with
/// their own copy of its bytes, as `turbo-bundle import` leaves out an
/// alias the bundle never reads. Distinct names, none of them one
/// `tensor_names` reads; bin_to_safetensors.py checks that each is tied
/// to a key it writes.
fn tied_left_out(a: &Value, pb: &Value) -> Result<Vec<String>> {
    let Some(v) = pb.get("tied_left_out") else { return Ok(Vec::new()) };
    let list = "produced_by.tied_left_out is a list of tensor names";
    let mut out: Vec<String> = Vec::new();
    for n in v.as_array().filter(|n| !n.is_empty()).ok_or(list)? {
        let n = n.as_str().filter(|n| !n.is_empty()).ok_or(list)?;
        if out.iter().any(|k| k == n) {
            return Err(format!("produced_by.tied_left_out names {n} twice"));
        }
        if a["tensor_names"].as_object().is_some_and(|t| t.values().any(|p| crate::import::covers(p, n))) {
            return Err(format!("produced_by.tied_left_out names {n}, which tensor_names reads"));
        }
        out.push(n.to_owned());
    }
    Ok(out)
}

/// An embeddings cut names its staged calibration file. Older recipes
/// leave it implicit when they have exactly one local JSONL.
fn calibration_texts(recipe: &Recipe, named: Option<&Value>) -> Result<String> {
    let paths: Vec<&str> = recipe.local.iter().filter(|l| l.to.ends_with(".jsonl")).map(|l| l.to.as_str()).collect();
    if let Some(value) = named {
        return value
            .as_str()
            .filter(|p| paths.contains(p))
            .map(str::to_owned)
            .ok_or_else(|| "an embeddings cut must name a staged local calibration jsonl".into());
    }
    match paths.as_slice() {
        [p] => Ok((*p).to_owned()),
        _ => Err("an embeddings cut needs the recipe's one local calibration jsonl".into()),
    }
}

/// A FORMAT_OPENVINO_IR artifact for the npu backend: DTYPE_F16, static
/// shapes (fixed_seq and fixed_batch given, because the NPU driver's
/// compiler takes no dynamic IR), from INPUT_TOKEN_IDS or from
/// INPUT_EMBEDDINGS to OUTPUT_HIDDEN_STATES, converted from the upstream
/// export in the reference container by onnx_to_openvino_ir.py
/// (docs/npu.md). The embeddings cut passes `--cut embeddings`, the
/// architecture's head count, the tokenizer, and the calibration texts.
fn ir_conversion(
    recipe: &Recipe,
    a: &Value,
    name: &str,
    from: &str,
    from_file: String,
    upstream_export: bool,
) -> Result<Conversion> {
    let refuse = |why: &str| format!("artifact {name}: {why}");
    if !upstream_export {
        return Err(refuse("an OpenVINO IR is converted from the FORMAT_ONNX export with no compute_dtype"));
    }
    let embeddings = a["graph_input"] == "INPUT_EMBEDDINGS";
    if a["compute_dtype"] != "DTYPE_F16"
        || a["graph_output"] != "OUTPUT_HIDDEN_STATES"
        || (!embeddings && a["graph_input"] != "INPUT_TOKEN_IDS")
    {
        return Err(refuse(
            "the bundle tool converts a DTYPE_F16 OpenVINO IR from INPUT_TOKEN_IDS or INPUT_EMBEDDINGS to \
             OUTPUT_HIDDEN_STATES",
        ));
    }
    if embeddings && a["host_weights"].as_str().filter(|s| !s.is_empty()).is_none() {
        return Err(refuse("an INPUT_EMBEDDINGS OpenVINO IR names its host_weights"));
    }
    let heads = match embeddings {
        true => recipe.manifest["architecture"]["heads"]
            .as_u64()
            .filter(|&h| h > 0)
            .ok_or(refuse("an embeddings cut needs manifest.architecture.heads"))?,
        false => 0,
    };
    let pos_u64 = |k: &str, why: &str| a[k].as_u64().filter(|&n| n > 0).ok_or_else(|| refuse(why));
    let seq = pos_u64("fixed_seq", "the NPU compiles static shapes: an OpenVINO IR gives fixed_seq")?;
    let batch = pos_u64("fixed_batch", "the NPU compiles static shapes: an OpenVINO IR gives fixed_batch")?;
    let (xml, weights) = two_files(a, name)?;
    // 11 is what the Arrow Lake compiler reports as
    // maxOVOpsetVersionSupported. The script's default is the same cap.
    let mut args =
        vec!["--seq".into(), seq.to_string(), "--batch".into(), batch.to_string(), "--max-opset".into(), "11".into()];
    if embeddings {
        let tokenizer = recipe.str_at("/tokenizer/file")?;
        let calibration = calibration_texts(recipe, a["produced_by"].get("calibration")).map_err(|e| refuse(&e))?;
        // The container sees the staged bundle at /bundle.
        args.extend([
            "--cut".into(),
            "embeddings".into(),
            "--heads".into(),
            heads.to_string(),
            "--tokenizer".into(),
            format!("/bundle/{tokenizer}"),
            "--calibration".into(),
            format!("/bundle/{calibration}"),
        ]);
    }
    Ok(Conversion {
        name: name.to_owned(),
        file: xml,
        file2: Some(weights),
        from: from.to_owned(),
        from_file,
        from_upstream: false,
        script: ONNX_TO_OPENVINO_IR,
        container: None,
        inputs: Vec::new(),
        args,
    })
}

/// A FORMAT_HEF artifact: DTYPE_I8, from INPUT_EMBEDDINGS to
/// OUTPUT_HIDDEN_STATES, for one target at a fixed frame of fixed_seq
/// tokens and one row, compiled in a pinned container on one file of
/// calibration texts. `produced_by.compiler_optimization` "max" has the
/// compiler search for the fastest allocation of the graph on the device
/// instead of the first that fits. `produced_by.a16` lists layer kinds the
/// compiler keeps at 16-bit activations and weights (`ew_add`,
/// `normalization`, `layer_normalization`, `softmax`, `matmul`, `conv`).
/// `produced_by.outliers` "split" gives the few loudest neurons of each
/// feed-forward block layers of their own, at 16 bits, so that they do not
/// set the 8-bit ranges of the others (bundle/hailo/outliers.py).
fn hef_conversion(
    recipe: &Recipe,
    a: &Value,
    name: &str,
    pb: &Value,
    from: &str,
    from_file: String,
    upstream_export: bool,
) -> Result<Conversion> {
    let refuse = |why: &str| format!("artifact {name}: {why}");
    if !upstream_export {
        return Err(refuse("a HEF is compiled from the FORMAT_ONNX export with no compute_dtype"));
    }
    if a["compute_dtype"] != "DTYPE_I8"
        || a["graph_input"] != "INPUT_EMBEDDINGS"
        || a["graph_output"] != "OUTPUT_HIDDEN_STATES"
    {
        return Err(refuse("the bundle tool compiles a DTYPE_I8 HEF from INPUT_EMBEDDINGS to OUTPUT_HIDDEN_STATES"));
    }
    let target = a["target"].as_str().filter(|t| !t.is_empty()).ok_or(refuse("a HEF names its target"))?;
    let seq = a["fixed_seq"].as_u64().filter(|&s| s > 0).ok_or(refuse("a HEF gives fixed_seq"))?;
    if a["fixed_batch"].as_u64() != Some(1) {
        return Err(refuse("the bundle tool compiles a HEF of one row a frame: fixed_batch 1"));
    }
    let container = pb["container"].as_str().ok_or(refuse("produced_by.container is not a string"))?;
    crate::reference::check_pinned(container)?;
    let Some([f]) = pb["inputs"].as_array().map(Vec::as_slice) else {
        return Err(refuse("produced_by.inputs is the one file of calibration texts"));
    };
    let f = f.as_str().ok_or(refuse("produced_by.inputs are not paths"))?;
    check_rel(f)?;
    let inputs = vec![f.to_owned()];
    let heads = recipe.manifest["architecture"]["heads"].as_u64().ok_or("manifest.architecture.heads: missing")?;
    let tokenizer = recipe.str_at("/tokenizer/file")?;
    let optimization = match pb.get("compiler_optimization") {
        None => None,
        Some(v) if v == "max" => Some("max"),
        Some(v) => return Err(refuse(&format!("produced_by.compiler_optimization is \"max\" or absent, not {v}"))),
    };
    let a16 = match pb.get("a16") {
        None => None,
        Some(v) => {
            let kinds: Option<Vec<&str>> = v.as_array().map(|l| l.iter().filter_map(Value::as_str).collect());
            match kinds {
                Some(k)
                    if !k.is_empty()
                        && k.len() == v.as_array().unwrap().len()
                        && k.iter().all(|k| A16_KINDS.contains(k))
                        && k.iter().enumerate().all(|(i, x)| !k[..i].contains(x)) =>
                {
                    Some(k.join(","))
                }
                _ => {
                    return Err(refuse(&format!(
                        "produced_by.a16 lists distinct layer kinds of {}, not {v}",
                        A16_KINDS.join(", ")
                    )));
                }
            }
        }
    };
    let outliers = match pb.get("outliers") {
        None => None,
        Some(v) if v == "split" => Some("split"),
        Some(v) => return Err(refuse(&format!("produced_by.outliers is \"split\" or absent, not {v}"))),
    };
    let mut args = vec![
        "--tokenizer".into(),
        format!("/bundle/{tokenizer}"),
        "--calibration".into(),
        format!("/bundle/{}", inputs[0]),
        "--target".into(),
        target.to_owned(),
        "--seq".into(),
        seq.to_string(),
        "--heads".into(),
        heads.to_string(),
    ];
    if let Some(o) = optimization {
        args.extend(["--compiler-optimization".into(), o.into()]);
    }
    if let Some(k) = a16 {
        args.extend(["--a16".into(), k]);
    }
    if let Some(o) = outliers {
        args.extend(["--outliers".into(), o.into()]);
    }
    Ok(Conversion {
        name: name.to_owned(),
        file: one_file(a, name)?,
        file2: None,
        from: from.to_owned(),
        from_file,
        from_upstream: false,
        script: HEF_COMPILE,
        container: Some(container.to_owned()),
        args,
        inputs,
    })
}

/// A converted artifact's `produced_by`: what the container says ran, the
/// container, the artifact it came from, the files and settings, and
/// whether two runs gave identical bytes.
pub fn produced_by(reported: &Value, container: &str, c: &Conversion, reproducible: bool) -> Result<Value> {
    let s = |k: &str| reported[k].as_str().map(str::to_owned).ok_or(format!("{}: the run reported no {k}", c.name));
    let settings = reported["settings"].as_array().ok_or(format!("{}: the run reported no settings", c.name))?;
    let mut args = vec![Value::from(c.from_file.clone()), Value::from(c.file.clone())];
    if let Some(f2) = &c.file2 {
        args.push(Value::from(f2.clone()));
    }
    for v in settings {
        args.push(Value::from(v.as_str().ok_or(format!("{}: a setting is not a string", c.name))?));
    }
    let mut pb = json!({
        "tool": s("tool")?,
        "tool_version": s("tool_version")?,
        "container": container,
        "args": args,
        "reproducible": reproducible,
    });
    if !c.from.is_empty() {
        pb["from"] = json!(c.from);
    }
    if !c.inputs.is_empty() {
        pb["inputs"] = json!(c.inputs);
    }
    Ok(pb)
}

/// Make each converted artifact in `bundle` from the staged file it
/// comes from, or from the upstream file in `upstream`, in the reference
/// container, twice. Returns each one's name and `produced_by`.
pub fn run(recipe: &Recipe, upstream: &Path, bundle: &Path) -> Result<Vec<(String, Value)>> {
    let todo = conversions(recipe)?;
    if todo.is_empty() {
        return Ok(Vec::new());
    }
    let reference = recipe.str_at("/reference/produced_by/container")?;
    let abs = |p: &Path| fs::canonicalize(p).map_err(|e| format!("{}: {e}", p.display()));
    let mut out = Vec::new();
    for c in &todo {
        let container = c.container.as_deref().unwrap_or(reference);
        let image = present(container)?;
        let work = scratch(bundle)?;
        let mut bytes = Vec::new();
        let mut bytes2 = Vec::new();
        let mut reported = Value::Null;
        for run in ["a", "b"] {
            let mut cmd = Command::new("docker");
            cmd.args(["run", "--rm", "--network", "none", "--mount"])
                .arg(format!("type=bind,src={},dst=/bundle,readonly", abs(bundle)?.display()))
                .arg("--mount")
                .arg(format!("type=bind,src={},dst=/work", abs(&work)?.display()));
            if c.from_upstream {
                cmd.arg("--mount").arg(format!("type=bind,src={},dst=/model,readonly", abs(upstream)?.display()));
            }
            if let Some(user) = current_user() {
                cmd.args(["--user", &user]);
            }
            let source = format!("{}/{}", if c.from_upstream { "/model" } else { "/bundle" }, c.from_file);
            cmd.args(["--entrypoint", "python"]).arg(&image).arg(c.script).arg(source).arg(format!("/work/{run}.out"));
            if c.file2.is_some() {
                cmd.arg(format!("/work/{run}.out2"));
            }
            cmd.arg(format!("/work/{run}.json")).args(&c.args);
            let o = cmd.output().map_err(|e| format!("docker: {e}"))?;
            if !o.status.success() {
                return Err(format!(
                    "making {} in {container} failed (an image built before {} was added to it needs \
                     building again, bundle/README.md):\n{}{}",
                    c.name,
                    c.script,
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr)
                ));
            }
            bytes.push(fs::read(work.join(format!("{run}.out"))).map_err(|e| format!("{}: {e}", c.name))?);
            if c.file2.is_some() {
                bytes2.push(fs::read(work.join(format!("{run}.out2"))).map_err(|e| format!("{}: {e}", c.name))?);
            }
            reported = serde_json::from_slice(
                &fs::read(work.join(format!("{run}.json"))).map_err(|e| format!("{}: {e}", c.name))?,
            )
            .map_err(|e| format!("{}: produced_by output: {e}", c.name))?;
        }
        let _ = fs::remove_dir_all(&work);
        crate::fetch::write_atomic(&bundle.join(&c.file), &bytes[0])?;
        if let Some(f2) = &c.file2 {
            crate::fetch::write_atomic(&bundle.join(f2), &bytes2[0])?;
        }
        let reproducible = bytes[0] == bytes[1] && bytes2.first() == bytes2.get(1);
        out.push((c.name.clone(), produced_by(&reported, container, c, reproducible)?));
    }
    Ok(out)
}
