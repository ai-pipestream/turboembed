use super::*;

/// The files a host IR conversion leaves, plus a reference copied from a
/// bundle the pinned image already sealed. No container is run.
fn staged_ir(dir: &Path) -> (Recipe, PathBuf, PathBuf) {
    let recipe = tiny_recipe(dir);
    let r = Recipe::load(&recipe).unwrap();
    let bundle = dir.join("bundle");
    fs::create_dir_all(bundle.join("openvino")).unwrap();
    fs::write(bundle.join("openvino/model.xml"), b"<ir>").unwrap();
    fs::write(bundle.join("openvino/model.bin"), b"<weights>").unwrap();
    fs::write(bundle.join("openvino/report.json"), serde_json::to_vec(&reported_ir()).unwrap()).unwrap();
    fs::create_dir_all(bundle.join("reference")).unwrap();
    fs::copy(
        root().join("testdata/tiny-bert-reference/reference.safetensors"),
        bundle.join("reference/reference.safetensors"),
    )
    .unwrap();
    let container = r.str_at("/reference/produced_by/container").unwrap();
    fs::write(
        bundle.join("reference/report.json"),
        serde_json::to_vec(&json!({
            "tool": "sentence-transformers",
            "tool_version": "6.1.0",
            "container": container,
            "args": ["--device", "cpu"]
        }))
        .unwrap(),
    )
    .unwrap();
    let upstream = upstream(dir);
    (r, upstream, bundle)
}

#[test]
fn a_staged_ir_seals_from_the_image_the_report_names() {
    let d = scratch("staged-ir");
    let (mut r, upstream, bundle) = staged_ir(&d);
    seal::seal_staged(&mut r, &upstream, &bundle).expect("sealed from the staged IR");
    let m: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let names: Vec<&str> = m["artifacts"].as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["weights-f32", "onnx-f32", "openvino-f16"], "the conversions that were not staged are omitted");
    let ir = m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == "openvino-f16").unwrap();
    assert_eq!(ir["produced_by"]["container"], CONTAINER);
    assert_eq!(ir["produced_by"]["reproducible"], json!(true));
    assert_eq!(ir["produced_by"]["tool"], "openvino.save_model");
    assert_eq!(
        ir["produced_by"]["args"],
        json!([
            "onnx/model.onnx",
            "openvino/model.xml",
            "openvino/model.bin",
            "seq=128",
            "batch=1",
            "max_opset=11",
            "compress_to_fp16=True",
            "output_precision=FP16"
        ])
    );
    let paths: Vec<&str> = m["files"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap()).collect();
    assert!(!paths.iter().any(|p| p.starts_with("calibration/")), "no staged HEF needs calibration texts");
    assert!(!bundle.join("openvino/report.json").exists(), "the report is not a bundle file");
    assert!(!bundle.join("reference/report.json").exists());
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_staged_ir_refuses_a_host_container() {
    let d = scratch("staged-ir-host");
    let (mut r, upstream, bundle) = staged_ir(&d);
    let mut report: Value = serde_json::from_slice(&fs::read(bundle.join("openvino/report.json")).unwrap()).unwrap();
    report["container"] = json!("host");
    fs::write(bundle.join("openvino/report.json"), serde_json::to_vec(&report).unwrap()).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("openvino-f16") && e.contains("no container"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_staged_reference_refuses_a_host_container() {
    let d = scratch("staged-ref-host");
    let (mut r, upstream, bundle) = staged_ir(&d);
    let mut report: Value = serde_json::from_slice(&fs::read(bundle.join("reference/report.json")).unwrap()).unwrap();
    report["container"] = json!("host");
    fs::write(bundle.join("reference/report.json"), serde_json::to_vec(&report).unwrap()).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("reference") && e.contains("no container"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_staged_ir_refuses_a_report_that_omits_reproducible() {
    let d = scratch("staged-ir-repro");
    let (mut r, upstream, bundle) = staged_ir(&d);
    let mut report: Value = serde_json::from_slice(&fs::read(bundle.join("openvino/report.json")).unwrap()).unwrap();
    report.as_object_mut().unwrap().remove("reproducible");
    fs::write(bundle.join("openvino/report.json"), serde_json::to_vec(&report).unwrap()).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("reproducible"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

/// What the embeddings cut reports, in the form onnx_to_openvino_ir.py writes it.
fn reported_embeddings() -> Value {
    json!({
        "tool": "openvino.save_model",
        "tool_version": "2026.3.0",
        "container": CONTAINER,
        "reproducible": true,
        "settings": [
            "seq=128",
            "batch=1",
            "max_opset=11",
            "compress_to_fp16=True",
            "output_precision=FP16",
            "cut=embeddings",
            "heads=12",
            "masked=-100.0",
            "calibration_texts=180",
            "onnx_cut_max_abs_diff=3.34e-06",
            "cut_max_abs_diff=0.012"
        ],
    })
}

#[test]
fn both_openvino_irs_bind_their_own_reports() {
    let d = scratch("both-irs");
    let (mut r, upstream, bundle) = staged_ir(&d);
    fs::write(bundle.join("openvino/embeddings.xml"), b"<emb-ir>").unwrap();
    fs::write(bundle.join("openvino/embeddings.bin"), b"<emb-weights>").unwrap();
    fs::write(bundle.join("openvino/embeddings.xml.report.json"), serde_json::to_vec(&reported_embeddings()).unwrap())
        .unwrap();
    seal::seal_staged(&mut r, &upstream, &bundle).expect("both irs, each with its own report");
    let m: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let args = |name: &str| -> Vec<String> {
        m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == name).unwrap()["produced_by"]["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_owned())
            .collect()
    };
    let token = args("openvino-f16");
    let emb = args("openvino-embeddings-f16");
    assert!(!token.iter().any(|s| s.contains("cut=")), "the token-id IR kept its own report: {token:?}");
    assert!(emb.iter().any(|s| s == "cut=embeddings"), "{emb:?}");
    assert!(emb.iter().any(|s| s == "cut_max_abs_diff=0.012"), "{emb:?}");
    // The texts the cut was checked on, staged and named without a HEF.
    let inputs = |name: &str| {
        m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == name).unwrap()["produced_by"]["inputs"].clone()
    };
    assert_eq!(inputs("openvino-embeddings-f16"), json!(["calibration/texts.jsonl"]));
    assert_eq!(inputs("openvino-f16"), Value::Null);
    assert!(bundle.join("calibration/texts.jsonl").is_file());
    assert!(!bundle.join("openvino/report.json").exists());
    assert!(!bundle.join("openvino/embeddings.xml.report.json").exists());
    fs::remove_dir_all(d).unwrap();

    // The directory report.json is the token-id receipt. Without
    // embeddings.xml.report.json the embeddings artifact would bind it,
    // and that is refused.
    let d = scratch("both-irs-shared-report");
    let (mut r, upstream, bundle) = staged_ir(&d);
    fs::write(bundle.join("openvino/embeddings.xml"), b"<emb-ir>").unwrap();
    fs::write(bundle.join("openvino/embeddings.bin"), b"<emb-weights>").unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("openvino-embeddings-f16") && e.contains("cut=embeddings") && e.contains("report.json"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

/// The manifest names the texts the embeddings cut was checked on, so the
/// report must be of a run on them. The recipe's cut reads the 180 short
/// texts; the Hailo-8's file has 203.
#[test]
fn a_staged_embeddings_cut_brings_a_report_on_the_texts_it_names() {
    let settings = |rows: &[&str]| {
        let mut report = reported_embeddings();
        let list = report["settings"].as_array_mut().unwrap();
        list.retain(|s| !s.as_str().unwrap().starts_with("calibration_texts="));
        list.extend(rows.iter().map(|r| json!(r)));
        report
    };
    // A produced_by copied from a sealed bundle has args, and inputs since
    // the seal records them.
    let copied = |inputs: Value| {
        let mut report = reported_embeddings();
        report["args"] = report["settings"].take();
        report.as_object_mut().unwrap().remove("settings");
        if !inputs.is_null() {
            report["inputs"] = inputs;
        }
        report
    };
    for (report, accepted) in [
        (settings(&["calibration_texts=180"]), true),
        (settings(&["calibration_texts=203"]), false),
        (settings(&["calibration_texts=180", "calibration_texts=203"]), false),
        (settings(&[]), false),
        (copied(json!(["calibration/texts.jsonl"])), true),
        (copied(Value::Null), true),
        (copied(json!(["calibration/hailo8-texts.jsonl"])), false),
        (copied(json!([])), false),
    ] {
        let d = scratch("embeddings-texts");
        let (mut r, upstream, bundle) = staged_ir(&d);
        fs::write(bundle.join("openvino/embeddings.xml"), b"<emb-ir>").unwrap();
        fs::write(bundle.join("openvino/embeddings.bin"), b"<emb-weights>").unwrap();
        let path = bundle.join("openvino/embeddings.xml.report.json");
        fs::write(&path, serde_json::to_vec(&report).unwrap()).unwrap();
        match seal::seal_staged(&mut r, &upstream, &bundle) {
            Ok(()) => assert!(accepted, "{report}"),
            Err(e) => {
                assert!(!accepted && e.contains("calibration/texts.jsonl"), "{e}: {report}");
                assert!(!bundle.join("manifest.json").exists());
            }
        }
        fs::remove_dir_all(d).unwrap();
    }
}

/// docs/setup/bundles.md: without the Dataflow Compiler's image, delete the
/// HEFs from a copy of the recipe. Their calibration texts stay in its
/// `local` list, and the bundle is made without them.
#[test]
fn a_recipe_copy_without_its_hefs_is_made_without_their_calibration_texts() {
    let (bundle, out) = sealed("no-hefs", |r| {
        r.manifest["artifacts"].as_array_mut().unwrap().retain(|a| a["format"] != "FORMAT_HEF");
        assert!(r.local.len() > 1, "the HEFs' texts are still listed");
    });
    out.unwrap();
    let staged: Vec<_> = fs::read_dir(bundle.join("calibration")).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(staged, ["texts.jsonl"], "the embeddings cut's own");
}

#[test]
fn a_staged_ir_without_its_report_or_its_reference_is_refused() {
    let d = scratch("staged-no-report");
    let (mut r, upstream, bundle) = staged_ir(&d);
    fs::remove_file(bundle.join("openvino/report.json")).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("no report"), "{e}");
    fs::remove_dir_all(d).unwrap();

    let d = scratch("staged-partial");
    let (mut r, upstream, bundle) = staged_ir(&d);
    fs::remove_file(bundle.join("openvino/model.bin")).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("model.bin"), "{e}");
    fs::remove_dir_all(d).unwrap();

    let d = scratch("staged-no-reference");
    let (mut r, upstream, bundle) = staged_ir(&d);
    fs::remove_file(bundle.join("reference/reference.safetensors")).unwrap();
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("reference/reference.safetensors"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn a_staged_hef_requires_matching_calibration_and_compiler_settings() {
    let d = scratch("staged-hef-calibration");
    let (mut r, upstream, bundle) = staged_ir(&d);
    let c = convert::conversions(&r).unwrap().into_iter().find(|c| c.name == "hef-hailo8-s128").unwrap();
    let digest = r.local.iter().find(|l| l.to == c.inputs[0]).unwrap().sha256.clone();
    let other = r.local.iter().find(|l| l.to == "calibration/texts.jsonl").unwrap();
    fs::create_dir_all(bundle.join("hailo")).unwrap();
    fs::write(bundle.join(&c.file), b"<hef>").unwrap();
    let path = bundle.join(format!("{}.report.json", c.file));
    // The recipe's own settings, whichever it names: the wrong
    // optimization below is the other one.
    let flag = |name: &str| c.args.windows(2).find(|w| w[0] == name).map(|w| w[1].clone());
    let (right, wrong) = match flag("--compiler-optimization").as_deref() {
        Some("max") => ("compiler_optimization=max", "compiler_optimization=default"),
        _ => ("compiler_optimization=default", "compiler_optimization=max"),
    };
    let mut report = json!({
        "tool": "hailo-dataflow-compiler",
        "tool_version": "3.34.0",
        "container": c.container,
        "reproducible": true,
        "settings": [
            "hw_arch=hailo8", "seq=128", "heads=4", right,
            format!("calibration_sha256={}", other.sha256),
            format!("a16={}", flag("--a16").unwrap_or_default())
        ],
    });
    let write_report = |report: &Value| fs::write(&path, serde_json::to_vec(report).unwrap()).unwrap();
    let mut incomplete = report.clone();
    incomplete["settings"].as_array_mut().unwrap().remove(4);
    write_report(&incomplete);
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("calibration_sha256"), "{e}");
    write_report(&report);
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("calibration_sha256"), "{e}");
    assert!(path.is_file());
    report["settings"][4] = json!(format!("calibration_sha256={digest}"));
    report["settings"][3] = json!(wrong);
    write_report(&report);
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("compiler_optimization"), "{e}");
    report["settings"][3] = json!(right);
    report["settings"][5] = json!("a16=ew_add");
    write_report(&report);
    let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
    assert!(e.contains("a16"), "{e}");
    report["settings"][5] = json!(format!("a16={}", flag("--a16").unwrap_or_default()));
    write_report(&report);
    seal::seal_staged(&mut r, &upstream, &bundle).unwrap();
    seal::verify(&bundle).unwrap();
    assert!(!path.exists());
    fs::remove_dir_all(d).unwrap();
}

/// Exercise the checked-in HEF recipe entries with the small host-side bundle.
#[test]
fn staged_hefs_require_the_recipe_calibration_digest_for_every_target() {
    for (recipe_name, target) in [
        ("all-minilm-l6-v2", "hailo10h"),
        ("all-minilm-l6-v2", "hailo8l"),
        ("all-minilm-l6-v2-npu-s256", "hailo10h"),
        ("all-minilm-l6-v2-npu-s256", "hailo8"),
        ("bge-small-en-v1.5-hailo", "hailo8"),
        ("bge-small-en-v1.5-hailo", "hailo8l"),
        ("bge-small-en-v1.5-hailo", "hailo10h"),
        ("bge-small-en-v1.5-hailo-s256", "hailo10h"),
        ("bge-base-en-v1.5-hailo", "hailo8"),
        ("bge-base-en-v1.5-hailo", "hailo8l"),
        ("bge-base-en-v1.5-hailo", "hailo10h"),
        ("dslim-bert-base-ner-hailo", "hailo10h"),
    ] {
        let d = scratch(&format!("staged-{recipe_name}-{target}"));
        let (mut r, upstream, bundle) = staged_ir(&d);
        let source = Recipe::load(&root().join(format!("bundle/recipes/{recipe_name}.json"))).unwrap();
        let artifact = source.manifest["artifacts"].as_array().unwrap().iter().find(|a| a["target"] == target).unwrap();
        let (name, seq) = (artifact["name"].as_str().unwrap(), artifact["fixed_seq"].as_u64().unwrap());
        assert_eq!(name, format!("hef-{target}-s{seq}"));
        let artifacts = r.manifest["artifacts"].as_array_mut().unwrap();
        *artifacts.iter_mut().find(|a| a["target"] == target).unwrap() = artifact.clone();
        let file = bundle.join(artifact["files"][0].as_str().unwrap());
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, HEF).unwrap();
        let path = file.with_extension("hef.report.json");
        // A HEF with calibration texts of its own: the staged tiny recipe
        // carries that file too, beside the recipe and in the bundle.
        let input = artifact["produced_by"]["inputs"][0].as_str().unwrap();
        if !r.local.iter().any(|l| l.to == input) {
            let own = source.local.iter().find(|l| l.to == input).unwrap();
            fs::copy(source.dir.join(&own.path), r.dir.join(&own.path)).unwrap();
            fs::create_dir_all(bundle.join(input).parent().unwrap()).unwrap();
            fs::copy(source.dir.join(&own.path), bundle.join(input)).unwrap();
            r.local.push(turbo_bundle::recipe::Local {
                path: own.path.clone(),
                to: own.to.clone(),
                sha256: own.sha256.clone(),
            });
        }
        let calibration = r.local.iter().find(|l| l.to == input).unwrap();
        let digest = calibration.sha256.clone();
        let rows = fs::read_to_string(r.dir.join(&calibration.path)).unwrap().lines().count();
        let mut report = json!({
            "tool": "hailo-dataflow-compiler",
            "tool_version": if target == "hailo10h" { "5.4.0" } else { "3.34.0" },
            "reproducible": true,
            "container": artifact["produced_by"]["container"],
            "settings": [format!("hw_arch={target}"), format!("seq={seq}"), "heads=4", "masked=-100.0", "seed=0",
                         format!("calibration_texts={rows}"), "cut_max_abs_diff=3e-6",
                         format!("model_optimization_config(calibration, batch_size=8, calibset_size={rows})")]
        });
        let optimization = artifact["produced_by"]["compiler_optimization"].as_str().unwrap_or("default");
        if optimization == "max" {
            report["settings"]
                .as_array_mut()
                .unwrap()
                .push(json!("performance_param(compiler_optimization_level=max)"));
        }
        let write = |report: &Value| fs::write(&path, serde_json::to_vec(report).unwrap()).unwrap();
        write(&report);
        let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
        assert!(e.contains("calibration_sha256"), "{e}");
        assert!(path.is_file());
        let settings = report["settings"].as_array_mut().unwrap();
        settings.push(json!(format!("compiler_optimization={optimization}")));
        if let Some(kinds) = artifact["produced_by"]["a16"].as_array() {
            let kinds: Vec<&str> = kinds.iter().map(|k| k.as_str().unwrap()).collect();
            settings.push(json!(format!("a16={}", kinds.join(","))));
        }
        settings.push(json!(format!("calibration_sha256={}", "0".repeat(64))));
        write(&report);
        let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
        assert!(e.contains("calibration_sha256"), "{e}");
        *report["settings"].as_array_mut().unwrap().last_mut().unwrap() = json!(format!("calibration_sha256={digest}"));

        if artifact["produced_by"]["a16"].is_array() {
            let mut missing = report.clone();
            missing["settings"].as_array_mut().unwrap().retain(|v| !v.as_str().unwrap().starts_with("a16="));
            write(&missing);
            let e = seal::seal_staged(&mut r, &upstream, &bundle).unwrap_err();
            assert!(e.contains("a16"), "{recipe_name}/{target}: {e}");
            assert!(path.is_file());
        }
        write(&report);
        seal::seal_staged(&mut r, &upstream, &bundle).unwrap_or_else(|e| panic!("{recipe_name}/{target}: {e}"));
        seal::verify(&bundle).unwrap();
        let manifest: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
        let stored = manifest["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == name).unwrap();
        let args = stored["produced_by"]["args"].as_array().unwrap();
        assert!(args.ends_with(report["settings"].as_array().unwrap()));
    }
}

/// `stage` copies every local file of a recipe into the bundle, and
/// `verify` refuses a file the manifest does not name. The manifest names
/// calibration texts through `produced_by.inputs`, so each one must be an
/// input of a conversion, or the recipe cannot be sealed. MiniLM's
/// 256-token NPU recipe could not: only the embeddings IR's check reads its
/// short calibration texts, and that conversion recorded no inputs.
#[test]
fn every_local_file_a_recipe_stages_is_named_in_its_manifest() {
    let mut staged = 0;
    let mut entries: Vec<_> = fs::read_dir(root().join("bundle/recipes")).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for path in entries.iter().filter(|p| p.extension().is_some_and(|e| e == "json")) {
        let text: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        if text["local"].as_array().is_none_or(Vec::is_empty) {
            continue;
        }
        let r = Recipe::load(path).unwrap();
        let mut m = r.manifest.clone();
        for c in convert::conversions(&r).unwrap() {
            let a = m["artifacts"].as_array_mut().unwrap().iter_mut().find(|a| a["name"] == c.name.as_str()).unwrap();
            a["produced_by"]["inputs"] = json!(c.inputs);
        }
        let named = seal::named_paths(&m).unwrap();
        for l in &r.local {
            assert!(named.contains(&l.to), "{}: {} is staged and not named", path.display(), l.to);
            staged += 1;
        }
    }
    assert!(staged > 0, "no recipe stages a local file");
}
