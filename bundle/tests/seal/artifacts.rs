use super::*;

#[test]
fn a_sealed_bundle_loads_through_the_core() {
    let (bundle, out) = sealed("loads", |_| {});
    out.expect("sealed and verified");
    let m: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let pb = &m["reference"]["produced_by"];
    assert_eq!(pb["container"], CONTAINER);
    assert_eq!(pb["tool_version"], "6.1.0", "from the run, not the recipe");
    let paths: Vec<&str> = m["files"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap()).collect();
    assert_eq!(
        paths,
        [
            "calibration/hailo10h-texts.jsonl",
            "calibration/hailo8-texts.jsonl",
            "calibration/texts.jsonl",
            "hailo/model-hailo10h-s128.hef",
            "hailo/model-hailo8-s128.hef",
            "hailo/model-hailo8l-s128.hef",
            "onnx/model-f16.onnx",
            "onnx/model.onnx",
            "openvino/embeddings.bin",
            "openvino/embeddings.xml",
            "openvino/model.bin",
            "openvino/model.xml",
            "reference/reference.safetensors",
            "tokenizer.json",
            "weights/model.safetensors"
        ]
    );
    // The converted artifact's produced_by is the run's, beside what the
    // recipe named.
    let f16 = m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == "onnx-f16").unwrap();
    assert_eq!(
        f16["produced_by"],
        json!({
            "tool": "onnxconverter-common",
            "tool_version": "1.16.0 (onnx 1.23.0)",
            "container": CONTAINER,
            "from": "onnx-f32",
            "args": ["onnx/model.onnx", "onnx/model-f16.onnx", "keep_io_types=True", "max_finite_val=10000.0", "min_positive_val=1e-07", "float_casts_into_f16_ops=FLOAT16"],
            "reproducible": true
        })
    );
    let ir = m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == "openvino-f16").unwrap();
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
    assert_eq!(ir["produced_by"]["tool"], "openvino.save_model");
    assert_eq!(ir["backends"], json!(["npu"]));
    // The HEF's produced_by names its container and calibration texts,
    // which are in the bundle, with the compile's settings from the run.
    let hef = m["artifacts"].as_array().unwrap().iter().find(|a| a["name"] == "hef-hailo10h-s128").unwrap();
    let pb = &hef["produced_by"];
    assert_eq!(pb["tool"], "hailo-dataflow-compiler");
    assert!(pb["container"].as_str().unwrap().starts_with("turbo-hailo-dfc@sha256:"));
    assert_eq!(pb["inputs"], json!(["calibration/hailo10h-texts.jsonl"]));
    assert_eq!(pb["args"], json!(["onnx/model.onnx", "hailo/model-hailo10h-s128.hef", "hw_arch=hailo10h", "seq=128"]));
    // The loader opens it as a machine would.
    seal::verify(&bundle).unwrap();
    let tok = bundle.join("tokenizer.json");
    let tok_entry = m["files"].as_array().unwrap().iter().find(|f| f["path"] == "tokenizer.json").unwrap();
    assert_eq!(
        tok_entry["sha256"].as_str().unwrap(),
        turbo::bundle::sha256_hex(&fs::read(tok).unwrap()),
        "hashes are computed, not copied from the recipe"
    );
    fs::remove_dir_all(bundle.parent().unwrap()).unwrap();
}

/// The backends the core runs an artifact on.

#[test]
fn the_recipe_carries_upstreams_onnx_export_for_reference_programs_only() {
    let r = Recipe::load(&root().join("bundle/recipes/all-minilm-l6-v2.json")).unwrap();
    let arts = r.manifest["artifacts"].as_array().unwrap();
    let onnx: Vec<&Value> = arts.iter().filter(|a| a["format"] == "FORMAT_ONNX").collect();
    assert_eq!(onnx.len(), 2, "upstream's ONNX artifact and its F16 copy");
    assert_eq!(onnx[0]["name"], "onnx-f32");
    assert_eq!(onnx[0]["files"], json!(["onnx/model.onnx"]));
    assert_eq!(onnx[0]["backends"], json!([]), "no backend loads it");
    assert!(onnx[0].get("produced_by").is_none(), "the upstream file, unchanged");
    assert_eq!(arts[0]["format"], "FORMAT_SAFETENSORS", "manifest order: the weights come first");
    let up = r.upstream.iter().find(|u| u.path == "onnx/model.onnx").expect("fetched from upstream");
    assert_eq!(up.to.as_deref(), Some("onnx/model.onnx"), "and carried at the path the artifact names");
    assert!(seal::named_paths(&r.manifest).unwrap().contains("onnx/model.onnx"));

    // The F16 copy: made from onnx-f32 in the reference container, for
    // programs that build F16 only from a strongly typed graph.
    assert_eq!(onnx[1]["name"], "onnx-f16");
    assert_eq!(onnx[1]["compute_dtype"], "DTYPE_F16");
    assert_eq!(onnx[1]["backends"], json!([]), "no backend loads it");
    assert_eq!(onnx[1]["produced_by"], json!({ "from": "onnx-f32" }), "the rest comes from the run");
    assert!(r.upstream.iter().all(|u| u.to.as_deref() != Some("onnx/model-f16.onnx")), "not fetched");
    let c = convert::conversions(&r).unwrap();
    assert_eq!(
        c[0],
        convert::Conversion {
            name: "onnx-f16".into(),
            file: "onnx/model-f16.onnx".into(),
            from: "onnx-f32".into(),
            from_file: "onnx/model.onnx".into(),
            from_upstream: false,
            file2: None,
            script: convert::ONNX_F16,
            container: None,
            inputs: vec![],
            args: vec![],
        }
    );
}

/// The shape of the catalogued BGE recipes: an embeddings cut is the only
/// reader of the calibration texts, and no HEF names them as its inputs.
/// `make` stages them for the cut's check and seals a bundle without them,
/// as a staged seal does. Put back, they are refused as any unlisted file is.
#[test]
fn calibration_texts_only_the_embeddings_cut_reads_are_not_sealed_in() {
    let (bundle, out) = sealed("cut-calibration", |r| {
        r.local.retain(|l| l.to == "calibration/texts.jsonl");
        r.manifest["artifacts"].as_array_mut().unwrap().retain(|a| a["format"] != "FORMAT_HEF");
    });
    out.expect("sealed without the calibration texts");
    let m: Value = serde_json::from_slice(&fs::read(bundle.join("manifest.json")).unwrap()).unwrap();
    let names: Vec<&str> = m["artifacts"].as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"openvino-embeddings-f16"), "the cut is sealed: {names:?}");
    let paths: Vec<&str> = m["files"].as_array().unwrap().iter().map(|f| f["path"].as_str().unwrap()).collect();
    assert!(!paths.iter().any(|p| p.starts_with("calibration/")), "{paths:?}");
    assert!(!bundle.join("calibration").exists(), "the directory the texts left empty goes with them");

    fs::create_dir_all(bundle.join("calibration")).unwrap();
    fs::write(bundle.join("calibration/texts.jsonl"), "{}").unwrap();
    let e = seal::verify(&bundle).unwrap_err();
    assert!(e.contains("calibration/texts.jsonl is in the bundle directory but not in files"), "{e}");

    // Only the recipe's own file goes: a directory that holds another stays.
    let mut r = Recipe::load(&root().join("bundle/recipes/bge-small-en-v1.5.json")).unwrap();
    r.local.retain(|l| l.to == "calibration/texts.jsonl");
    fs::write(bundle.join("calibration/other.jsonl"), "{}").unwrap();
    seal::drop_unnamed_local(&r, &bundle).unwrap();
    assert!(!bundle.join("calibration/texts.jsonl").exists() && bundle.join("calibration/other.jsonl").exists());
}

/// The static-shape OpenVINO IR the npu backend loads: two files, made
/// from the upstream export in the reference container.
#[test]
fn an_openvino_ir_is_two_files_at_a_fixed_shape() {
    let r = Recipe::load(&root().join("bundle/recipes/all-minilm-l6-v2.json")).unwrap();
    let c = convert::conversions(&r).unwrap();
    let ir = c.iter().find(|c| c.name == "openvino-f16").expect("the recipe converts an IR");
    assert_eq!(
        ir,
        &convert::Conversion {
            name: "openvino-f16".into(),
            file: "openvino/model.xml".into(),
            file2: Some("openvino/model.bin".into()),
            from: "onnx-f32".into(),
            from_file: "onnx/model.onnx".into(),
            from_upstream: false,
            script: convert::ONNX_TO_OPENVINO_IR,
            container: None,
            inputs: vec![],
            args: vec!["--seq".into(), "128".into(), "--batch".into(), "1".into(), "--max-opset".into(), "11".into()],
        }
    );
    let cut = c.iter().find(|c| c.name == "openvino-embeddings-f16").expect("the recipe converts an embeddings IR");
    assert_eq!(cut.file, "openvino/embeddings.xml");
    assert_eq!(cut.file2.as_deref(), Some("openvino/embeddings.bin"));
    let want: Vec<String> = [
        "--seq",
        "128",
        "--batch",
        "1",
        "--max-opset",
        "11",
        "--cut",
        "embeddings",
        "--heads",
        "12",
        "--tokenizer",
        "/bundle/tokenizer.json",
        "--calibration",
        "/bundle/calibration/texts.jsonl",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(cut.args, want);
    let d = scratch("ir-conversion");
    let write = |edit: &dyn Fn(&mut Value)| {
        let mut r: Value = serde_json::from_slice(&fs::read(tiny_recipe(&d)).unwrap()).unwrap();
        edit(
            r["manifest"]["artifacts"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|a| a["name"] == "openvino-f16")
                .unwrap(),
        );
        let p = d.join("edited.json");
        fs::write(&p, serde_json::to_vec(&r).unwrap()).unwrap();
        Recipe::load(&p).map(|_| ())
    };
    write(&|_| {}).unwrap();
    let e = write(&|a| {
        a.as_object_mut().unwrap().remove("fixed_seq");
    })
    .unwrap_err();
    assert!(e.contains("gives fixed_seq"), "{e}");
    let e = write(&|a| a["files"] = json!(["openvino/model.xml"])).unwrap_err();
    assert!(e.contains("two files"), "{e}");
    let e = write(&|a| a["compute_dtype"] = json!("DTYPE_F32")).unwrap_err();
    assert!(e.contains("DTYPE_F16 OpenVINO IR"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

/// A checkpoint stored in BF16, which no backend computes in at MODEL
/// precision, is written as F32 weights: the recipe's one conversion
/// casts on its way from the upstream file, and no other dtype is made.
#[test]
fn weights_may_be_cast_to_f32_from_the_upstream_checkpoint() {
    let path = root().join("bundle/recipes/granite-embedding-30m-english.json");
    let r = Recipe::load(&path).unwrap();
    let c = convert::conversions(&r).unwrap();
    assert_eq!(
        c,
        vec![convert::Conversion {
            name: "weights-f32".into(),
            file: "weights/model.safetensors".into(),
            file2: None,
            from: String::new(),
            from_file: "model.safetensors".into(),
            from_upstream: true,
            script: convert::BIN_TO_SAFETENSORS,
            container: None,
            inputs: vec![],
            args: vec!["float32".to_owned()],
        }]
    );
    let mut r: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    r["manifest"]["artifacts"][0]["produced_by"]["dtype"] = json!("DTYPE_F16");
    let d = scratch("weights-cast");
    let p = d.join("recipe.json");
    fs::write(&p, serde_json::to_vec(&r).unwrap()).unwrap();
    let e = Recipe::load(&p).map(|r| convert::conversions(&r).unwrap()).unwrap_err();
    assert!(e.contains("DTYPE_F32, the one cast"), "{e}");
    fs::remove_dir_all(d).unwrap();
}

/// A tied alias the bundle never reads (an MLM decoder over the word
/// embeddings) may be left out of the weights written from a
/// `pytorch_model.bin`, by name; a key the tensor names read, a repeated
/// name and a safetensors source, which holds no tie, are refused before
/// anything runs.
#[test]
fn a_tied_alias_the_bundle_never_reads_may_be_left_out_of_the_weights() {
    let d = scratch("weights-tied-left-out");
    let load = |path: &str, edit: &dyn Fn(&mut Value)| {
        let mut r: Value = serde_json::from_slice(&fs::read(root().join(path)).unwrap()).unwrap();
        edit(&mut r["manifest"]["artifacts"][0]["produced_by"]);
        let p = d.join("recipe.json");
        fs::write(&p, serde_json::to_vec(&r).unwrap()).unwrap();
        Recipe::load(&p).and_then(|r| convert::conversions(&r)).map(|c| c[0].args.clone())
    };
    let sat = "bundle/recipes/sat-3l.json";
    let left_out = |v: Value| move |pb: &mut Value| pb["tied_left_out"] = v.clone();
    assert_eq!(load(sat, &|_| {}).unwrap(), Vec::<String>::new());
    let decoder = json!(["lm_head.decoder.weight", "cls.predictions.decoder.weight"]);
    assert_eq!(
        load(sat, &left_out(decoder.clone())).unwrap(),
        ["tied_left_out=lm_head.decoder.weight", "tied_left_out=cls.predictions.decoder.weight"]
    );
    let cast = |pb: &mut Value| {
        pb["tied_left_out"] = json!(["lm_head.decoder.weight"]);
        pb["dtype"] = json!("DTYPE_F32");
    };
    assert_eq!(load(sat, &cast).unwrap(), ["float32", "tied_left_out=lm_head.decoder.weight"]);

    for (v, why) in [
        (json!("lm_head.decoder.weight"), "a list of tensor names"),
        (json!([]), "a list of tensor names"),
        (json!([""]), "a list of tensor names"),
        (json!(["a.weight", "a.weight"]), "names a.weight twice"),
        (json!(["roberta.embeddings.word_embeddings.weight"]), "which tensor_names reads"),
        (json!(["roberta.encoder.layer.2.attention.self.query.weight"]), "which tensor_names reads"),
    ] {
        let e = load(sat, &left_out(v.clone())).unwrap_err();
        assert!(e.contains(why), "{v}: {e}");
    }
    let granite = "bundle/recipes/granite-embedding-30m-english.json";
    let e = load(granite, &left_out(json!(["lm_head.decoder.weight"]))).unwrap_err();
    assert!(e.contains("a safetensors file does not hold"), "{e}");
    fs::remove_dir_all(d).unwrap();
}
