use super::*;

/// The NER recipe and its HEF's conversion without `--outliers`: a test that
/// is about a setting adds it.
fn dslim() -> (Recipe, crate::convert::Conversion) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes/dslim-bert-base-ner-hailo.json");
    let recipe = Recipe::load(&path).unwrap();
    let mut hef = crate::convert::conversions(&recipe)
        .unwrap()
        .into_iter()
        .find(|c| c.script == crate::convert::HEF_COMPILE)
        .unwrap();
    if let Some(at) = hef.args.iter().position(|a| a == "--outliers") {
        hef.args.drain(at..at + 2);
    }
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
fn a_hef_report_names_the_recipes_16_bit_layers_and_no_others() {
    let (recipe, plain) = dslim();
    let mut a16 = dslim().1;
    a16.args.extend(["--a16".into(), "ew_add,normalization".into()]);
    for (hef, row, accepted) in [
        (&a16, None, false),
        (&a16, Some("a16=ew_add"), false),
        (&a16, Some("a16=ew_add,normalization"), true),
        (&plain, Some("a16=ew_add,normalization"), false),
        (&plain, Some("a16="), true),
    ] {
        let mut r = report(&recipe, hef, "classifier_input");
        r["settings"].as_array_mut().unwrap().extend(row.map(|row| json!(row)));
        let got = require_hef_report(&recipe, hef, &r);
        assert!(
            if accepted { got.is_ok() } else { got.as_ref().is_err_and(|e| e.contains("a16")) },
            "{row:?}: {got:?}"
        );
    }
}

#[test]
fn a_hef_report_says_whether_the_outliers_were_split_off() {
    let (recipe, plain) = dslim();
    let mut split = dslim().1;
    split.args.extend(["--outliers".into(), "split".into()]);
    for (hef, row, accepted) in [
        (&split, None, false),
        (&split, Some("outliers=keep"), false),
        (&split, Some("outliers=split"), true),
        (&plain, Some("outliers=split"), false),
        (&plain, Some("outliers=keep"), true),
        // A report from before the setting.
        (&plain, None, true),
    ] {
        let mut r = report(&recipe, hef, "classifier_input");
        r["settings"].as_array_mut().unwrap().extend(row.map(|row| json!(row)));
        let got = require_hef_report(&recipe, hef, &r);
        assert!(
            if accepted { got.is_ok() } else { got.as_ref().is_err_and(|e| e.contains("outliers")) },
            "{row:?}: {got:?}"
        );
    }
}

#[test]
fn a_hef_without_a_classifier_may_export() {
    let (mut recipe, hef) = dslim();
    recipe.manifest["classifier"] = Value::Null;
    require_hef_report(&recipe, &hef, &report(&recipe, &hef, "export")).unwrap();
}
