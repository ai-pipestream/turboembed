//! What the files do not state, and no flag gives, is refused by name,
//! and a refused import writes nothing: no bundle, no staging directory,
//! no recipe. An unknown licence is not refused: the bundle is made
//! local-only, never redistributable, and the import says so.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use turbo_bundle::import::{self, Options};

use crate::support::{json, scratch, tiny_bert, tiny_deberta};

fn edit(path: &Path, f: impl FnOnce(&mut Value)) {
    let mut v = json(path);
    f(&mut v);
    fs::write(path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
}

/// The small BERT's checkpoint changed by `change`, imported with
/// `opts`: the error, once it is clear nothing was left behind.
fn refused(name: &str, opts: &Options, change: impl FnOnce(&Path)) -> String {
    refused_from(tiny_bert, name, opts, change)
}

/// [`refused`] with the checkpoint `ckpt` puts together.
fn refused_from(ckpt: fn(&Path) -> PathBuf, name: &str, opts: &Options, change: impl FnOnce(&Path)) -> String {
    let d = scratch(&format!("refused-{name}")).until_exit();
    let ckpt = ckpt(&d);
    change(&ckpt);
    let out = d.join("bundle");
    let err = import::import(&ckpt, &out, opts).err().unwrap_or_else(|| panic!("{name}: imported"));
    let kept = ckpt.file_name().unwrap();
    let left: Vec<String> = fs::read_dir(&d)
        .unwrap()
        .filter(|e| e.as_ref().unwrap().file_name() != kept)
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(left.is_empty(), "{name}: a refused import left {left:?}");
    err.to_string()
}

fn assert_names(err: &str, what: &str) {
    assert!(err.contains(what), "expected {what:?} in {err:?}");
}

#[test]
fn a_family_or_head_the_core_does_not_run_is_refused() {
    let none = Options::default();
    let err = refused("gpt2", &none, |c| edit(&c.join("config.json"), |v| v["model_type"] = "gpt2".into()));
    assert_names(&err, "\"gpt2\"");
    // A BERT config called DeBERTa-v2 states none of the switches the
    // DeBERTa kernels compute; a DeBERTa that turns one off is refused by
    // the switch's name, and neither writes anything.
    let err =
        refused("bert-as-deberta", &none, |c| edit(&c.join("config.json"), |v| v["model_type"] = "deberta-v2".into()));
    assert_names(&err, "relative_attention");
    let err = refused_from(tiny_deberta, "deberta-own-keys", &none, |c| {
        edit(&c.join("config.json"), |v| v["share_att_key"] = false.into())
    });
    assert_names(&err, "share_att_key");
    let err = refused("classifier", &none, |c| {
        edit(&c.join("config.json"), |v| v["architectures"] = json!(["BertForSequenceClassification"]))
    });
    assert_names(&err, "BertForSequenceClassification");
    // RoBERTa counts positions from pad_token_id + 1: a pad id past the
    // table is refused, not wrapped into a huge max_seq limit.
    let err = refused("pad-past-table", &none, |c| {
        edit(&c.join("config.json"), |v| {
            v["model_type"] = "roberta".into();
            v["pad_token_id"] = 600.into();
        })
    });
    assert_names(&err, "pad_token_id 600 leaves no position in max_position_embeddings 512");
    let err = refused("relative", &none, |c| {
        edit(&c.join("config.json"), |v| v["position_embedding_type"] = "relative_key".into())
    });
    assert_names(&err, "position_embedding_type");
}

#[test]
fn sentence_transformers_modules_the_core_does_not_run_are_refused() {
    let none = Options::default();
    let err = refused("dense", &none, |c| {
        edit(&c.join("modules.json"), |v| {
            v.as_array_mut().unwrap().insert(
                2,
                json!({ "idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense" }),
            )
        })
    });
    assert_names(&err, "sentence_transformers.models.Dense");
    let err = refused("max-pooling", &none, |c| {
        edit(&c.join("1_Pooling/config.json"), |v| {
            v["pooling_mode_mean_tokens"] = false.into();
            v["pooling_mode_max_tokens"] = true.into();
        })
    });
    assert_names(&err, "pooling");
    let err = refused("include-prompt", &none, |c| {
        edit(&c.join("1_Pooling/config.json"), |v| v["include_prompt"] = false.into())
    });
    assert_names(&err, "include_prompt");
    // A CLS pool reads the row's first token, before any prompt, so
    // leaving the prompt out changes nothing and the import goes ahead.
    let d = scratch("include-prompt-cls").until_exit();
    let c = tiny_bert(&d);
    edit(&c.join("1_Pooling/config.json"), |v| {
        v["include_prompt"] = false.into();
        v["pooling_mode_mean_tokens"] = false.into();
        v["pooling_mode_cls_token"] = true.into();
    });
    import::import(&c, &d.join("bundle"), &none).unwrap();
    assert_eq!(json(&d.join("bundle/manifest.json"))["embed"]["pooling"], "POOLING_CLS");
    let err = refused("default-prompt", &none, |c| {
        edit(&c.join("config_sentence_transformers.json"), |v| v["default_prompt_name"] = "query".into())
    });
    assert_names(&err, "default_prompt_name");
}

#[test]
fn without_sentence_transformers_files_pooling_and_normalization_are_asked_for() {
    let strip = |c: &Path| {
        for f in
            ["modules.json", "1_Pooling/config.json", "sentence_bert_config.json", "config_sentence_transformers.json"]
        {
            fs::remove_file(c.join(f)).unwrap();
        }
    };
    let err = refused("no-modules", &Options::default(), strip);
    assert_names(&err, "--pooling");
    let half = Options { pooling: Some("mean".into()), ..Options::default() };
    assert_names(&refused("no-normalize", &half, strip), "--normalize");
    // A flag that contradicts the files is refused, not preferred.
    let cls = Options { pooling: Some("cls".into()), ..Options::default() };
    assert_names(&refused("contradicted", &cls, |_| {}), "--pooling");
    let long = Options { max_seq: Some(600), ..Options::default() };
    assert_names(&refused("too-long", &long, |_| {}), "600");
    // The small BERT's files say the query prompt is "query: " and the
    // document prompt is empty: a prefix flag fills neither differently.
    let query = Options { prefix_query: Some("search: ".into()), ..Options::default() };
    assert_names(&refused("prefix-query", &query, |_| {}), "--prefix-query \"search: \"");
    let document = Options { prefix_document: Some("passage: ".into()), ..Options::default() };
    assert_names(&refused("prefix-document", &document, |_| {}), "document prompt is \"\"");
}

#[test]
fn a_missing_tokenizer_or_weights_file_is_named() {
    let none = Options::default();
    assert_names(
        &refused("no-tokenizer", &none, |c| fs::remove_file(c.join("tokenizer.json")).unwrap()),
        "save_pretrained",
    );
    assert_names(
        &refused("no-weights", &none, |c| fs::remove_file(c.join("model.safetensors")).unwrap()),
        "pytorch_model.bin",
    );
    assert_names(&refused("no-config", &none, |c| fs::remove_file(c.join("config.json")).unwrap()), "config.json");
}

#[test]
fn weights_that_do_not_fit_the_config_fail_at_load_and_leave_nothing() {
    // Past the derivation: the stage is made, the reference run fails, and
    // the stage is removed.
    let err =
        refused("vocab", &Options::default(), |c| edit(&c.join("config.json"), |v| v["vocab_size"] = 30000.into()));
    assert_names(&err, "architecture.vocab_size is 30000");
    let err =
        refused("ffn", &Options::default(), |c| edit(&c.join("config.json"), |v| v["intermediate_size"] = 128.into()));
    assert_names(&err, "intermediate");
}

#[test]
fn a_refused_licence_is_refused_and_an_unknown_one_made_local_only() {
    let card = |licence: &'static str| {
        move |c: &Path| fs::write(c.join("README.md"), format!("---\nlicense: {licence}\n---\n# model\n")).unwrap()
    };
    assert_names(&refused("nd", &Options::default(), card("cc-by-nd-4.0")), "CC-BY-ND-4.0 is refused");
    let flag = Options { license: Some("LicenseRef-Unconfirmed".into()), ..Options::default() };
    assert_names(&refused("unconfirmed", &flag, |_| {}), "is refused");

    for (name, change) in [("other", Some("other")), ("unstated", None)] {
        let d = scratch(&format!("licence-{name}")).until_exit();
        let ckpt = tiny_bert(&d);
        match change {
            Some(l) => card(l)(&ckpt),
            None => fs::remove_file(ckpt.join("README.md")).unwrap(),
        }
        let out = d.join("bundle");
        import::import(&ckpt, &out, &Options::default()).unwrap();
        let m = json(&out.join("manifest.json"));
        assert_eq!(m["model"]["license"], "LicenseRef-RestrictedPublic", "{name}");
        assert_eq!(m["model"]["license_class"], "CLASS_LOCAL_ONLY", "{name}");
    }
}

#[test]
fn an_existing_bundle_directory_is_never_written_over() {
    let d = scratch("not-empty").until_exit();
    let ckpt = tiny_bert(&d);
    let out = d.join("bundle");
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("keep.txt"), b"mine").unwrap();
    let err = import::import(&ckpt, &out, &Options::default()).unwrap_err().to_string();
    assert_names(&err, "is not empty");
    assert_eq!(fs::read(out.join("keep.txt")).unwrap(), b"mine");
    assert!(!import::recipe_path(&out).exists());
    // Nor is a recipe already beside it.
    let fresh = d.join("fresh");
    fs::write(import::recipe_path(&fresh), b"{}").unwrap();
    let err = import::import(&ckpt, &fresh, &Options::default()).unwrap_err().to_string();
    assert_names(&err, "fresh.recipe.json exists");
    assert_eq!(fs::read(import::recipe_path(&fresh)).unwrap(), b"{}");
    assert!(!fresh.exists());
    // An empty directory is fine: the import fills it.
    fs::remove_file(out.join("keep.txt")).unwrap();
    import::import(&ckpt, &out, &Options::default()).unwrap();
    assert!(out.join("manifest.json").is_file());
}
