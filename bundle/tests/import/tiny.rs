//! The small BERT, ModernBERT, nomic-bert and DeBERTa-v2 checkpoints
//! testdata keeps import as the bundles testdata seals from hand-written
//! recipes, field by field, and their vectors agree with the ones the
//! upstream pipeline wrote (sentence-transformers in the reference
//! container).

use std::path::Path;

use turbo_bundle::import;
use turbo_bundle::recipe::Recipe;

use crate::support::{
    json, max_diff, reference, root, safetensors, scratch, tensors, tiny_bert, tiny_deberta, unsealed,
};

/// Imports `ckpt` with the command line `flags` into a scratch `out`, and
/// holds the bundle to testdata's `bundle` and `upstream` reference.
fn imports_as(name: &str, ckpt: &Path, flags: &[&str], bundle: &str, upstream: &str) {
    let d = scratch(name).until_exit();
    let out = d.join("bundle");
    let (ckpt, out_s) = (ckpt.to_str().unwrap(), out.to_str().unwrap());
    let args: Vec<&str> = flags.iter().copied().chain([ckpt, out_s]).collect();
    import::cli(&args).unwrap();

    let got = json(&out.join("manifest.json"));
    let want = json(&root().join(bundle).join("manifest.json"));
    assert_eq!(unsealed(&got), unsealed(&want), "{name}: the imported manifest is not the hand-sealed one");
    assert_eq!(got["model"]["license_class"], "CLASS_PERMISSIVE");

    let (ours, theirs) = (reference(&out.join("reference/reference.safetensors")), reference(&root().join(upstream)));
    assert_eq!(ours.ids, theirs.ids, "{name}: token ids");
    assert_eq!(ours.lengths, theirs.lengths, "{name}: lengths");
    let diff = max_diff(&ours.vectors, &theirs.vectors);
    assert!(diff <= 1e-5, "{name}: vectors differ from the upstream pipeline's by {diff}");
    // The reference says what made it, so it is never taken for upstream's.
    let made = &got["reference"]["produced_by"];
    assert_eq!(made["tool"], "turbo-bundle import");
    assert_eq!(made["reproducible"], false);
    assert!(
        made["args"].as_array().unwrap().iter().any(|a| a.as_str().unwrap().contains("not the upstream framework"))
    );

    // The derived recipe sits beside the bundle, loads, and states the
    // same manifest, with the digest of every checkpoint file it read.
    let path = import::recipe_path(&out);
    assert_eq!(path, d.join("bundle.recipe.json"));
    let r = Recipe::load(&path).unwrap();
    assert_eq!(unsealed(&r.manifest), unsealed(&got));
    let read: Vec<&str> = r.upstream.iter().map(|u| u.path.as_str()).collect();
    assert!(read.contains(&"config.json") && read.contains(&"tokenizer.json"), "{read:?}");
    assert!(r.upstream.iter().all(|u| u.sha256.as_ref().is_some_and(|s| s.len() == 64)));
}

#[test]
fn the_small_bert_imports_as_its_hand_sealed_bundle() {
    let d = scratch("bert-ckpt").until_exit();
    let ckpt = tiny_bert(&d);
    let flags = [
        "--id",
        "turboembed/tiny-bert",
        "--source",
        "https://github.com/ai-pipestream/turboembed",
        "--commit",
        "af146a9213260f30554ba972a9c79d6053b84ad0",
    ];
    // Licence from the model card, prefix from config_sentence_transformers.json.
    imports_as(
        "bert",
        &ckpt,
        &flags,
        "testdata/tiny-bert-bundle",
        "testdata/tiny-bert-reference/reference.safetensors",
    );
}

#[test]
fn the_small_modernbert_imports_as_its_hand_sealed_bundle() {
    let flags = [
        "--id",
        "turboembed/tiny-modernbert",
        "--source",
        "https://github.com/ai-pipestream/turboembed",
        "--commit",
        "39495e9e19ddbf5e32d05e0e492e76a782ea3e86",
        "--license",
        "Apache-2.0",
        "--max-batch",
        "8",
    ];
    imports_as(
        "modernbert",
        &root().join("testdata/tiny-modernbert-reference/model"),
        &flags,
        "testdata/tiny-modernbert-bundle",
        "testdata/tiny-modernbert-reference/reference.safetensors",
    );
}

/// The same model gated with SiLU, as Granite Embedding R2
/// multilingual's ModernBERT is: the checkpoint's hidden_activation
/// "silu" becomes ACTIVATION_SILU.
#[test]
fn the_small_silu_modernbert_imports_as_its_hand_sealed_bundle() {
    let flags = [
        "--id",
        "turboembed/tiny-modernbert-silu",
        "--source",
        "https://github.com/ai-pipestream/turboembed",
        "--commit",
        "95ce677e0af910f4253adaa244aa2dcc5fd8388e",
        "--license",
        "Apache-2.0",
        "--max-batch",
        "8",
    ];
    imports_as(
        "modernbert-silu",
        &root().join("testdata/tiny-modernbert-silu-reference/model"),
        &flags,
        "testdata/tiny-modernbert-silu-bundle",
        "testdata/tiny-modernbert-silu-reference/reference.safetensors",
    );
}

#[test]
fn the_small_nomic_bert_imports_as_its_hand_sealed_bundle() {
    let flags = [
        "--id",
        "turboembed/tiny-nomic",
        "--source",
        "https://github.com/ai-pipestream/turboembed",
        "--commit",
        "39495e9e19ddbf5e32d05e0e492e76a782ea3e86",
        "--license",
        "Apache-2.0",
        "--max-batch",
        "8",
        "--prefix-query",
        "search_query: ",
        "--prefix-document",
        "search_document: ",
    ];
    imports_as(
        "nomic",
        &root().join("testdata/tiny-nomic-reference/model"),
        &flags,
        "testdata/tiny-nomic-bundle",
        "testdata/tiny-nomic-reference/reference.safetensors",
    );
}

/// The command line that states what the small DeBERTa's files do not:
/// its id, source and commit, and the hand-sealed bundle's batch.
const DEBERTA: [&str; 8] = [
    "--id",
    "turboembed/tiny-deberta",
    "--source",
    "https://github.com/ai-pipestream/turboembed",
    "--commit",
    "f040d8d433e742f26023553192e8a29aa066358a",
    "--max-batch",
    "8",
];

#[test]
fn the_small_deberta_imports_as_its_hand_sealed_bundle() {
    // #3846: the architecture from config.json, the tensor names from the
    // weights, with no recipe written by hand. The bundle's reference was
    // written by sentence-transformers in the reference container.
    let d = scratch("deberta-ckpt").until_exit();
    let ckpt = tiny_deberta(&d);
    imports_as(
        "deberta",
        &ckpt,
        &DEBERTA,
        "testdata/tiny-deberta-bundle",
        "testdata/tiny-deberta-bundle/reference/reference.safetensors",
    );
}

#[test]
fn a_deberta_saved_by_a_task_class_imports_with_its_prefix() {
    // A task class keeps the encoder under `deberta.` beside its own head;
    // the names carry the prefix, the head is never read, and the vectors
    // are the encoder's alone.
    let d = scratch("deberta-prefixed").until_exit();
    let plain = tiny_deberta(&d.join("plain"));
    let tasked = tiny_deberta(&d.join("tasked"));
    let path = tasked.join("model.safetensors");
    let mut ts = tensors(&std::fs::read(&path).unwrap());
    for t in &mut ts {
        t.0 = format!("deberta.{}", t.0);
    }
    let head = ts.iter().find(|t| t.0 == "deberta.embeddings.LayerNorm.bias").unwrap().clone();
    ts.push(("lm_predictions.lm_head.bias".to_owned(), head.1, head.2, head.3));
    std::fs::write(&path, safetensors(&ts)).unwrap();
    let cfg = tasked.join("config.json");
    let mut c = json(&cfg);
    c["architectures"] = serde_json::json!(["DebertaV2ForMaskedLM"]);
    std::fs::write(&cfg, serde_json::to_vec(&c).unwrap()).unwrap();

    let (a, b) = (d.join("a"), d.join("b"));
    for (ckpt, out) in [(&plain, &a), (&tasked, &b)] {
        let args: Vec<&str> = DEBERTA.iter().copied().chain([ckpt.to_str().unwrap(), out.to_str().unwrap()]).collect();
        import::cli(&args).unwrap();
    }
    let names = &json(&b.join("manifest.json"))["artifacts"][0]["tensor_names"];
    let names = names.as_object().unwrap();
    assert_eq!(names.len(), turbo_bundle::deberta::TENSOR_ROLES.len());
    assert!(names.values().all(|n| n.as_str().unwrap().starts_with("deberta.")), "{names:?}");
    let (ra, rb) =
        (reference(&a.join("reference/reference.safetensors")), reference(&b.join("reference/reference.safetensors")));
    assert_eq!(ra.ids, rb.ids);
    assert_eq!(ra.vectors, rb.vectors, "the prefixed encoder computes other vectors");
}

#[test]
fn a_template_with_only_a_leading_special_imports_with_bos_alone() {
    // #3853: the special before $TEXT is BOS and nothing is EOS.
    let d = scratch("bos-only").until_exit();
    let ckpt = tiny_bert(&d);
    let path = ckpt.join("tokenizer.json");
    let mut tok = json(&path);
    tok["post_processor"]["single"].as_array_mut().unwrap().truncate(2);
    std::fs::write(&path, serde_json::to_vec(&tok).unwrap()).unwrap();
    let out = d.join("bundle");
    import::import(&ckpt, &out, &import::Options::default()).unwrap();
    let m = json(&out.join("manifest.json"));
    assert_eq!(m["tokenizer"]["template"], serde_json::json!(["[CLS]", "$TEXT"]));
    let roles: Vec<&str> =
        m["tokenizer"]["special_tokens"].as_array().unwrap().iter().map(|s| s["role"].as_str().unwrap()).collect();
    assert!(roles.contains(&"SPECIAL_BOS") && !roles.contains(&"SPECIAL_EOS"), "{roles:?}");
}
