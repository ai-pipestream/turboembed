//! The Spanish and Catalan AnCora token split heads of #1705 and the zoo
//! entries that list them (#1802): each entry's training data and
//! attribution come from its receipt, and the reason it ships, level with
//! the majority baseline overall and ahead of it on unseen words, holds
//! in the receipt.

use std::path::Path;

use turbo::manifest::HeadKind;
use turbo_trainer_recipes::receipt::{Receipt, SCHEMA};
use turbo_zoo::{Component, Kind, LicenceClass};

/// The sealed `FacebookAI/xlm-roberta-base` bundle both heads read.
const XLMR_MANIFEST: &str = "4c5a35e444094f547df03c0e1745a0d13375f17e06430f1d2dd0c185a643ad52";

/// Zoo id, language, receipt, corpus id, and the head's weights as #1705
/// records them.
const HEADS: [(&str, &str, &str, &str, &str); 2] = [
    (
        "turbo-es-ancora-split-xlm-roberta-base-1",
        "es",
        "es-ancora-split.json",
        "ud-es-ancora-split",
        "bad96cf84eebba5ed0b1aeb7c6388ce342492f1e88928d6dfaa38bf38c95d2b7",
    ),
    (
        "turbo-ca-ancora-split-xlm-roberta-base-1",
        "ca",
        "ca-ancora-split.json",
        "ud-ca-ancora-split",
        "8b9b8399fc4ef15d3da3f4eb0924d719a0cfab15a3c905b32dc418521a224e36",
    ),
];

fn receipt(name: &str) -> Receipt {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("records/1705").join(name);
    serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn the_receipts_are_the_1705_heads_and_justify_shipping_them() {
    for (id, _, file, corpus, head_sha256) in HEADS {
        let r = receipt(file);
        assert_eq!(r.schema, SCHEMA);
        assert_eq!(r.corpus.id, corpus);
        assert_eq!(r.corpus.spdx, "CC-BY-4.0");
        let head = r.head.as_ref().unwrap();
        assert_eq!((head.name.as_str(), head.kind), ("words", HeadKind::TokenSplit));
        assert_eq!(r.encoder.as_ref().unwrap().manifest_sha256, XLMR_MANIFEST);
        assert!(r.outputs.iter().any(|o| o.path == "head.safetensors" && o.sha256 == head_sha256), "{id}");
        let model = r.eval.model.as_ref().unwrap();
        let c = r.eval.comparison.as_ref().unwrap();
        assert!(c.low < 0.0 && 0.0 < c.high, "{id}: level with the baseline, {c:?}");
        assert!(model.unseen_accuracy() > r.eval.baseline.unseen_accuracy(), "{id}: ahead on unseen words");
    }
}

#[test]
fn each_zoo_entry_is_its_receipts_bundle() {
    let index = turbo_zoo::Index::builtin();
    for (id, language, file, _, _) in HEADS {
        let r = receipt(file);
        let a = index.list().iter().find(|a| a.id.as_str() == id).unwrap_or_else(|| panic!("{id} is listed"));
        assert_eq!(
            (a.kind, a.component, a.language.as_ref().map(|l| l.as_str())),
            (Kind::Head, Some(Component::Tokenizer), Some(language))
        );
        assert_eq!((a.class, a.computed_class()), (LicenceClass::Permissive, LicenceClass::Permissive));
        assert_eq!(a.trained_on.len(), 1);
        assert_eq!(a.trained_on[0].name, r.corpus.name);
        assert_eq!(a.trained_on[0].license.to_string(), r.corpus.spdx);
        let attribution = a.attribution.as_deref().unwrap();
        let credit = r.corpus.attribution.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(attribution.starts_with(&credit), "{attribution}");
        let score = format!("test accuracy {:.4}", r.eval.model.as_ref().unwrap().score());
        assert!(attribution.contains(&score), "{attribution} lacks {score}");
        let paths: Vec<&str> = a.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            ["manifest.json", "reference/reference.safetensors", "tokenizer.json", "weights/model.safetensors"]
        );
        // Release assets are flat: each file is the basename of its path.
        for f in &a.files {
            let base = f.path.as_str().rsplit('/').next().unwrap();
            let want = format!("https://github.com/ai-pipestream/turboembed/releases/download/{id}/{base}");
            assert_eq!(f.url.to_string(), want);
        }
    }
}
