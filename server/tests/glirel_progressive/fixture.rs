use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use turbo_scratch::Scratch;

use turbo::deberta::package::{PackageManifest, digest};
use turbo_relation::glirel::prompt::Specials;

#[allow(dead_code)]
pub const SPECIALS: Specials = Specials { cls: 1, sep: 2, rel: 14 };

fn encoder_config(max_sequence: usize) -> turbo::deberta::Config {
    turbo::deberta::Config {
        hidden: 32,
        intermediate: 48,
        heads: 2,
        layers: 2,
        vocabulary: 800,
        max_sequence,
        position_buckets: 8,
        max_relative_positions: 32,
        layer_norm_eps: 1e-7,
    }
}

#[allow(dead_code)]
pub fn write_unsealed(dir: &Path, license: &str, max_sequence: usize, max_words: usize) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    fs::create_dir_all(dir.join("encoder")).unwrap();
    let config = encoder_config(max_sequence);
    let raw = fs::read(root.join("analysis/relation/tests/fixtures/glirel/reduced.safetensors")).unwrap();
    let weights = turbo_bundle::deberta::convert(&config, &raw, "token_rep_layer.bert_layer.model.").unwrap();
    let spm = fs::read(root.join("testdata/sentencepiece/unigram-identity.model")).unwrap();
    let revision = "3".repeat(40);
    let encoder = PackageManifest {
        version: 1,
        config,
        source_repository: "fixture/glirel".into(),
        source_revision: revision.clone(),
        source_license: license.into(),
        weights_sha256: digest(&weights),
    };
    fs::write(dir.join("encoder/deberta.json"), serde_json::to_vec(&encoder).unwrap()).unwrap();
    fs::write(dir.join("encoder/weights.safetensors"), &weights).unwrap();
    fs::write(dir.join("heads.safetensors"), &raw).unwrap();
    fs::write(dir.join("spm.model"), &spm).unwrap();
    let meta = serde_json::json!({
        "version": 1,
        "repository": "fixture/glirel",
        "revision": revision,
        "license": license,
        "sha256": digest(&raw),
        "heads_sha256": digest(&raw),
        "spm_sha256": digest(&spm),
        "cls": SPECIALS.cls,
        "sep": SPECIALS.sep,
        "rel": SPECIALS.rel,
        "max_words": max_words,
    });
    fs::write(dir.join("glirel.json"), serde_json::to_vec(&meta).unwrap()).unwrap();
}

#[allow(dead_code)]
pub fn write_sealed(dir: &Path, license: &str, max_sequence: usize, max_words: usize) {
    write_unsealed(dir, license, max_sequence, max_words);
    let enc: PackageManifest = serde_json::from_slice(&fs::read(dir.join("encoder/deberta.json")).unwrap()).unwrap();
    let weights = fs::read(dir.join("encoder/weights.safetensors")).unwrap();
    let spm = fs::read(dir.join("spm.model")).unwrap();
    fs::remove_file(dir.join("spm.model")).unwrap();
    turbo_bundle::deberta::write_core_bundle(
        &enc.config,
        &weights,
        &spm,
        (&enc.source_repository, &enc.source_revision, &enc.source_license),
        dir,
    )
    .unwrap();
    turbo_bundle::glirel::verify_package(dir).unwrap();
}

#[allow(dead_code)]
pub fn package() -> PathBuf {
    static PACKAGE: OnceLock<PathBuf> = OnceLock::new();
    PACKAGE
        .get_or_init(|| {
            let dir =
                Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-glirel-package-{}", std::process::id())));
            write_unsealed(&dir, "Apache-2.0", 128, 512);
            dir.until_exit()
        })
        .clone()
}

#[allow(dead_code)]
pub fn package_with_core() -> PathBuf {
    static PACKAGE: OnceLock<PathBuf> = OnceLock::new();
    PACKAGE
        .get_or_init(|| {
            let dir =
                Scratch::at(std::env::temp_dir().join(format!("turbo-kserve-glirel-core-pkg-{}", std::process::id())));
            write_sealed(&dir, "Apache-2.0", 128, 512);
            dir.until_exit()
        })
        .clone()
}
