//! The light server build links what KServe v2, the catalog and
//! ProjectChunks need and nothing else of the workspace (#2428,
//! docs/kserve-lite.md). The graph is Cargo's own: `cargo tree` resolves
//! `turbo-kserve --no-default-features --features kserve-lite` with the
//! features each crate gets in that build, which `cargo metadata` does not
//! tell (it resolves the whole workspace as one build).

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;

/// The workspace crates the light build links. A crate that joins this
/// list joins every light binary: add it here only when embedding, the
/// catalog or chunk projection needs it, and otherwise put its use in the
/// server behind the `full` feature.
const LITE: [&str; 43] = [
    "turbo",
    "turbo-analysis",
    "turbo-analysis-embed",
    "turbo-analysis-layers",
    "turbo-calibration",
    "turbo-chunker",
    "turbo-coref",
    "turbo-doccat",
    "turbo-encoding",
    "turbo-encoding-layers",
    "turbo-formats",
    "turbo-geo",
    "turbo-glossary",
    "turbo-glossary-layers",
    "turbo-hunspell",
    "turbo-kserve",
    "turbo-langdetect",
    "turbo-lemmatizer",
    "turbo-matcher",
    "turbo-maxent",
    "turbo-morfologik",
    "turbo-ngram",
    "turbo-normalize",
    "turbo-normalize-layers",
    "turbo-numeric",
    "turbo-pii",
    "turbo-random",
    "turbo-sentdetect",
    "turbo-sequence",
    "turbo-sha256",
    "turbo-stem",
    "turbo-stem-layers",
    "turbo-stopword",
    "turbo-stopword-layers",
    "turbo-tokenize",
    "turbo-tokenize-layers",
    "turbo-train",
    "turbo-trainer",
    "turbo-unicode",
    "turbo-us-zip",
    "turbo-vector-index",
    "turbo-zoo",
    "turbo-zstd",
];

/// The packages `turbo-kserve` links in the build `features` select:
/// normal dependencies only, each with the features that build gives it.
fn linked(root: &Path, features: &[&str]) -> BTreeSet<String> {
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["tree", "--locked", "-p", "turbo-kserve", "-e", "normal", "--prefix", "none", "--format", "{p}"])
        .args(features)
        .output()
        .expect("Cargo resolves the server's dependencies");
    assert!(out.status.success(), "cargo tree {features:?}: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    text.lines().filter_map(|line| line.split_whitespace().next()).map(str::to_owned).collect()
}

/// The workspace's own package names and the server's feature table.
fn workspace(root: &Path) -> (BTreeSet<String>, serde_json::Value) {
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["metadata", "--offline", "--no-deps", "--format-version", "1"])
        .output()
        .expect("Cargo reads workspace manifests");
    assert!(out.status.success(), "Cargo metadata: {}", String::from_utf8_lossy(&out.stderr));
    let metadata: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let packages = metadata["packages"].as_array().unwrap();
    let names = packages.iter().map(|p| p["name"].as_str().unwrap().to_owned()).collect();
    let server = packages.iter().find(|p| p["name"] == "turbo-kserve").expect("the server is a workspace package");
    (names, server["features"].clone())
}

fn names(features: &serde_json::Value, feature: &str) -> Vec<String> {
    let list = features[feature].as_array().unwrap_or_else(|| panic!("turbo-kserve has a `{feature}` feature"));
    list.iter().map(|f| f.as_str().unwrap().to_owned()).collect()
}

#[test]
fn the_light_server_links_only_what_embedding_and_chunking_need() {
    let root = crate::common::workspace();
    let (members, features) = workspace(&root);
    let lite = linked(&root, &["--no-default-features", "--features", "kserve-lite"]);
    let ours: Vec<&str> = lite.iter().map(String::as_str).filter(|name| members.contains(*name)).collect();
    assert_eq!(
        ours, LITE,
        "the workspace crates `turbo-kserve --no-default-features --features kserve-lite` links changed: \
         gate a new one behind the server's `full` feature, or list it in LITE if the light build needs it"
    );
    // TurboQuant storage serves the search indexes, which are full-only,
    // and its crate is the one git dependency of the workspace.
    assert!(!lite.contains("turbovec"), "the light build links turbovec");

    // What `full` adds by name is out of the light build and in the
    // default one, so the listing above reads the graph of each build
    // and not one graph twice.
    let full = linked(&root, &[]);
    let optional: Vec<String> =
        names(&features, "full").iter().filter_map(|f| f.strip_prefix("dep:")).map(str::to_owned).collect();
    assert!(optional.len() >= 16, "the crates only the full build links: {optional:?}");
    for name in &optional {
        assert!(members.contains(name), "{name} is a workspace crate");
        assert!(!lite.contains(name), "the light build links {name}");
        assert!(full.contains(name), "the default build links {name}");
    }
    assert!(full.contains("turbovec"), "the default build keeps TurboQuant storage");
    assert!(lite.is_subset(&full), "only in the light build: {:?}", lite.difference(&full).collect::<Vec<_>>());
}

/// The default build is the full build, and the light preset turns on
/// nothing of it: a plain `cargo build -p turbo-kserve` serves what it
/// served before the light build existed.
#[test]
fn the_default_server_build_is_the_full_one() {
    let (_, features) = workspace(&crate::common::workspace());
    let default = names(&features, "default");
    assert_eq!(default, ["full", "catalog-http", "tls"]);
    let lite = names(&features, "kserve-lite");
    assert_eq!(lite, ["catalog-http", "tls"]);
}
