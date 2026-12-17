//! The light server build links what KServe v2, the catalog and
//! ProjectChunks need and nothing else of the workspace (#2428,
//! docs/kserve-lite.md). The graph is Cargo's own: `cargo tree` resolves
//! `turbo-kserve --no-default-features --features kserve-lite` with the
//! features each crate gets in that build, which `cargo metadata` does not
//! tell (it resolves the whole workspace as one build).
//!
//! The light build also refuses the settings of the services it does not
//! serve. Every `TURBO_KSERVE_*` variable the server's source names must
//! be one it refuses or one listed here as kept, so a new full-only
//! variable cannot be accepted and ignored by a light server.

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

/// The workspace's packages, as their manifests declare them.
fn packages(root: &Path) -> Vec<serde_json::Value> {
    let out = Command::new(env!("CARGO"))
        .current_dir(root)
        .args(["metadata", "--offline", "--no-deps", "--format-version", "1"])
        .output()
        .expect("Cargo reads workspace manifests");
    assert!(out.status.success(), "Cargo metadata: {}", String::from_utf8_lossy(&out.stderr));
    let metadata: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    metadata["packages"].as_array().unwrap().clone()
}

/// The workspace's own package names and the server's feature table.
fn workspace(root: &Path) -> (BTreeSet<String>, serde_json::Value) {
    let packages = packages(root);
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

/// The default build is the full build with the workbench, and the light
/// preset turns on nothing of either: a plain `cargo build -p
/// turbo-kserve` serves what it served before the light build existed.
#[test]
fn the_default_server_build_is_the_full_one() {
    let (_, features) = workspace(&crate::common::workspace());
    let default = names(&features, "default");
    assert_eq!(default, ["full", "catalog-http", "tls", "workbench"]);
    let lite = names(&features, "kserve-lite");
    assert_eq!(lite, ["catalog-http", "tls"]);
}

/// The workbench page and its bridge (`--workbench-listen`, docs/demo.md)
/// are in the default build alone: a server built without the `workbench`
/// feature, full or light, links no page. The feature is a build of the
/// full server, so asking for it never makes a light server with a page.
#[test]
fn only_a_build_with_the_workbench_feature_links_the_page() {
    let root = crate::common::workspace();
    let (_, features) = workspace(&root);
    assert_eq!(names(&features, "workbench"), ["full", "dep:turbo-web"]);
    assert!(linked(&root, &[]).contains("turbo-web"), "the default build serves the workbench");
    for build in [
        &["--no-default-features", "--features", "full,catalog-http,tls"][..],
        &["--no-default-features", "--features", "kserve-lite"],
        &["--no-default-features"],
    ] {
        assert!(!linked(&root, build).contains("turbo-web"), "{build:?} links the workbench page");
    }
    // The page's crate is a gRPC client of the server and links none of
    // it: of the workspace it takes the manual's renderer alone, which
    // takes the Markdown parser alone.
    let ours = |name: &str| {
        let package = packages(&root).into_iter().find(|p| p["name"] == name).expect("a member of the workspace");
        let needs = package["dependencies"].as_array().unwrap().iter().map(|d| d["name"].as_str().unwrap().to_owned());
        needs.filter(|d| d.starts_with("turbo")).collect::<Vec<_>>()
    };
    assert_eq!(ours("turbo-web"), ["turbo-manual"]);
    assert_eq!(ours("turbo-manual"), ["turbo-markdown-parser"]);
}

/// A crate that takes the server without its default features gets the
/// light build unless it names `full`, and then every call but KServe,
/// the catalog and ProjectChunks answers UNIMPLEMENTED under it. So such
/// a dependency says which build it means.
#[test]
fn a_crate_that_drops_the_server_defaults_names_its_build() {
    let mut dropped = 0;
    for package in packages(&crate::common::workspace()) {
        for dep in package["dependencies"].as_array().unwrap() {
            if dep["name"] != "turbo-kserve" || dep["uses_default_features"] != false {
                continue;
            }
            dropped += 1;
            let named = dep["features"].as_array().unwrap();
            assert!(
                named.iter().any(|f| f == "full" || f == "kserve-lite"),
                "{} takes turbo-kserve with `default-features = false` and features {named:?}: that is the \
                 light build, so name `full` (every service) or `kserve-lite` in its features",
                package["name"]
            );
        }
    }
    assert!(dropped >= 2, "the bench and an example drop the server's defaults: found {dropped}");
}

/// Where the light build lists the variables it refuses at start.
const REFUSALS: &str = "server/src/config/lite.rs";

/// The `TURBO_KSERVE_*` variables the light build does not refuse, each
/// without that prefix: it reads each as the full build does. A new
/// variable goes here when the light build serves what it configures, and
/// in `VARIABLES` of `server/src/config/lite.rs` when it does not; one that
/// is in neither would be accepted and ignored by a light server.
const LITE_KEEPS: [&str; 34] = [
    "ADMIN",
    "ADMIN_BEARER_TOKENS",
    "BATCHING",
    "BEARER_TOKENS",
    "BUILD_COMMIT",
    "BUNDLE_DEVICE",
    "BUNDLE_DIR",
    "CATALOG_DATA",
    "CATALOG_DIR",
    "CATALOG_INDEX",
    "CATALOG_PREFETCH",
    "CATALOG_STORE",
    "CATALOG_USER",
    "CONFIG",
    "DRIVE_CLIENT_ID",
    "DRIVE_CLIENT_SECRET",
    "DRIVE_REDIRECT",
    "HEALTH_TLS",
    "HEALTH_TLS_CA",
    "HEALTH_TLS_CERT",
    "HEALTH_TLS_KEY",
    "HEALTH_TLS_NAME",
    "HTTP_LISTEN",
    "LISTEN",
    "MAX_MESSAGE_BYTES",
    "MAX_STREAM_BYTES",
    "METRICS_LISTEN",
    "MODELS",
    "PII_OUTPUT_ALLOW",
    "TLS",
    "TLS_CERT",
    "TLS_CLIENT_CA",
    "TLS_KEY",
    "ZOO",
];

/// Every `TURBO_KSERVE_NAME` written in `text`. A name ending in `_` is a
/// family written as a prefix (`TURBO_KSERVE_SINK_*`), not a variable.
pub fn variables(text: &str) -> BTreeSet<String> {
    const PREFIX: &str = "TURBO_KSERVE_";
    let mut out = BTreeSet::new();
    let mut rest = text;
    while let Some(at) = rest.find(PREFIX) {
        let name = &rest[at..];
        let end =
            name.find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')).unwrap_or(name.len());
        if end > PREFIX.len() && !name[..end].ends_with('_') {
            out.insert(name[..end].to_owned());
        }
        rest = &name[end.max(PREFIX.len())..];
    }
    out
}

/// The names in the `VARIABLES` list of the light build's refusals.
pub fn refused(lite: &str) -> BTreeSet<String> {
    let list = lite.split_once("const VARIABLES").expect("config/lite.rs lists VARIABLES").1;
    variables(list.split_once("];").expect("the list ends").0)
}

#[test]
fn every_server_variable_is_refused_or_kept_by_the_light_build() {
    let root = crate::common::workspace();
    let files = crate::common::git(&root, &["ls-files", "--", "server/src"]);
    let mut named = BTreeSet::new();
    let mut read = 0;
    for path in files.lines().filter(|p| p.ends_with(".rs")) {
        named.extend(variables(&std::fs::read_to_string(root.join(path)).unwrap()));
        read += 1;
    }
    assert!(read > 100 && named.len() >= 50, "{read} server sources name {} variables", named.len());
    let refused = refused(&std::fs::read_to_string(root.join(REFUSALS)).unwrap());
    assert!(refused.len() >= 19, "{refused:?}");
    let keeps: BTreeSet<String> = LITE_KEEPS.iter().map(|k| format!("TURBO_KSERVE_{k}")).collect();
    let both: Vec<&String> = keeps.intersection(&refused).collect();
    assert!(both.is_empty(), "both kept and refused by the light build: {both:?}");
    let neither: Vec<&String> = named.iter().filter(|n| !keeps.contains(*n) && !refused.contains(*n)).collect();
    assert!(
        neither.is_empty(),
        "the server names {neither:?}, which the light build neither refuses ({REFUSALS}, VARIABLES) nor is listed \
         as reading (LITE_KEEPS): a light server would accept and ignore a full-only setting"
    );
    let stale: Vec<&String> = keeps.difference(&named).collect();
    assert!(stale.is_empty(), "LITE_KEEPS names what no server source does: {stale:?}");
}

#[test]
fn the_variable_scan_reads_names_and_skips_family_prefixes() {
    let text = "env(\"TURBO_KSERVE_LISTEN\") or TURBO_KSERVE_TLS_CERT, every TURBO_KSERVE_SINK_* and TURBO_KSERVE_";
    let found: Vec<String> = variables(text).into_iter().collect();
    assert_eq!(found, ["TURBO_KSERVE_LISTEN", "TURBO_KSERVE_TLS_CERT"]);
    let list = "const FLAGS: [&str; 1] = [\"TURBO_KSERVE_A\"];\nconst VARIABLES: [&str; 2] = [\n    \
                \"TURBO_KSERVE_SINK_ENDPOINT\",\n    \"TURBO_KSERVE_PII_GRANTS\",\n];\nfn f() { \"TURBO_KSERVE_B\" }";
    let found: Vec<String> = refused(list).into_iter().collect();
    assert_eq!(found, ["TURBO_KSERVE_PII_GRANTS", "TURBO_KSERVE_SINK_ENDPOINT"]);
}
