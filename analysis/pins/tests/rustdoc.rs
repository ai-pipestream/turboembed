//! Hermetic `rustdoc` verification across the 10 `analysis` crates whose
//! crate roots (`src/lib.rs` and `analysis/goldens-tool/src/main.rs`) deny
//! broken intra-doc links, private intra-doc links, bare URLs, redundant
//! explicit link targets, and invalid HTML tags. Strips ambient color, target,
//! and `RUSTDOCFLAGS` overrides so crate-level attributes enforce link hygiene
//! across public, `--document-private-items`, and optional `fuzz` feature
//! builds, and checks rendered HTML anchors.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use turbo_scratch::Scratch;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

const STRIPPED_ENV: &[&str] = &[
    "CARGO_TERM_QUIET",
    "CLICOLOR_FORCE",
    "FORCE_COLOR",
    "CARGO_BUILD_TARGET",
    "CARGO_BUILD_TARGET_DIR",
    "RUSTDOCFLAGS",
    "CARGO_ENCODED_RUSTDOCFLAGS",
    "CARGO_BUILD_RUSTDOCFLAGS",
];

const PACKAGES: &[&str] = &[
    "turbo-goldens-tool",
    "turbo-train-components",
    "turbo-query",
    "turbo-entity-linker",
    "turbo-schema-extract",
    "turbo-geo",
    "turbo-langspan",
    "turbo-depparse",
    "turbo-relation",
    "turbo-sat",
];

const PUBLIC_HTML_SNIPPETS: &[(&str, &str)] = &[
    ("turbo_goldens_tool/pooled/index.html", "the <code>[CLS]</code> row"),
    ("turbo_goldens/index.html", "<code>turbo-goldens</code>: makes and checks"),
    (
        "turbo_train_components/langdetect/index.html",
        r#"href="context/struct.ContextGenerator.html#method.training_features""#,
    ),
    ("turbo_query/annotators/index.html", r#"href="struct.QueryGrammarAnnotator.html""#),
    ("turbo_query/annotators/index.html", "<code>turbo_grammar::GrammarAnnotator</code>"),
    ("turbo_entity_linker/struct.FuzzyLookupWork.html", "<code>FuzzyAliasIndex::for_each_candidate</code>"),
    ("turbo_entity_linker/kb/struct.KnowledgeBase.html", "<code>Self::fuzzy_match_entities</code>"),
    ("turbo_schema_extract/model/struct.Pass.html", r#"href="../decode/fn.decode.html""#),
    ("turbo_geo/fn.english_country.html", "(<code>country_code_for_name</code>)"),
    ("turbo_langspan/decode/struct.Decoder.html", r#"href="struct.Decoder.html#method.decode""#),
    ("turbo_relation/gliner2/index.html", r#"href="../zeroshot/trait.RelationScorer.html""#),
    ("turbo_relation/glirel/index.html", r#"href="../zeroshot/trait.RelationScorer.html""#),
    ("turbo_sat/fallback/index.html", r#"href="../annotator/struct.SatAnnotator.html""#),
];

const PRIVATE_HTML_SNIPPETS: &[(&str, &str)] = &[
    ("turbo_geo/linker/policy/index.html", r#"href="../struct.GeoEntityLinker.html""#),
    ("turbo_depparse/swap/index.html", r#"href="https://aclanthology.org/P09-1040/""#),
    ("turbo_goldens/index.html", r#"href="struct.Options.html""#),
];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, packages: &[&str], extra_args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root).env("CARGO_TARGET_DIR", target_dir).env("CARGO_TERM_COLOR", "never").args([
        "doc",
        "--color",
        "never",
        "--locked",
        "--offline",
        "--no-deps",
    ]);
    for pkg in packages {
        cmd.args(["-p", pkg]);
    }
    cmd.args(extra_args);
    for var in STRIPPED_ENV {
        cmd.env_remove(var);
    }
    cmd.output().expect("cargo doc executes")
}

fn assert_clean_doc(output: &Output, mode: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
}

fn assert_html_snippets(doc_root: &Path, snippets: &[(&str, &str)], mode: &str) {
    for &(rel_path, snippet) in snippets {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("({mode}) expected generated doc page {}: {e}", html_path.display()));
        assert!(html.contains(snippet), "({mode}) {rel_path} missing expected snippet {snippet}");
    }
}

#[test]
fn rustdoc_builds_cleanly_across_public_private_and_feature_modes() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("analysis-rustdoc-{}-{run_id}", std::process::id())),
    );
    let doc_root = target_dir.join("doc");

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), PACKAGES, &[]);
    assert_clean_doc(&public_out, "public-default");
    assert_html_snippets(&doc_root, PUBLIC_HTML_SNIPPETS, "public-default");
    for unexposed in
        ["turbo_geo/linker/policy/index.html", "turbo_depparse/swap/index.html", "turbo_goldens_tool/fuzz/index.html"]
    {
        assert!(!doc_root.join(unexposed).exists(), "public-default unexpectedly generated {unexposed}");
    }

    let private_out = run_cargo_doc(&workspace_root, target_dir.path(), PACKAGES, &["--document-private-items"]);
    assert_clean_doc(&private_out, "private-default");
    assert_html_snippets(&doc_root, PRIVATE_HTML_SNIPPETS, "private-default");
    assert!(
        !doc_root.join("turbo_goldens_tool/fuzz/index.html").exists(),
        "private-default unexpectedly documented feature-gated fuzz module"
    );

    let public_fuzz_out =
        run_cargo_doc(&workspace_root, target_dir.path(), &["turbo-goldens-tool"], &["--features", "fuzz"]);
    assert_clean_doc(&public_fuzz_out, "public-fuzz");
    assert!(
        doc_root.join("turbo_goldens_tool/fuzz/index.html").is_file(),
        "public-fuzz did not generate turbo_goldens_tool/fuzz/index.html"
    );

    let private_fuzz_out = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        &["turbo-goldens-tool"],
        &["--features", "fuzz", "--document-private-items"],
    );
    assert_clean_doc(&private_fuzz_out, "private-fuzz");
}
