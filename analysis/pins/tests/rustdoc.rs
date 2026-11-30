//! Public `rustdoc` verification across the `analysis` crates whose `lib.rs`
//! headers deny broken intra-doc links, private intra-doc links, bare URLs,
//! and redundant explicit link targets. Clears `RUSTDOCFLAGS` so crate-level
//! attributes enforce link hygiene under `cargo test`, strips ambient color
//! and target overrides, and checks that intra-doc links resolve to HTML
//! anchors.

use std::fs;
use std::path::Path;
use std::process::Command;

use turbo_scratch::Scratch;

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

const EXPECTED_HTML_SNIPPETS: &[(&str, &str)] = &[
    ("turbo_goldens_tool/pooled/index.html", "the <code>[CLS]</code> row"),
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
    ("turbo_depparse/struct.SwapOracle.html", "SwapOracle"),
    ("turbo_relation/gliner2/index.html", r#"href="../zeroshot/trait.RelationScorer.html""#),
    ("turbo_relation/glirel/index.html", r#"href="../zeroshot/trait.RelationScorer.html""#),
    ("turbo_sat/fallback/index.html", r#"href="../annotator/struct.SatAnnotator.html""#),
];

#[test]
fn public_rustdoc_builds_cleanly_and_resolves_intra_doc_links() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let target_dir =
        Scratch::at(Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("analysis-rustdoc-{}", std::process::id())));

    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(&workspace_root)
        .env("CARGO_TARGET_DIR", target_dir.path())
        .env("CARGO_TERM_COLOR", "never")
        .env_remove("CARGO_TERM_QUIET")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("FORCE_COLOR")
        .env_remove("CARGO_BUILD_TARGET")
        .env_remove("CARGO_BUILD_TARGET_DIR")
        .env_remove("RUSTDOCFLAGS")
        .env_remove("CARGO_ENCODED_RUSTDOCFLAGS")
        .env_remove("CARGO_BUILD_RUSTDOCFLAGS")
        .args(["doc", "--color", "never", "--locked", "--offline", "--no-deps"]);
    for pkg in PACKAGES {
        cmd.args(["-p", pkg]);
    }

    let output = cmd.output().expect("cargo doc executes");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc failed:\n{stderr}");
    assert!(!stderr.contains("warning:"), "cargo doc emitted warnings:\n{stderr}");

    let doc_root = target_dir.join("doc");
    for &(rel_path, snippet) in EXPECTED_HTML_SNIPPETS {
        let html_path = doc_root.join(rel_path);
        let html = fs::read_to_string(&html_path)
            .unwrap_or_else(|e| panic!("expected generated doc page {}: {e}", html_path.display()));
        assert!(html.contains(snippet), "{rel_path} missing expected snippet {snippet}");
    }
}
