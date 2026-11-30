//! Hermetic `rustdoc` verification for `turbo-analysis`, `turbo-tokenize`,
//! `turbo-sentdetect`, `turbo-grammar`, `turbo-chunker`, and
//! `turbo-train-recipes`: documents cross-crate `turbo-depparse` and
//! `turbo-formats` prerequisites in a scratch target, then verifies library and
//! binary crate documentation across public, `--no-default-features`,
//! `--all-features`, and `--document-private-items` passes with ambient color,
//! target, and `RUSTDOCFLAGS` overrides stripped.

use std::fs;
use std::path::{Path, PathBuf};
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
    "CARGO_BUILD_RUSTDOCFLAGS",
];

const PACKAGES: &[&str] =
    &["turbo-analysis", "turbo-tokenize", "turbo-sentdetect", "turbo-grammar", "turbo-chunker", "turbo-train-recipes"];

const PREREQ_PAGES: &[&str] = &[
    "turbo_depparse/graph/struct.DependencyGraph.html",
    "turbo_formats/masc/document/struct.MascSentence.html",
    "turbo_formats/masc/document/struct.MascDocument.html",
];

const PRIVATE_PHRASE_SLOP_PAGE: &str = "turbo_chunker/terms/posting/ext/constant.MAX_PHRASE_SLOP.html";

const UNEXPORTED_IN_PUBLIC_DOCS: &[&str] = &[
    "turbo_tokenize/constant.WHITESPACE_DEFINITION.html",
    "turbo_tokenize/complex/zerotrie/index.html",
    "turbo_grammar/lang/en/time/index.html",
    "turbo_grammar/lang/es/split/index.html",
    "turbo_grammar/lang/nl/split/index.html",
    "turbo_chunker/drift/index.html",
    PRIVATE_PHRASE_SLOP_PAGE,
    "turbo_chunker/terms/posting/ext/index.html",
];

const PUBLIC_TOP_DOC_CHECKS: &[(&str, &[&str])] = &[
    (
        "turbo_analysis/markup/index.html",
        &[
            r#"<a href="../text/struct.Alignment.html" title="struct turbo_analysis::text::Alignment"><code>Alignment</code></a>"#,
        ],
    ),
    (
        "turbo_analysis/span/struct.TextSpans.html",
        &[
            r#"<a href="struct.Spans.html" title="struct turbo_analysis::span::Spans"><code>Spans&lt;L&gt;</code></a>"#,
            r#"<a href="struct.Spans.html#method.text_spans" title="method turbo_analysis::span::Spans::text_spans"><code>Spans::text_spans</code></a>"#,
        ],
    ),
    (
        "turbo_tokenize/index.html",
        &[r#"<a href="unit/index.html" title="mod turbo_tokenize::unit"><code>unit</code></a>"#],
    ),
    (
        "turbo_tokenize/uax29/index.html",
        &[r#"<a href="word_type/index.html" title="mod turbo_tokenize::uax29::word_type"><code>word_type</code></a>"#],
    ),
    ("turbo_tokenize/complex/index.html", &["<li><code>zerotrie</code>: the trie"]),
    ("turbo_tokenize/complex/dictionary/index.html", &["stored in a <code>zerotrie</code>\ntrie"]),
    (
        "turbo_sentdetect/rules/fallback/index.html",
        &[
            r#"comes out of <a href="../struct.RuleSplitter.html" title="struct turbo_sentdetect::rules::RuleSplitter"><code>RuleSplitter</code></a>"#,
            "attached to a <a href=\"../struct.RuleSplitter.html\" title=\"struct turbo_sentdetect::rules::RuleSplitter\"><code>RuleSplitter</code></a>\nor <a href=\"../struct.RuleSentenceDetector.html\" title=\"struct turbo_sentdetect::rules::RuleSentenceDetector\"><code>RuleSentenceDetector</code></a>",
        ],
    ),
    (
        "turbo_grammar/index.html",
        &[r#"<a href="unit/index.html" title="mod turbo_grammar::unit"><code>unit</code></a>"#],
    ),
    (
        "turbo_grammar/time/index.html",
        &[r#"<a href="resolve/index.html" title="mod turbo_grammar::time::resolve"><code>resolve</code></a>"#],
    ),
    (
        "turbo_grammar/time/spec/index.html",
        &[
            r#"<a href="../resolve/fn.resolve.html" title="fn turbo_grammar::time::resolve::resolve"><code>super::resolve</code></a>"#,
        ],
    ),
    ("turbo_grammar/lang/es/index.html", &["pieces (<code>split</code>)."]),
    ("turbo_grammar/lang/nl/index.html", &["glued pieces (<code>split</code>)."]),
    (
        "turbo_chunker/strategy/index.html",
        &[
            r#"<a href="../struct.StructureBoundaries.html" title="struct turbo_chunker::StructureBoundaries"><code>StructureBoundaries</code></a>"#,
        ],
    ),
    (
        "turbo_chunker/fn.sentiment_shift.html",
        &[r#"<a href="fn.drift.html" title="fn turbo_chunker::drift"><code>drift</code></a>"#],
    ),
    (
        "turbo_chunker/projection/struct.BoundaryDriftCurve.html",
        &[
            r#"computation of <a href="../fn.drift.html" title="fn turbo_chunker::drift"><code>crate::drift</code></a> with every"#,
            r#"what <a href="../fn.drift.html" title="fn turbo_chunker::drift"><code>crate::drift</code></a> returns"#,
        ],
    ),
    ("turbo_train_recipes/card/struct.ChunksCard.html", &["Chunk totals and counts of unplaced chunks"]),
    (
        "turbo_train_recipes/depparse/index.html",
        &[
            r#"<a href="../../turbo_depparse/graph/struct.DependencyGraph.html#method.projectivize" title="method turbo_depparse::graph::DependencyGraph::projectivize"><code>turbo_depparse::DependencyGraph::projectivize</code></a>"#,
            r#"<a href="../../turbo_depparse/graph/struct.DependencyGraph.html#method.deprojectivize" title="method turbo_depparse::graph::DependencyGraph::deprojectivize"><code>turbo_depparse::DependencyGraph::deprojectivize</code></a>"#,
        ],
    ),
    (
        "turbo_train_recipes/namefind/index.html",
        &[
            r#"<a href="../../turbo_formats/masc/document/struct.MascSentence.html#method.entities" title="method turbo_formats::masc::document::MascSentence::entities"><code>turbo_formats::masc::MascSentence::entities</code></a>"#,
            r#"<a href="../../turbo_formats/masc/document/struct.MascDocument.html#method.unplaced_entities" title="method turbo_formats::masc::document::MascDocument::unplaced_entities"><code>turbo_formats::masc::MascDocument::unplaced_entities</code></a>"#,
        ],
    ),
];

const PUBLIC_ITEM_DOC_CHECKS: &[(&str, &[&str])] = &[
    ("turbo_tokenize/struct.TokenizerOptions.html", &["over <code>WHITESPACE_DEFINITION</code> and one byte"]),
    (
        "turbo_chunker/terms/posting/struct.Bm25PostingIndex.html",
        &["movements, capped at <code>MAX_PHRASE_SLOP</code>) and returns"],
    ),
    (
        "turbo_train_recipes/langdetect_web/struct.WebLanguageCard.html",
        &[
            r#"Reads a card written by <a href="fn.write_web_language_dir.html" title="fn turbo_train_recipes::langdetect_web::write_web_language_dir"><code>write_web_language_dir</code></a>."#,
        ],
    ),
    (
        "turbo_train_recipes/struct.Trained.html",
        &[
            "Number of sentences the training reader skipped",
            r#"href="card/struct.ChunksCard.html" title="struct turbo_train_recipes::card::ChunksCard"><code>ChunksCard</code></a> counts retained"#,
        ],
    ),
    ("turbo_train_recipes/error/enum.Error.html", &["expected <code>recorded</code> count."]),
];

const PRIVATE_TOP_DOC_CHECKS: &[(&str, &[&str])] = &[(
    "turbo_grammar/lang/en/time/index.html",
    &[
        r#"<a href="../../../time/resolve/fn.resolve.html" title="fn turbo_grammar::time::resolve::resolve"><code>crate::time::resolve</code></a>"#,
    ],
)];

const BIN_TOP_DOC_CHECKS: &[(&str, &str)] = &[
    (
        "turbo_train_recipes/index.html",
        "<p>Dataset download helpers. Classical model commands are disabled under #1511.</p>",
    ),
    ("turbo_langid_flores/index.html", "<p>Scores a native language model on converted, pinned FLORES+ gold text.</p>"),
    (
        "turbo_langid_train/index.html",
        "<p>Trains the native language model on the checked Tatoeba and FineWeb plans.</p>",
    ),
    (
        "turbo_sentence_eval/index.html",
        "<p>Offline gold-label sentence evaluation. Never downloads or trains anything.</p>",
    ),
];

fn run_cargo_doc(workspace_root: &Path, target_dir: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO"));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .env("CARGO_TERM_COLOR", "never")
        // Cargo merges flag lists from config files; an explicit encoded list takes precedence.
        .env("CARGO_ENCODED_RUSTDOCFLAGS", "")
        .args([
            "doc",
            "--color",
            "never",
            "--config",
            "term.quiet=false",
            "--locked",
            "--offline",
            "--no-deps",
            "--target-dir",
        ])
        .arg(target_dir)
        .args(args);
    for var in STRIPPED_ENV {
        cmd.env_remove(var);
    }
    cmd.output().expect("cargo doc executes")
}

/// Locates the active `doc` output directory in `target_dir`, matching `<target_dir>/doc`
/// when no Cargo target triple is configured and `<target_dir>/<triple>/doc` when
/// `[build] target` is set in Cargo configuration.
fn resolve_doc_root(target_dir: &Path, marker_crate: &str) -> PathBuf {
    let marker = Path::new(marker_crate).join("index.html");
    let mut roots = Vec::new();
    let host_doc = target_dir.join("doc");
    if host_doc.join(&marker).is_file() {
        roots.push(host_doc);
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(target_dir)
        .unwrap_or_else(|e| panic!("read scratch target_dir {}: {e}", target_dir.display()))
        .map(|entry| entry.expect("scratch target_dir entry").path())
        .collect();
    entries.sort();
    for entry in entries {
        if entry.file_name().is_some_and(|name| name != "doc") && entry.is_dir() {
            let target_doc = entry.join("doc");
            if target_doc.join(&marker).is_file() {
                roots.push(target_doc);
            }
        }
    }
    assert_eq!(
        roots.len(),
        1,
        "expected one generated doc root for {marker_crate} under {}, found {roots:?}",
        target_dir.display()
    );
    roots.pop().unwrap()
}

fn package_lib_args(extra: &[&'static str]) -> Vec<&'static str> {
    let mut args = Vec::with_capacity(PACKAGES.len() * 2 + 1 + extra.len());
    for &pkg in PACKAGES {
        args.push("-p");
        args.push(pkg);
    }
    args.push("--lib");
    args.extend_from_slice(extra);
    args
}

fn assert_clean_doc(output: &Output, mode: &str, allow_bin_collision: bool) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "cargo doc ({mode}) failed:\n{stderr}");
    let filtered: String = stderr
        .lines()
        .filter(|line| !(allow_bin_collision && line.starts_with("warning: output filename collision at ")))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!filtered.contains("warning:"), "cargo doc ({mode}) emitted warnings:\n{stderr}");
}

fn top_docblock<'a>(html: &'a str, page: &str) -> &'a str {
    let start_marker = r#"<details class="toggle top-doc" open>"#;
    let end_marker = "</div></details>";
    let rest = &html[html.find(start_marker).unwrap_or_else(|| panic!("{page} missing top-doc block"))..];
    let doc_start = rest.find(r#"<div class="docblock">"#).unwrap_or_else(|| panic!("{page} missing docblock div"));
    let doc_rest = &rest[doc_start..];
    let doc_end = doc_rest.find(end_marker).unwrap_or_else(|| panic!("{page} missing top-doc closing tag"));
    &doc_rest[..doc_end]
}

fn assert_doc_checks(doc_root: &Path, checks: &[(&str, &[&str])], use_top_doc: bool, mode: &str) {
    for &(rel_path, needles) in checks {
        let html = fs::read_to_string(doc_root.join(rel_path)).unwrap_or_else(|e| panic!("({mode}) {rel_path}: {e}"));
        let scope = if use_top_doc { top_docblock(&html, rel_path) } else { html.as_str() };
        for &needle in needles {
            assert!(scope.contains(needle), "({mode}) {rel_path} missing {needle:?}");
        }
    }
}

#[test]
fn rustdoc_builds_cleanly_for_public_private_and_binary_targets() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap();
    let run_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let target_dir = Scratch::at(
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("analysis-rustdoc-{}-{run_id}", std::process::id())),
    );

    let prereq_out =
        run_cargo_doc(&workspace_root, target_dir.path(), &["-p", "turbo-depparse", "-p", "turbo-formats"]);
    assert!(
        prereq_out.status.success(),
        "cargo doc (cross-crate prerequisites) failed:\n{}",
        String::from_utf8_lossy(&prereq_out.stderr)
    );
    let doc_root = resolve_doc_root(target_dir.path(), "turbo_depparse");
    for page in PREREQ_PAGES {
        assert!(doc_root.join(page).is_file(), "missing prerequisite doc page {page}");
    }

    let public_out = run_cargo_doc(&workspace_root, target_dir.path(), &package_lib_args(&[]));
    assert_clean_doc(&public_out, "lib-public", false);
    for unexported in UNEXPORTED_IN_PUBLIC_DOCS {
        assert!(!doc_root.join(unexported).exists(), "{unexported} must not be generated in public docs");
    }
    assert_doc_checks(&doc_root, PUBLIC_TOP_DOC_CHECKS, true, "lib-public");
    assert_doc_checks(&doc_root, PUBLIC_ITEM_DOC_CHECKS, false, "lib-public");

    let minimal_out = run_cargo_doc(&workspace_root, target_dir.path(), &package_lib_args(&["--no-default-features"]));
    assert_clean_doc(&minimal_out, "lib-no-default-features", false);

    let private_out = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        &package_lib_args(&["--all-features", "--document-private-items"]),
    );
    assert_clean_doc(&private_out, "lib-all-features-private", false);
    assert_doc_checks(&doc_root, PUBLIC_TOP_DOC_CHECKS, true, "lib-private");
    assert_doc_checks(&doc_root, PUBLIC_ITEM_DOC_CHECKS, false, "lib-private");
    assert_doc_checks(&doc_root, PRIVATE_TOP_DOC_CHECKS, true, "lib-private");
    assert!(doc_root.join(PRIVATE_PHRASE_SLOP_PAGE).is_file(), "missing private doc page {PRIVATE_PHRASE_SLOP_PAGE}");

    fs::remove_dir_all(doc_root.join("turbo_train_recipes")).expect("clear lib docs before binary doc pass");
    let bins_out = run_cargo_doc(
        &workspace_root,
        target_dir.path(),
        &["-p", "turbo-train-recipes", "--bins", "--document-private-items"],
    );
    assert_clean_doc(&bins_out, "train-recipes-bins", true);
    for &(rel_path, expected_header) in BIN_TOP_DOC_CHECKS {
        let html = fs::read_to_string(doc_root.join(rel_path)).unwrap_or_else(|e| panic!("(bins) {rel_path}: {e}"));
        assert!(
            top_docblock(&html, rel_path).contains(expected_header),
            "(bins) {rel_path} top-doc missing {expected_header:?}"
        );
    }
    for bin_page in [
        "turbo_train_recipes/cli/index.html",
        "turbo_train_recipes/commands/index.html",
        "turbo_train_recipes/fn.main.html",
    ] {
        assert!(doc_root.join(bin_page).is_file(), "missing binary doc page {bin_page}");
    }
}
