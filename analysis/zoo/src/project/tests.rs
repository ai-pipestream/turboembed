//! Unit tests for `turbo-zoo.yaml` parsing/formatting, `turbo-zoo.lock.json`
//! validation, and companion resolution (playable without the `http` feature).

use crate::index::{ArtifactRef, Index};

use super::{LOCK_VERSION, LockMode, Lockfile, PROJECT_VERSION, Project, resolve_lock};

#[test]
fn yaml_parses_comments_quotes_mapping_items_and_round_trips() {
    let raw = "\
# Deployment manifest
zoo_project_version: 1 # inline comment

artifacts:
  # Unquoted, single-quoted, double-quoted, and structured `ref:` entries
  - minishlab-potion-base-8m
  - 'symspell-frequency-dictionary-en-82-765@c239062ae02961df18ab7da1671d01b4388204e0'
  - \"en-words@1.0-revision-2026-04-15\"
  - ref: plain-pos@3.0.0-no-revision # trailing comment
";
    let parsed = Project::parse(raw.as_bytes()).unwrap();
    let refs: Vec<String> = parsed.artifacts().iter().map(ArtifactRef::to_string).collect();
    assert_eq!(
        refs,
        [
            "minishlab-potion-base-8m",
            "symspell-frequency-dictionary-en-82-765@c239062ae02961df18ab7da1671d01b4388204e0",
            "en-words@1.0-revision-2026-04-15",
            "plain-pos@3.0.0-no-revision",
        ]
    );

    let canonical = parsed.to_canonical_yaml();
    assert_eq!(
        canonical,
        format!(
            "zoo_project_version: {PROJECT_VERSION}\nartifacts:\n  \
             - minishlab-potion-base-8m\n  \
             - symspell-frequency-dictionary-en-82-765@c239062ae02961df18ab7da1671d01b4388204e0\n  \
             - en-words@1.0-revision-2026-04-15\n  \
             - plain-pos@3.0.0-no-revision\n"
        )
    );
    assert_eq!(Project::parse(canonical.as_bytes()).unwrap(), parsed);
}

#[test]
fn yaml_empty_forms_and_rejections_are_strict() {
    let empty = Project::new();
    assert_eq!(empty.to_canonical_yaml(), "zoo_project_version: 1\nartifacts: []\n");
    assert_eq!(Project::parse(empty.to_canonical_yaml().as_bytes()).unwrap(), empty);
    assert_eq!(Project::parse(b"zoo_project_version: 1\nartifacts:\n# none yet\n").unwrap(), empty);

    for (bad, needle) in [
        ("\u{feff}zoo_project_version: 1\nartifacts: []\n", "BOM"),
        ("zoo_project_version: 1\nartifacts:\n\t- foo\n", "tabs"),
        ("zoo_project_version: 1\nartifacts:\n  - foo\x07\n", "control character"),
        ("zoo_project_version: 2\nartifacts: []\n", "not supported"),
        ("zoo_project_version: 0\nartifacts: []\n", "not supported"),
        ("artifacts: []\n", "missing `zoo_project_version`"),
        ("zoo_project_version: 1\n", "missing `artifacts`"),
        ("zoo_project_version: 1\nextra: true\nartifacts: []\n", "unknown field"),
        ("zoo_project_version: 1\nartifacts:\n  - id: foo\n", "unknown artifact item field"),
        ("zoo_project_version: 1\nartifacts:\n  - foo\n  - foo@1.0\n", "duplicate artifact id foo"),
        ("zoo_project_version: 1\nartifacts:\n  - foo\n    - bar\n", "inconsistent list indentation"),
        ("zoo_project_version: 1\nartifacts: []\n  - foo\n", "cannot add `- <ref>` items after `artifacts: []`"),
        ("zoo_project_version: 1\nartifacts: []\n- ref: foo\n", "cannot add `- <ref>` items after `artifacts: []`"),
        ("zoo_project_version: 1\nartifacts:\n  - \"unterminated\n", "unterminated"),
        ("zoo_project_version: 1\nartifacts:\n  - UpperCase\n", "invalid artifact reference"),
        ("zoo_project_version: 1\nartifacts:\n  - demo-lex@v1:rc:\n", "malformed scalar"),
        ("zoo_project_version: 1\nartifacts:\n  - demo-lex@a:b: c\n", "malformed scalar"),
        ("zoo_project_version: 1\nartifacts:\n  - ref: demo-lex@1: 2\n", "malformed scalar"),
    ] {
        let err = Project::parse(bad.as_bytes()).unwrap_err().to_string();
        assert!(err.contains(needle), "expected {needle:?} in {err:?} for input {bad:?}");
    }

    let tricky = Project::from_refs(vec![
        "demo-lex@1:".parse().unwrap(),
        "demo-bar@v1:rc:".parse().unwrap(),
        "demo-baz@1: 2".parse().unwrap(),
        "demo-qux@1 #tag".parse().unwrap(),
    ])
    .unwrap();
    let rendered = tricky.to_canonical_yaml();
    assert!(rendered.contains("  - \"demo-lex@1:\"\n"), "{rendered}");
    assert!(rendered.contains("  - \"demo-bar@v1:rc:\"\n"), "{rendered}");
    assert!(rendered.contains("  - \"demo-baz@1: 2\"\n"), "{rendered}");
    assert!(rendered.contains("  - \"demo-qux@1 #tag\"\n"), "{rendered}");
    assert_eq!(Project::parse(rendered.as_bytes()).unwrap(), tricky);
}

#[test]
fn builtin_companions_lock_deberta_tokenizers_and_bge_base_encoder() {
    let index = Index::builtin();
    let project = Project::from_refs(vec![
        "urchade-gliner-small-v2.1".parse().unwrap(),
        "turbo-en-goemotions-bge-small-en-v1.5-head-1".parse().unwrap(),
        "minishlab-potion-base-8m".parse().unwrap(),
    ])
    .unwrap();

    let lock = resolve_lock(&project, None, &index, LockMode::Preserve).unwrap();
    lock.check_matches_project(&project).unwrap();

    let ids: Vec<&str> = lock.entries().iter().map(|e| e.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "baai-bge-small-en-v1.5",
            "microsoft-deberta-v3-small-tokenizer",
            "minishlab-potion-base-8m",
            "turbo-en-goemotions-bge-small-en-v1.5-head-1",
            "urchade-gliner-small-v2.1",
        ]
    );

    let bge = lock.get(&"baai-bge-small-en-v1.5".parse().unwrap()).unwrap();
    assert!(!bge.requested);
    assert_eq!(bge.dependency_of, ["turbo-en-goemotions-bge-small-en-v1.5-head-1".parse().unwrap()]);
    assert!(bge.files.iter().any(|f| f.path.as_str() == "tokenizer.json"));
    assert!(bge.files.iter().any(|f| f.path.as_str() == "model.safetensors"));

    let spm = lock.get(&"microsoft-deberta-v3-small-tokenizer".parse().unwrap()).unwrap();
    assert!(!spm.requested);
    assert_eq!(spm.dependency_of, ["urchade-gliner-small-v2.1".parse().unwrap()]);
    assert!(spm.files.iter().any(|f| f.path.as_str() == "spm.model"));

    let json = lock.to_canonical_json();
    assert!(json.contains(&format!("\"zoo_lock_version\": {LOCK_VERSION}")));
    assert_eq!(Lockfile::parse(json.as_bytes()).unwrap(), lock);
}
