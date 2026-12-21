//! End-to-end CLI tests for `turbo-zoo search`: query matching, filters,
//! facets, paging, `--all-revisions`, `--json`, and strict error refusal.

#![cfg(feature = "http")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use turbo_zoo::{Sha256, Sha512};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = std::env::temp_dir().join(format!("turbo-zoo-search-cli-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn zoo(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbo-zoo"))
        .args(args)
        .env("TURBO_ZOO_HOME", home)
        .env("USER", "alice")
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn write_revision_index(dir: &Path) -> PathBuf {
    let payload = b"weights";
    let sha256 = Sha256::of(payload);
    let sha512 = Sha512::of(payload);
    let json = format!(
        r#"{{
  "zoo_version": 1,
  "artifacts": [
    {{
      "id": "demo-pos-1",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_POS",
      "language": "en",
      "format": "FORMAT_SAFETENSORS",
      "device_tier": "TIER_CPU",
      "version": "1",
      "title": "Demo POS v1",
      "description": "First English part-of-speech head",
      "license": "Apache-2.0",
      "license_terms": "https://example.org/demo-pos-1/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Demo POS v1 attribution.",
      "files": [{{"path": "m.safetensors", "url": "https://example.org/m1.safetensors", "size": 7, "sha256": "{sha256}", "sha512": "{sha512}"}}]
    }},
    {{
      "id": "demo-pos-2",
      "kind": "KIND_HEAD",
      "component": "COMPONENT_POS",
      "language": "en",
      "format": "FORMAT_SAFETENSORS",
      "device_tier": "TIER_CPU",
      "version": "2",
      "title": "Demo POS v2",
      "description": "Updated English part-of-speech head",
      "license": "Apache-2.0",
      "license_terms": "https://example.org/demo-pos-2/LICENSE",
      "trained_on": [],
      "class": "CLASS_PERMISSIVE",
      "attribution": "Demo POS v2 attribution.",
      "files": [{{"path": "m.safetensors", "url": "https://example.org/m2.safetensors", "size": 7, "sha256": "{sha256}", "sha512": "{sha512}"}}]
    }},
    {{
      "id": "demo-embed-hailo-1",
      "kind": "KIND_MODEL",
      "component": "COMPONENT_DENSE_ENCODER",
      "language": "mul",
      "format": "FORMAT_SAFETENSORS",
      "device_tier": "TIER_HAILO",
      "version": "1",
      "title": "Multilingual Hailo Encoder",
      "description": "Compiled dense encoder for Hailo boards",
      "license": "CC-BY-SA-4.0",
      "license_terms": "https://creativecommons.org/licenses/by-sa/4.0/legalcode",
      "trained_on": [],
      "class": "CLASS_SHARE_ALIKE",
      "attribution": "Demo Hailo encoder attribution.",
      "files": [{{"path": "m.hef", "url": "https://example.org/m.hef", "size": 7, "sha256": "{sha256}", "sha512": "{sha512}"}}]
    }}
  ]
}}"#
    );
    let path = dir.join("zoo.json");
    fs::write(&path, json).unwrap();
    path
}

#[test]
fn search_prints_human_results_facets_and_supports_shorthand_and_canonical_filters() {
    let home = TempDir::new("human");
    let out = zoo(
        &home.0,
        &[
            "search",
            "potion",
            "--component",
            "dense-encoder",
            "--lang",
            "en",
            "--licence",
            "permissive",
            "--task",
            "embed",
            "--device",
            "edge",
        ],
    );
    assert!(out.status.success(), "{out:?}");
    let stdout = text(&out.stdout);
    assert!(stdout.starts_with("showing 1..1 of 1 results\n"), "{stdout}");
    assert!(
        stdout.contains(
            "minishlab-potion-base-8m\tCLASS_PERMISSIVE\ten\tCOMPONENT_DENSE_ENCODER\tTASK_EMBED\tTIER_EDGE\t1\n"
        ),
        "{stdout}"
    );
    assert!(stdout.contains("  minishlab/potion-base-8M: "), "{stdout}");
    assert!(stdout.contains("facets:\n  component: COMPONENT_DENSE_ENCODER=1\n  language: en=1\n  class: CLASS_PERMISSIVE=1\n  task: TASK_EMBED=1\n  device: TIER_EDGE=1\n"), "{stdout}");

    // Canonical constants with `--flag=value` syntax produce the identical output.
    let canonical = zoo(
        &home.0,
        &[
            "search",
            "--component=COMPONENT_DENSE_ENCODER",
            "--language=en",
            "--class=CLASS_PERMISSIVE",
            "--task=TASK_EMBED",
            "--device-tier=TIER_EDGE",
            "--",
            "potion",
        ],
    );
    assert!(canonical.status.success(), "{canonical:?}");
    assert_eq!(text(&canonical.stdout), stdout);
}

#[test]
fn search_paging_and_json_keep_unpaged_totals_and_facets() {
    let home = TempDir::new("paging-json");
    let page1 = zoo(&home.0, &["search", "--task", "embed", "--limit", "2", "--offset", "0", "--json"]);
    assert!(page1.status.success(), "{page1:?}");
    let v1: serde_json::Value = serde_json::from_slice(&page1.stdout).unwrap();
    let total = v1["total"].as_u64().unwrap();
    assert!(total >= 4, "{v1}");
    assert_eq!(v1["offset"].as_u64(), Some(0));
    assert_eq!(v1["limit"].as_u64(), Some(2));
    assert_eq!(v1["items"].as_array().unwrap().len(), 2);

    let page2 = zoo(&home.0, &["search", "--task", "embed", "--limit", "2", "--offset", "2", "--json"]);
    assert!(page2.status.success(), "{page2:?}");
    let v2: serde_json::Value = serde_json::from_slice(&page2.stdout).unwrap();
    assert_eq!(v2["total"], v1["total"]);
    assert_eq!(v2["facets"], v1["facets"], "facets reflect all matches across pages");
    assert_ne!(v1["items"][0]["id"], v2["items"][0]["id"]);

    // Out-of-range offset in human mode shows 0 items while preserving total and facets.
    let out_of_range = zoo(&home.0, &["search", "--task", "embed", "--limit", "2", "--offset", "999"]);
    assert!(out_of_range.status.success(), "{out_of_range:?}");
    let shown = text(&out_of_range.stdout);
    assert!(shown.starts_with(&format!("showing 0 of {total} results (offset 999)\n")), "{shown}");
    assert!(shown.contains(&format!("task: TASK_EMBED={total}")), "{shown}");
}

#[test]
fn search_all_revisions_and_show_custom_metadata_work_on_custom_index() {
    let home = TempDir::new("revisions");
    let index_path = write_revision_index(&home.0);
    let idx = index_path.to_str().unwrap();

    let default_out = zoo(&home.0, &["--index", idx, "search", "part-of-speech"]);
    assert!(default_out.status.success(), "{default_out:?}");
    let default_txt = text(&default_out.stdout);
    assert!(default_txt.contains("showing 1..1 of 1 results\n"), "{default_txt}");
    assert!(default_txt.contains("demo-pos-2\t"), "{default_txt}");
    assert!(!default_txt.contains("demo-pos-1\t"), "{default_txt}");

    let all_out = zoo(&home.0, &["--index", idx, "search", "part-of-speech", "--all-revisions"]);
    assert!(all_out.status.success(), "{all_out:?}");
    let all_txt = text(&all_out.stdout);
    assert!(all_txt.contains("showing 1..2 of 2 results\n"), "{all_txt}");
    assert!(all_txt.contains("demo-pos-1\t") && all_txt.contains("demo-pos-2\t"), "{all_txt}");
    assert!(all_txt.contains("component: COMPONENT_POS=2"), "{all_txt}");

    let hailo = zoo(&home.0, &["--index", idx, "search", "--device", "hailo", "--lang", "mul"]);
    assert!(hailo.status.success(), "{hailo:?}");
    assert!(text(&hailo.stdout).contains("demo-embed-hailo-1\t"), "{}", text(&hailo.stdout));

    let shown = zoo(&home.0, &["--index", idx, "show", "demo-pos-2"]);
    assert!(shown.status.success(), "{shown:?}");
    let shown_txt = text(&shown.stdout);
    assert!(shown_txt.contains("title: Demo POS v2\n"), "{shown_txt}");
    assert!(shown_txt.contains("description: Updated English part-of-speech head\n"), "{shown_txt}");
    assert!(shown_txt.contains("device_tier: TIER_CPU\n"), "{shown_txt}");
}

#[test]
fn search_refuses_unknown_flags_duplicate_flags_and_invalid_filter_or_paging_values() {
    let home = TempDir::new("refusals");
    let cases: &[(&[&str], &str)] = &[
        (&["search", "--unknown"], "unknown flag"),
        (&["search", "-k"], "unknown flag"),
        (&["search", "--component"], "--component needs a value"),
        (&["search", "--component", "bogus"], "is not a component"),
        (&["search", "--component", "pos", "--component", "chunker"], "--component is given twice"),
        (&["search", "--language", "123"], "is not a language tag"),
        (&["search", "--language", "en", "--lang", "es"], "--language is given twice"),
        (&["search", "--class", "bogus"], "is not a licence class"),
        (&["search", "--class", "permissive", "--license", "gpl"], "--class is given twice"),
        (&["search", "--task", "bogus"], "is not a task"),
        (&["search", "--device", "quantum"], "is not a device tier"),
        (&["search", "--device", "cpu", "--device-tier", "gpu"], "--device is given twice"),
        (&["search", "--limit", "0"], "--limit must be at least 1"),
        (&["search", "--limit", "-5"], "--limit"),
        (&["search", "--limit", "abc"], "is not a non-negative integer"),
        (&["search", "--offset", "-1"], "--offset"),
        (&["search", "--offset", "xyz"], "is not a non-negative integer"),
        (&["search", "--json=true"], "--json takes no value"),
        (&["search", "--all-revisions=1"], "--all-revisions takes no value"),
        (&["search", "--json", "--json"], "--json is given twice"),
    ];

    for (args, expected) in cases {
        let out = zoo(&home.0, args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded: {out:?}");
        assert!(out.stdout.is_empty(), "{args:?} wrote stdout on error: {}", text(&out.stdout));
        let err = text(&out.stderr);
        assert!(err.starts_with("turbo-zoo: ") && err.contains(expected), "{args:?}: expected {expected:?} in {err:?}");
    }
}
